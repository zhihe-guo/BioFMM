"""Bounded same-weight whole-model timing on real and fixed-density geometries."""
from pathlib import Path
import argparse,gc,json,statistics,sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from scripts.train_stage2 import reconstruct
from scripts.run_utils import Run
from biofmm.mace_adapter import graph_from_arrays,batch_graphs_from_arrays
from biofmm.hierarchy import choose_anchors
from biofmm.soft_hierarchy import build_soft_hierarchy


class TranslationCapacityExceeded(RuntimeError):
    def __init__(self,required,total):
        super().__init__('Dense M2L matrix plus output exceeds physical device memory')
        self.required=required;self.total=total


def cloud(n,seed,density=.025,min_distance=1.7):
    rng=np.random.default_rng(seed);length=(n/density)**(1/3);points=[];cells={}
    import itertools
    while len(points)<n:
        point=rng.uniform(-length/2,length/2,3);key=tuple(np.floor(point/min_distance).astype(int));okay=True
        for offset in itertools.product([-1,0,1],repeat=3):
            for i in cells.get(tuple(a+b for a,b in zip(key,offset)),[]):
                if np.square(point-points[i]).sum()<min_distance**2:okay=False;break
            if not okay:break
        if okay:cells.setdefault(key,[]).append(len(points));points.append(point)
    return np.asarray(points)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--checkpoint',required=True);ap.add_argument('--data',required=True);ap.add_argument('--output',required=True)
    ap.add_argument('--max-seconds',type=int,default=5400);ap.add_argument('--N',type=int,nargs='+',default=[128,256,512,1024,2048])
    ap.add_argument('--seeds',type=int,nargs='+',default=[1729,1730,1731]);ap.add_argument('--resume-rows');ap.add_argument('--capacity-guard',action='store_true');a=ap.parse_args()
    torch.set_default_dtype(torch.float64);torch.set_num_threads(1)
    state=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    with np.load(a.data,allow_pickle=False) as f:dd={k:f[k] for k in f.files}
    config=vars(a).copy();rows=json.loads(Path(a.resume_rows).read_text()) if a.resume_rows else []
    if a.resume_rows:
        import hashlib
        config['origin_rows_sha256']=hashlib.sha256(Path(a.resume_rows).read_bytes()).hexdigest()
    run=Run(ROOT/a.output,'scaling',config);visited={(r['case'],r['N_per_graph'],r['batch'],r['backend']) for r in rows}
    run.save('rows.json',rows)
    def measure(name,positions,z,groups,residues,backend,rep=3,batch=1,real=False):
        torch.cuda.empty_cache()
        cfg=dict(state['config'],backend='direct' if backend.startswith('direct') else 'soft_support',p=3)
        model,_=reconstruct(dict(state,config=cfg),'cuda')
        if a.capacity_guard:
            total=torch.cuda.get_device_properties(0).total_memory
            for op in model.operators:
                if not hasattr(op,'_translation_matrix'):continue
                original=op._translation_matrix
                def guarded(tree,centers,aa,bb,shared=None,original=original,op=op):
                    coefficients=len(op.taylor.aa);required=len(aa)*coefficients*(coefficients+9)*centers.element_size()
                    if required>total:raise TranslationCapacityExceeded(required,total)
                    return original(tree,centers,aa,bb,shared)
                op._translation_matrix=guarded
        if backend=='reference_soft':
            for op in model.operators:op.vectorized_decisions=False;op.shared_geometry=False;op.use_flat_weights=False;op.dense_complement_threshold=0;op.use_template_geometry=False
        if backend=='soft_no_unique':
            for op in model.operators:op.use_unique_m2l=False
        if backend=='direct_chunked':
            for op in model.operators:op.chunk_size=65536
        model.train();opt=torch.optim.Adam(model.parameters(),lr=0.)
        anchors=choose_anchors(torch.tensor(positions));zt=torch.tensor(z,device='cuda');N=len(z)
        root={} if real else {'origin':(-96.,-96.,-96.),'levels':7}
        if real:root={'levels':cfg['levels']}
        def forward(training):
            xs=[torch.tensor(positions,device='cuda',requires_grad=True) for _ in range(batch)]
            if batch==1:g=graph_from_arrays(xs[0],zt,state['elements'],neighbor_backend='cells')
            else:g=batch_graphs_from_arrays(xs,[zt]*batch,state['elements'],neighbor_backend='cells')
            ptr=g['ptr'].tolist();x=g['positions']
            if backend.startswith('direct'):tree=None
            else:
                trees=[build_soft_hierarchy(x[lo:hi],groups,residues,anchors=anchors,spacing=1.5,certified_geometry=backend!='reference_soft',**root) for lo,hi in zip(ptr[:-1],ptr[1:])]
                tree=trees[0] if batch==1 else trees
            return model(g,tree,training=training,compute_force=True)
        try:
            modes={};stats=None;prediction=None
            for training in [False,True]:
                mode='training' if training else 'inference';measured=[];out=None
                for parameter in model.parameters():parameter.requires_grad_(training)
                model.train(training)
                try:
                    opt.zero_grad(set_to_none=True);out=forward(training)
                    if training:(.001*(out['energy']/N).square().sum()+.1*out['forces'].square().mean()).backward();opt.step()
                    torch.cuda.synchronize();del out;out=None;torch.cuda.reset_peak_memory_stats()
                    for _ in range(rep):
                        if time.perf_counter()-run.start>a.max_seconds:raise TimeoutError('Scaling cap')
                        opt.zero_grad(set_to_none=True);torch.cuda.synchronize();tick=time.perf_counter();out=forward(training)
                        if training:(.001*(out['energy']/N).square().sum()+.1*out['forces'].square().mean()).backward();opt.step()
                        torch.cuda.synchronize();measured.append(time.perf_counter()-tick);stats=out['biofmm_stats']
                        if not training:prediction=out['forces'].detach().cpu().numpy()
                        del out;out=None
                    modes[mode]={'completed':True,'seconds':measured,'median_s':statistics.median(measured),'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_reserved_bytes':torch.cuda.max_memory_reserved()}
                except torch.cuda.OutOfMemoryError:
                    out=None;opt.zero_grad(set_to_none=True);gc.collect();torch.cuda.empty_cache()
                    modes[mode]={'completed':False,'OOM':True,'partial_seconds':measured}
                except TranslationCapacityExceeded as error:
                    out=None;opt.zero_grad(set_to_none=True);gc.collect();torch.cuda.empty_cache()
                    modes[mode]={'completed':False,'capacity_rejected':True,'required_forward_lower_bound_bytes':error.required,'device_total_memory_bytes':error.total}
            times=modes['inference'].get('seconds',[]);train_times=modes['training'].get('seconds',[])
            row={'case':name,'N_per_graph':N,'batch':batch,'backend':backend,'p':3,'repeats_each_mode':rep,
                'inference_force_median_s':statistics.median(times) if times else None,'force_loss_training_median_s':statistics.median(train_times) if train_times else None,
                'inference_seconds':times,'training_seconds':train_times,'peak_allocated_bytes':max((v.get('peak_allocated_bytes',0) for v in modes.values()),default=0),
                'peak_reserved_bytes':max((v.get('peak_reserved_bytes',0) for v in modes.values()),default=0),'stats':stats,'modes':modes,'completed':all(v['completed'] for v in modes.values()),'OOM':any(v.get('OOM') for v in modes.values())}
            return row,prediction
        except torch.cuda.OutOfMemoryError:
            return {'case':name,'N_per_graph':N,'batch':batch,'backend':backend,'completed':False,'OOM':True},None
        finally:
            del model,opt;gc.collect();torch.cuda.empty_cache()
    try:
        index=int(dd['train_indices'][0]);x=dd['positions'][index];z=dd['atomic_numbers'];groups=dd['atom_to_group'];res=dd['group_to_residue']
        for backend in ['direct','direct_chunked','reference_soft','soft_no_unique','soft']:
            if ('bucky148',len(x),1,backend) in visited:continue
            row,_=measure('bucky148',x,z,groups,res,backend,rep=5,real=True);rows.append(row);run.save('rows.json',rows);run.say(backend+' real complete')
        for batch in [4,8]:
            for backend in ['direct','soft']:
                if ('bucky148',len(x),batch,backend) in visited:continue
                row,_=measure('bucky148',x,z,groups,res,backend,rep=3,batch=batch,real=True);rows.append(row);run.save('rows.json',rows);run.say(f'batch{batch} {backend} complete')
        for n in a.N:
            for seed in a.seeds:
                x=cloud(n,seed);z=np.full(n,6,dtype=int);groups=np.arange(n);res=np.arange(n);reference=None
                for backend in ['direct','direct_chunked','soft_no_unique','soft']:
                    if (f'cloud_s{seed}',n,1,backend) in visited:continue
                    row,pred=measure(f'cloud_s{seed}',x,z,groups,res,backend,rep=3)
                    row.update(density_atoms_A3=.025,minimum_distance_A=1.7,QM_labels=False)
                    if backend.startswith('direct') and reference is None:reference=pred
                    if pred is not None and reference is not None:row['numerical_force_rmse_meV_A']=float(np.sqrt(np.square(pred-reference).mean())*1000)
                    rows.append(row);run.save('rows.json',rows);run.say(f'N{n} seed{seed} {backend} complete')
        run.finish({'completed':True,'scope':'Three fixed-density geometry seeds; synthetic timings/derivatives have no QM accuracy claim; same p3 reference; graph construction and synchronized full force/force-loss backward included. Optional capacity rejections are strict forward-workspace lower bounds, distinct from observed allocator OOM. Reused rows are not remeasured.','rows':rows})
    except BaseException:run.fail();raise


if __name__=='__main__':main()
