from pathlib import Path
import argparse,hashlib,json,sys,time,traceback
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import torch,numpy as np
from scripts.stage4_energy_worker import engine
from scripts.run_utils import Run
from biofmm.near_field import prepare_geometry
from biofmm.soft_hierarchy import build_soft_hierarchy

original_load=engine.load_model;original_spec=engine.specification
def load_model(state,spec):
    model=original_load(state,spec)
    if spec['backend']!='direct':
        for op in model.operators:
            op.near_strategy=spec.get('near_strategy','reference');op.near_pair_columns=spec.get('near_pair_columns',32);op.far_energy_recompute=spec.get('far_recompute',False)
    return model
engine.load_model=load_model

def audit(run,state,data,protocol):
    rows=[]
    for system in ['bucky','cloud']:
        desc=engine.describe(data,system,512,1729);base=original_spec('capacity' if system=='cloud' else 'coverage',desc,protocol)
        reference,_=engine.derivatives(state,desc,dict(base,stream=False,near_strategy='reference'))
        if system=='cloud':
            old=(Path(__file__).resolve().parents[1] / 'inputs' / 'path_diagnostics')
            files=list(old.glob('*/energy_dense_tensors.pt'));assert len(files)==1
            archived=torch.load(files[0],weights_only=True,map_location='cpu')
            for u,v in zip(reference,archived):
                if u is None:assert v is None
                else:torch.testing.assert_close(u,v,atol=2e-9,rtol=2e-9)
            run.say('Reference matches archived frozen v19 actual512 tensors')
        for strategy in ['near_chunked','complement_chunked']:
            for columns in [16,64]:
                spec=dict(base,near_strategy=strategy,near_pair_columns=columns,stream=True,m2l_chunk_size=8192,far_recompute=True)
                torch.cuda.reset_peak_memory_stats();values,stats=engine.derivatives(state,desc,spec);differences=[]
                for u,v in zip(reference,values):
                    if u is None:assert v is None;continue
                    torch.testing.assert_close(u,v,atol=2e-9,rtol=2e-9);differences.append(float((u-v).abs().max()))
                row={'system':system,'N':desc['N'],'strategy':strategy,'columns':columns,'max_absolute_difference':max(differences),'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'statistics':stats};rows.append(row);run.save('rows.json',rows)
                if columns==16:
                    model=load_model(state,spec);e,f,x,st=engine.invoke(model,state,desc,spec,True);engine.loss(e,f,len(x)).backward()
                    for expected,p in zip(reference[5:],model.parameters()):
                        if expected is None:assert p.grad is None
                        else:torch.testing.assert_close(expected,p.grad.detach().cpu(),atol=2e-9,rtol=2e-9)
                    del model,e,f,x;engine.cleanup();row['standard_backward_all_parameter_parity']=True;run.save('rows.json',rows)
                run.say(system+' '+strategy+' columns'+str(columns)+' all derivative parity passed')
    run.finish({'completed':True,'rows':rows,'scope':'Actual148/512, energy/force/three HVP/all model parameter gradients, two pair tile widths, and standard backward versus repeated autograd.grad'})

def partition(run,state,data,protocol):
    rows=[]
    for n in [512,1024]:
        desc=engine.describe(data,'cloud',n,1729);spec=original_spec('capacity',desc,protocol)
        with torch.no_grad():
            x=torch.tensor(desc['positions'],device='cuda');tree=build_soft_hierarchy(x,desc['groups'],desc['residues'],anchors=desc['anchors'],spacing=spec['spacing'],levels=spec['levels'],origin=spec['origin'],radius_policy=spec['radius_policy'],support_prune=spec['support_prune'])
            model=load_model(state,spec);op=model.operators[0];shared=op.prepare(x,tree)
            u,z,m=prepare_geometry(x,tree,shared.far,shared.near,shared,'near_chunked',768*2**20)
            a,b,meta=prepare_geometry(x,tree,shared.far,shared.near,shared,'complement_chunked',768*2**20)
            omega_near=u.T@z;omega_far=a.T@b;mask=torch.triu(torch.ones((n,n),device='cuda',dtype=torch.bool),1)
            error=float((omega_near[mask]+omega_far[mask]-1).abs().max());assert error<2e-12
            # Strictly positive entries, diagnostic classification only; never used to prune numerical energy.
            pairs=n*(n-1)//2;has_near=omega_near[mask]>0;has_far=omega_far[mask]>0
            row={'N':n,'pairs':pairs,'pure_near_pairs':int((has_near&~has_far).sum()),'pure_far_pairs':int((has_far&~has_near).sum()),'mixed_pairs':int((has_near&has_far).sum()),'missing_pairs':int((~has_near&~has_far).sum()),'partition_max_error':error,'far_weight_coverage':float(omega_far[mask].mean()),'near_geometry':m,'far_geometry':meta,'classification':'positive allocation diagnostic on current support; no epsilon pruning or execution shortcut'}
            rows.append(row);run.save('rows.json',rows);run.say('Partition N'+str(n)+' mixed='+str(row['mixed_pairs']/pairs))
            del model,x,tree,shared,u,z,a,b,omega_near,omega_far;engine.cleanup()
    run.finish({'completed':True,'rows':rows})

def main():
    p=argparse.ArgumentParser();p.add_argument('--task',choices=['audit','partition','benchmark'],required=True);p.add_argument('--warmups',type=int,default=1);p.add_argument('--far-reference',action='store_true');p.add_argument('--strategy',choices=['reference','near_chunked','complement_chunked'],default='near_chunked');p.add_argument('--columns',type=int,default=32);p.add_argument('--candidate',default='capacity');p.add_argument('--system',default='cloud');p.add_argument('--N',type=int,default=512);p.add_argument('--seed',type=int,default=1729);p.add_argument('--slot',type=int,default=0);p.add_argument('--mode',default='training');p.add_argument('--repeats',type=int,default=5);p.add_argument('--no-stream',action='store_true');p.add_argument('--chunk',type=int,default=8192);p.add_argument('--max-seconds',type=int,default=600);p.add_argument('--output',required=True);args=p.parse_args()
    torch.set_default_dtype(torch.float64);torch.set_num_threads(1);torch.manual_seed(1729);run=Run(args.output,'stage5_'+args.task,vars(args))
    try:
        state=torch.load(engine.BASE/'inputs/energy7000.pt',weights_only=True,map_location='cpu')
        assert hashlib.sha256((engine.BASE/'inputs/energy7000.pt').read_bytes()).hexdigest()=='0e9dfe5187b89efe63b1fe8a6b1fcf9a65239eb140f9316289ae1f007a8a011c'
        with np.load(engine.BASE/'handoff/handoff_20261112/data/md22_bucky_quick.npz',allow_pickle=False) as f:data={k:f[k] for k in f.files}
        protocol=json.loads((ROOT/'configs/stage4_gpu_candidates.json').read_text())
        if args.task=='audit':audit(run,state,data,protocol)
        elif args.task=='partition':partition(run,state,data,protocol)
        else:
            def spec(name,desc,protocol,p_override=None):return dict(original_spec(name,desc,protocol,p_override),near_strategy=args.strategy,near_pair_columns=args.columns,far_recompute=not args.far_reference)
            engine.specification=spec;engine.benchmark(run,state,data,protocol,args)
    except torch.cuda.OutOfMemoryError:run.finish({'completed':False,'OOM':True,'N':args.N,'strategy':args.strategy,'mode':args.mode,'traceback':traceback.format_exc(),'peak_allocated_bytes':torch.cuda.max_memory_allocated()})
    except BaseException:run.fail();raise
if __name__=='__main__':main()
