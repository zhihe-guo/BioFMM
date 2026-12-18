"""Cloud-only resumable Stage10 matrix; immutable per-method/per-mode records."""
from pathlib import Path
import argparse,datetime,hashlib,json,os,statistics,subprocess,sys,time,traceback
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
METHODS=['Direct_full','Direct_chunked','A4','A5','B4','B5','Cartesian4','Cartesian5']


def atomic(path,value):
    def scalar(obj):
        if hasattr(obj,'item'):return obj.item()
        raise TypeError('Unsupported receipt type: '+type(obj).__name__)
    tmp=path.with_suffix('.writing');tmp.write_text(json.dumps(value,indent=2,default=scalar));tmp.replace(path)


def worker(a):
    setup_started=time.perf_counter()
    import gc,numpy as np,torch
    from biofmm.fmm import FMM
    from biofmm.energy_residual import DirectPairOperator,build_warm_model
    from biofmm.body_translations import ConstantTranslations
    from scripts import stage8_structure_and_cost as base
    from scripts.stage9_accuracy import errors,passes
    torch.set_default_dtype(torch.float64);torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(min(.98,20*2**30/torch.cuda.get_device_properties(0).total_memory))
    out=Path(a.output);key=a.case+'_'+a.method;prefix=out/key
    def save(name,value):atomic(out/(key+'_'+name+'.json'),value)
    def clean():gc.collect();torch.cuda.empty_cache();torch.cuda.synchronize()
    direct=a.method.startswith('Direct');order=None if direct else int(a.method[-1]);model=None
    def operators(powers,switch,scale):
        result=[]
        for power in powers:
            if direct:
                op=DirectPairOperator(power=power,scale=scale,switch=switch)
                op.chunk_size=65536 if a.method=='Direct_chunked' else None
            else:
                op=FMM(p=order,kernel_power=power,kernel_scale=scale,smooth_mac=True,
                    pair_switch=switch,use_lattice_m2l=True,m2l_chunk_size=2048,
                    exact_max_level=2 if a.method.startswith('A') else None,
                    singleton_bivariate=a.method.startswith('B'))
                op.near_strategy='sparse_leaf';op.body_frame_energy=True;op.fast_grouping=True
                op.far_energy_recompute=True;op.near_pair_columns=64
                op.body_translation_cache=ConstantTranslations(max_bytes=512*2**20)
            result.append(op)
        return result
    inputs={}
    if a.case=='Bucky148':
        from scripts.train_md22 import make_model
        from biofmm.mace_adapter import graph_from_arrays
        from biofmm.hierarchy import choose_anchors
        from biofmm.soft_hierarchy import build_soft_hierarchy
        storage=Path(__file__).resolve().parents[1];checkpoint=storage/'inputs/energy7000.pt'
        sha=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        assert sha=='0e9dfe5187b89efe63b1fe8a6b1fcf9a65239eb140f9316289ae1f007a8a011c'
        state=torch.load(checkpoint,map_location='cpu',weights_only=False);cfg=state['config'];elements=state['elements']
        parent=make_model(elements,cfg['channels'],cfg['p'],'local')
        parent={'config':{'variant':'local','channels':cfg['channels'],'p':cfg['p']},'elements':elements,'model_state_dict':parent.state_dict()}
        model,_=build_warm_model(parent,cfg['arm'],cfg['seed'],cfg['powers'],not cfg['analytic'],cfg['switch'])
        model.load_state_dict(state['model_state_dict'],strict=True);model.cuda();model.energy_only_execution=True
        for parameter in model.parameters():parameter.requires_grad_(True)
        model.operators=operators(cfg['powers'],cfg['switch'],1.)
        datafile=storage/'handoff/handoff_20261112/data/md22_bucky_quick.npz'
        data=np.load(datafile,allow_pickle=False);inputs={'checkpoint_sha256':sha,'data_sha256':hashlib.sha256(datafile.read_bytes()).hexdigest(),'keys':list(data.keys())}
        # Frozen training-0 chart anchors; first evaluation geometry stays fixed.
        positions_key='positions' if 'positions' in data else 'R'
        zkey='atomic_numbers' if 'atomic_numbers' in data else 'z'
        frame=int(data['test_indices'][0]);arr=data[positions_key];xyz=torch.tensor(arr[frame] if arr.ndim==3 else arr)
        pos=xyz.cuda();z=torch.tensor(data[zkey],dtype=torch.long,device='cuda')
        if z.ndim>1:z=z[0]
        anchors=tuple(cfg['anchors']);inputs.update(evaluation_frame=frame,original_frame_index=int(data['original_frame_indices'][frame]),anchors=anchors)
        ag=torch.tensor(data['atom_to_group']).tolist();gr=torch.tensor(data['group_to_residue']).tolist()
        params=list(model.parameters())
        def invoke(training):
            x=pos.detach().clone().requires_grad_(True)
            tree=None if direct else build_soft_hierarchy(x,ag,gr,anchors=anchors,spacing=1.5,levels=6,origin=(-32.,)*3,support_prune=(.01,.04))
            graph=graph_from_arrays(x,z,elements,neighbor_backend='cells')
            output=model(graph,tree,training=training)
            return output['energy'].sum(),output['forces'],x,model.last_stats
    else:
        m={64:4,216:6,512:8,1000:10}[int(a.case)];seed={64:4741,216:4742,512:4743,1000:4744}[m**3]
        cpu,anchors,L=base.geometry(m,8.);g=torch.Generator().manual_seed(seed)
        cpu=cpu+.003*torch.randn(cpu.shape,generator=g,dtype=cpu.dtype);pos=cpu.cuda()
        inputs={'fresh_seed':seed,'position_sha256':hashlib.sha256(cpu.numpy().tobytes()).hexdigest(),'anchors':anchors,'levels':L}
        theta=torch.linspace(.2,.8,18,device='cuda').reshape(2,9).detach().requires_grad_(True)
        params=[theta];ops=operators([1,6],(5.,7.),1.)
        def invoke(training):
            x=pos.detach().clone().requires_grad_(True);tree=None if direct else base.tree_for(x,anchors,L)
            prepared=None if direct else ops[0].prepare(x,tree);e=x.sum()*0+theta.sum()*0;stats=[]
            for k,op in enumerate(ops):
                bilinear,st=op.energy_bilinears(x,base.sources(x,theta,k),tree,prepared=prepared)
                e=e+(bilinear*x.new_tensor([.2,-.1,.03])).sum();stats.append(st)
            f,=torch.autograd.grad(-e,x,create_graph=training,retain_graph=training)
            return e,f,x,stats
    optimizer=torch.optim.Adam(params,lr=0.)
    common={'case':a.case,'N':len(pos),'method':a.method,'p':order,'inputs':inputs,'dtype':'float64','tree_rebuilt_each_step':not direct,'warmups':8,'repetitions':5,'source_root':str(ROOT),'translation_cache_MiB_per_operator':512,'cap_GiB':20,'setup_seconds':time.perf_counter()-setup_started}
    if a.setup_only:save('setup',dict(common,scope='Separate process setup probe: numerical imports, model, inputs, optimizer; no energy/force evaluation'));return
    accuracy={**common,'status':'not_run'}
    def do_probe():
        optimizer.zero_grad(set_to_none=True);torch.cuda.reset_peak_memory_stats()
        e,f,x,stats=invoke(True);k=torch.arange(x.numel(),device='cuda',dtype=x.dtype)
        gen=torch.Generator(device='cuda').manual_seed(8191)
        directions=[torch.cos(k).reshape_as(x),torch.sin(k).reshape_as(x),torch.randn(x.shape,device='cuda',generator=gen)]
        hv=[torch.autograd.grad((f*(d/d.norm())).sum(),x,retain_graph=True)[0] for d in directions]
        grads=torch.autograd.grad(base.objective(e,f,len(x)),params,allow_unused=True)
        flat=torch.cat([torch.zeros_like(p).flatten() if g is None else g.flatten() for p,g in zip(params,grads)])
        values=[v.detach().cpu() for v in (e,f,*hv,flat)]
        torch.save(values,out/(key+'_values.pt'))
        ref=out/(a.case+'_Direct_full_values.pt')
        if direct and a.method=='Direct_full':err=errors(values,values,len(pos));qualified=True
        elif ref.exists():err=errors(values,torch.load(ref,weights_only=False),len(pos));qualified=passes(err)
        else:err={};qualified=False
        return {**common,'status':'qualified' if qualified else 'accuracy_rejected','errors':err,'statistics':stats,'peak_allocated_GiB':torch.cuda.max_memory_allocated()/2**30,'parameters':flat.numel()}
    if not (out/(key+'_probe.json')).exists():
        try:
            cached=out/(key+'_values.pt');ref=out/(a.case+'_Direct_full_values.pt')
            if cached.exists() and ref.exists():
                values=torch.load(cached,map_location='cpu',weights_only=False);err=errors(values,torch.load(ref,map_location='cpu',weights_only=False),len(pos))
                accuracy={**common,'status':'qualified' if passes(err) else 'accuracy_rejected','errors':err,'parameters':values[-1].numel(),'reused_saved_vectors':True}
            else:accuracy=do_probe()
        except Exception as exc:
            accuracy={**common,'status':'resource_rejected' if isinstance(exc,(torch.OutOfMemoryError,MemoryError)) or 'budget' in str(exc) or 'guard' in str(exc) else 'probe_failed','error':repr(exc),'traceback':traceback.format_exc()}
        save('probe',accuracy);clean()
    else:accuracy=json.loads((out/(key+'_probe.json')).read_text())
    for mode in ('energy_and_force','force_loss_backward'):
        path=out/(key+'_'+mode+'.json')
        if path.exists():continue
        def bench():
            samples=[];allocated=[];reserved=[];training=mode=='force_loss_backward'
            for repeat in range(13):
                optimizer.zero_grad(set_to_none=True);torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();tick=time.perf_counter()
                e,f,x,stats=invoke(training)
                if training:base.objective(e,f,len(x)).backward();optimizer.step()
                torch.cuda.synchronize();seconds=time.perf_counter()-tick
                peak=torch.cuda.max_memory_allocated()/2**30
                if peak>20:raise MemoryError('20 GiB allocated guard')
                if repeat>=8:samples.append(seconds);allocated.append(peak);reserved.append(torch.cuda.max_memory_reserved()/2**30)
                del e,f,x
            return {**common,'mode':mode,'status':'measured','accuracy_status':accuracy['status'],'seconds':samples,'median_seconds':statistics.median(samples),'min_seconds':min(samples),'max_seconds':max(samples),'peak_allocated_GiB':max(allocated),'peak_reserved_GiB':max(reserved),'statistics':stats}
        try:row=bench()
        except Exception as exc:row={**common,'mode':mode,'status':'resource_rejected' if isinstance(exc,(torch.OutOfMemoryError,MemoryError)) or 'budget' in str(exc) or 'guard' in str(exc) else 'implementation_failure','accuracy_status':accuracy['status'],'error':repr(exc),'traceback':traceback.format_exc()}
        save(mode,row)
        if row.get('statistics') and not accuracy.get('statistics'):
            accuracy['statistics']=row['statistics'];save('probe',accuracy)
        clean();print(key,mode,row['status'],row.get('median_seconds'),flush=True)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',required=True);ap.add_argument('--worker',action='store_true');ap.add_argument('--setup-only',action='store_true');ap.add_argument('--case');ap.add_argument('--method');a=ap.parse_args()
    out=Path(a.output).resolve()
    if not out.is_relative_to((Path(__file__).resolve().parents[1] / 'artifacts').resolve()):raise RuntimeError('Output must be under artifacts/')
    out.mkdir(parents=True,exist_ok=True)
    if a.worker:worker(a);return
    start=time.monotonic();state={'completed':False,'started':datetime.datetime.now(datetime.timezone.utc).isoformat(),'jobs':[],'measurements':[],'probes':[],'server_power_changed':False,'environment':{},'budget_seconds':6600}
    import importlib.metadata
    state['environment']={'torch':importlib.metadata.version('torch'),'GPU':subprocess.getoutput('nvidia-smi --query-gpu=name --format=csv,noheader')}
    # Do not create a parent CUDA context: every configuration owns its process.
    def save():
        state['elapsed_seconds']=time.monotonic()-start
        state['measurements']=[json.loads(p.read_text()) for p in sorted(out.glob('*.json')) if p.name.endswith(('_energy_and_force.json','_force_loss_backward.json'))]
        state['probes']=[json.loads(p.read_text()) for p in sorted(out.glob('*_probe.json'))]
        atomic(out/'status.json',state)
    def refresh_accuracy(case):
        reference=out/(case+'_Direct_full_values.pt')
        if not reference.exists():return
        import torch
        from scripts.stage9_accuracy import errors,passes
        ref=torch.load(reference,map_location='cpu',weights_only=False)
        for p in out.glob(case+'_*_probe.json'):
            row=json.loads(p.read_text());method=row['method'];values=out/(case+'_'+method+'_values.pt')
            if not values.exists():continue
            err=errors(torch.load(values,map_location='cpu',weights_only=False),ref,row['N']);row['errors']=err
            row['status']='qualified' if passes(err) else 'accuracy_rejected';atomic(p,row)
            for mode in ('energy_and_force','force_loss_backward'):
                path=out/(case+'_'+method+'_'+mode+'.json')
                if path.exists():r=json.loads(path.read_text());r['accuracy_status']=row['status'];atomic(path,r)
    resume=os.environ.get('STAGE8_RESUME_STATUS')
    if resume:
        import shutil
        old=Path(resume).parent;previous=json.loads(Path(resume).read_text());oldroot=Path(previous['source_root'])
        # A completed matrix may contain a config-level timeout. If budget
        # remains, extend only that time allowance once, never replay measured
        # rows, OOMs or cache guards, and preserve every previous timeout.
        state['timing_only_timeout_completion']=bool(previous.get('completed') and not previous.get('timing_only_timeout_completion') and any(r.get('status')=='timeout' for r in previous.get('measurements',[])))
        for p in (ROOT/'biofmm').glob('*.py'):assert hashlib.sha256(p.read_bytes()).digest()==hashlib.sha256((oldroot/'biofmm'/p.name).read_bytes()).digest()
        for p in old.iterdir():
            if p.name=='status.json' or not p.is_file():continue
            # Device placement correction affects only the MACE driver; preserve
            # old failed receipts, reuse all completed analytic rows unchanged.
            if p.name.startswith('Bucky148_') and p.suffix=='.json':
                r=json.loads(p.read_text())
                if r.get('status') in ('probe_failed','implementation_failure','worker_failed'):
                    rejected=out/'prior_driver_failures';rejected.mkdir(exist_ok=True);shutil.copy2(p,rejected/p.name);continue
            if p.suffix=='.json' and p.name!='status.json':
                r=json.loads(p.read_text())
                if r.get('status')=='worker_failed' and 'int64 is not JSON serializable' in r.get('log_tail',''):
                    rejected=out/'prior_receipt_failures';rejected.mkdir(exist_ok=True);shutil.copy2(p,rejected/p.name);continue
                if state['timing_only_timeout_completion'] and r.get('status')=='timeout':
                    rejected=out/'prior_timeouts';rejected.mkdir(exist_ok=True);shutil.copy2(p,rejected/p.name);continue
            shutil.copy2(p,out/p.name)
        state['resumed_from']=resume
    state['source_root']=str(ROOT);save()
    # A and exact baselines first, then B and original Cartesian references.
    # Largest A4 first is the resource/time preflight, never a scientific gate.
    jobs=[('1000','A4')]+[(case,method) for method in METHODS[:4] for case in ('64','216','512','1000','Bucky148') if (case,method)!=('1000','A4')]
    jobs +=[(case,method) for method in METHODS[4:] for case in ('64','216','512','1000','Bucky148')]
    try:
        for case,method in jobs:
            key=case+'_'+method
            if all((out/(key+'_'+mode+'.json')).exists() for mode in ('energy_and_force','force_loss_backward')):continue
            remaining=6600-(time.monotonic()-start)
            if remaining<35:raise TimeoutError('Overall compute window exhausted; resume remaining rows')
            deadline=min(1200 if state.get('timing_only_timeout_completion') else 600,int(remaining)-10);argv=[sys.executable,str(Path(__file__).resolve()),'--output',str(out),'--worker','--case',case,'--method',method]
            state['active']={'case':case,'method':method,'deadline_seconds':deadline};save();tick=time.monotonic()
            with (out/(key+'.log')).open('a') as log:
                try:rc=subprocess.run(argv,stdout=log,stderr=subprocess.STDOUT,timeout=deadline).returncode
                except subprocess.TimeoutExpired:rc=124
            state['jobs'].append({'case':case,'method':method,'returncode':rc,'seconds':time.monotonic()-tick,'argv':argv})
            if rc:
                tail=(out/(key+'.log')).read_text(errors='replace')[-4000:]
                for mode in ('energy_and_force','force_loss_backward'):
                    path=out/(key+'_'+mode+'.json')
                    if not path.exists():atomic(path,{'case':case,'method':method,'N':148 if case=='Bucky148' else int(case),'mode':mode,'status':'timeout' if rc==124 else 'worker_failed','returncode':rc,'log_tail':tail})
            refresh_accuracy(case);save();print('Completed',key,'rc',rc,'rows',len(state['measurements']),flush=True)
        state['completed']=True
    except Exception as exc:state['error']=repr(exc)
    finally:
        state.pop('active',None);state['finished']=datetime.datetime.now(datetime.timezone.utc).isoformat()
        state['files_sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir() if p.is_file() and p.name!='status.json'};save()


if __name__=='__main__':main()
