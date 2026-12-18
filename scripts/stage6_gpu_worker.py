"""Body-coordinate parity and guarded full-pipeline cost; frozen model only."""
from pathlib import Path
import argparse,sys,json,hashlib,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import torch,numpy as np
from scripts import stage5_gpu_worker as previous
from scripts.run_utils import Run
engine=previous.engine
original_load=engine.load_model
def load(state,spec):
    model=original_load(state,spec)
    if spec['backend']!='direct':
        for op in model.operators:
            op.body_frame_energy=spec.get('body_frame',False)
            op.fast_grouping=spec.get('fast_grouping',True)
    return model
engine.load_model=load

def main():
    p=argparse.ArgumentParser();p.add_argument('--task',choices=['parity','benchmark','steps'],required=True);p.add_argument('--N',type=int,default=512);p.add_argument('--system',default='cloud');p.add_argument('--seed',type=int,default=1729);p.add_argument('--slot',type=int,default=0);p.add_argument('--candidate',default='capacity');p.add_argument('--mode',default='training');p.add_argument('--world',action='store_true');p.add_argument('--cold',action='store_true');p.add_argument('--warmups',type=int,default=8);p.add_argument('--repeats',type=int,default=5);p.add_argument('--chunk',type=int,default=8192);p.add_argument('--no-stream',action='store_true');p.add_argument('--output',required=True);p.add_argument('--max-seconds',type=int,default=600);p.add_argument('--audit-case',choices=['both','original','nonrigid_anchor'],default='both');a=p.parse_args()
    torch.set_default_dtype(torch.float64);torch.set_num_threads(1);torch.manual_seed(1729);run=Run(a.output,'stage6_'+a.task,vars(a));state=torch.load(engine.BASE/'inputs/energy7000.pt',weights_only=True,map_location='cpu')
    assert hashlib.sha256((engine.BASE/'inputs/energy7000.pt').read_bytes()).hexdigest()=='0e9dfe5187b89efe63b1fe8a6b1fcf9a65239eb140f9316289ae1f007a8a011c'
    if a.system=='tube':
        index=json.loads((engine.BASE/'results/stage3/final_tube/portable_checkpoints.json').read_text());entry=index['checkpoints']['energy_s1729'];path=Path(entry['path']);assert hashlib.sha256(path.read_bytes()).hexdigest()==entry['sha256'];state=torch.load(path,weights_only=True,map_location='cpu')
    with np.load(engine.BASE/('handoff/handoff_20261112/data/md22_tube_quick.npz' if a.system=='tube' else 'handoff/handoff_20261112/data/md22_bucky_quick.npz'),allow_pickle=False) as f:data={k:f[k] for k in f.files}
    protocol=json.loads((ROOT/'configs/stage4_gpu_candidates.json').read_text());base_spec=engine.specification
    def spec(name,desc,protocol,p_override=None):
        v=dict(base_spec(name,desc,protocol,p_override),near_strategy='complement_chunked',near_pair_columns=64,far_recompute=True,body_frame=not a.world)
        if not name.startswith('direct'):v['m2l_chunk_size']=a.chunk
        if a.system=='tube' and not name.startswith('direct'):
            cfg=state['config'];L=cfg['levels']-(name=='capacity');span=cfg['spacing']*(2**cfg['levels']-1);v.update(levels=L,spacing=span/(2**L-1),origin=[-32.]*3,radius_policy='legacy')
        return v
    engine.specification=spec
    if a.cold:
        invoke=engine.invoke
        def cold_invoke(model,*args):
            for op in model.operators:
                cache=getattr(op,'body_translation_cache',None)
                if cache is not None:cache.clear()
                grouping=getattr(op,'grid_grouping_cache',None)
                if grouping is not None:grouping.clear()
            return invoke(model,*args)
        engine.invoke=cold_invoke
    if a.task=='benchmark':
        engine.benchmark(run,state,data,protocol,a)
        assert json.loads((run.path/'summary.json').read_text())['strict_numeric_pass'],'Strict approximation gate failed'
        return
    desc=engine.describe(data,a.system,a.N,a.seed,a.slot);base=spec(a.candidate,desc,protocol);rows=[]
    if a.task=='steps':
        models=[load(state,dict(base,body_frame=b)) for b in [False,True]];opts=[torch.optim.Adam(m.parameters(),lr=1e-5) for m in models]
        for step in range(2):
            outputs=[]
            for m,opt in zip(models,opts):
                opt.zero_grad();e,f,x,st=engine.invoke(m,state,desc,base,True);engine.loss(e,f,len(x)).backward();outputs.append([e.detach(),f.detach(),*[p.grad.detach().clone() if p.grad is not None else None for p in m.parameters()]]);opt.step()
            for u,v in zip(*outputs):
                if u is None:assert v is None
                else:torch.testing.assert_close(u,v,atol=2e-9,rtol=2e-9)
            for u,v in zip(models[0].parameters(),models[1].parameters()):torch.testing.assert_close(u,v,atol=2e-9,rtol=2e-9)
            rows.append({'step':step+1,'all_parameters_and_gradients_pass':True})
        run.finish({'completed':True,'rows':rows,'scope':'Two nonzero Adam updates on identical frozen starting models, not scientific retraining'});return
    reference,_=engine.derivatives(state,desc,dict(base,body_frame=False,fast_grouping=False))
    for label,positions in [('original',desc['positions']),('nonrigid_anchor',desc['positions']+.0003*np.sin(np.arange(desc['N']*3)).reshape(-1,3))]:
        if a.audit_case!='both' and label!=a.audit_case:continue
        d=dict(desc,positions=positions)
        if label!='original':reference,_=engine.derivatives(state,d,dict(base,body_frame=False,fast_grouping=False))
        values,stats=engine.derivatives(state,d,dict(base,body_frame=not a.world,fast_grouping=True));differences=[]
        for u,v in zip(reference,values):
            if u is None:assert v is None
            else:torch.testing.assert_close(u,v,atol=2e-9,rtol=2e-9);differences.append(float((u-v).abs().max()))
        model=load(state,dict(base,body_frame=not a.world,fast_grouping=True));e,f,x,st=engine.invoke(model,state,d,base,True);engine.loss(e,f,len(x)).backward()
        for expected,param in zip(reference[5:],model.parameters()):
            if expected is None:assert param.grad is None
            else:torch.testing.assert_close(expected,param.grad.detach().cpu(),atol=2e-9,rtol=2e-9)
        del model,e,f,x;engine.cleanup();rows.append({'case':label,'N':desc['N'],'max_absolute_difference':max(differences),'standard_backward_all_parameters_pass':True,'statistics':stats});run.save('rows.json',rows)
    run.finish({'completed':True,'rows':rows,'scope':'Same frozen model world/body E/F/3HVP/all parameter derivatives incl moving anchors; full backward. No QM learning rerun.'})
if __name__=='__main__':main()
