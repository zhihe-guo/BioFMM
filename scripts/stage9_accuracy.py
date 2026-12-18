"""Fixed-leaf candidate: development selection then frozen new-geometry gates."""
from pathlib import Path
import argparse,datetime,hashlib,json,sys,time,traceback
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import torch
from scripts import stage8_structure_and_cost as base


def operators(order,strategy):
    base.ORDER=order
    ops=base.operator_pair(strategy)
    for op in ops:op.exact_leaf_far=True
    return ops


def positions(m,seed=None):
    cpu,anchors,L=base.geometry(m,8.)
    if seed is not None:
        gen=torch.Generator().manual_seed(seed);cpu=cpu+.003*torch.randn(cpu.shape,generator=gen,dtype=cpu.dtype)
    return cpu.cuda(),anchors,L


def probe(pos,anchors,L,order,strategy):
    theta=torch.linspace(.2,.8,18,device='cuda').reshape(2,9).detach().requires_grad_(True)
    ops=None if strategy=='direct_chunked' else operators(order,strategy)
    torch.cuda.reset_peak_memory_stats();e,f,x,stats=base.invoke(pos,theta,ops,anchors,L,True)
    k=torch.arange(x.numel(),device='cuda',dtype=x.dtype);gen=torch.Generator(device='cuda').manual_seed(8191)
    directions=[torch.cos(k).reshape_as(x),torch.sin(k).reshape_as(x),torch.randn(x.shape,device='cuda',generator=gen)]
    hv=[]
    for d in directions:
        d=d/d.norm();v,=torch.autograd.grad((f*d).sum(),x,retain_graph=True);hv.append(v)
    grad,=torch.autograd.grad(base.objective(e,f,len(x)),theta)
    values=[v.detach().cpu() for v in (e,f,*hv,grad)];peak=torch.cuda.max_memory_allocated()/2**30
    if peak>20:raise RuntimeError('20 GiB probe guard')
    del e,f,x,grad,theta,ops,hv;base.cleanup();return values,stats,peak


def errors(v,ref,n):
    h=[float((a-b).norm()/b.norm().clamp_min(1e-30)) for a,b in zip(v[2:5],ref[2:5])]
    return {'energy_meV_atom':float((v[0]-ref[0]).abs()*1000/n),
            'force_RMSE_meV_A':float((v[1]-ref[1]).square().mean().sqrt()*1000),
            'HVP_relative_errors':h,'HVP_max_relative':max(h),
            'parameter_gradient_relative':float((v[-1]-ref[-1]).norm()/ref[-1].norm().clamp_min(1e-30))}


def passes(e):return e['energy_meV_atom']<=.001 and e['force_RMSE_meV_A']<=.001 and e['HVP_max_relative']<=.001 and e['parameter_gradient_relative']<=.001


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',required=True);a=ap.parse_args();out=Path(a.output).resolve()
    if not out.is_relative_to((Path(__file__).resolve().parents[1] / 'artifacts').resolve()):raise RuntimeError('Output must be under artifacts/')
    out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(1);torch.set_default_dtype(torch.float64);start=time.monotonic()
    state={'completed':False,'probes':[],'selected_p':None,'started':datetime.datetime.now(datetime.timezone.utc).isoformat(),
           'core_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'biofmm').glob('*.py')},
           'scope':'One fixed leaf-level structure; first passing p3/p4 at development geometry, then frozen held-out perturbations; no QM or retraining'}
    def save():(out/'status.json').write_text(json.dumps(state,indent=2))
    save()
    def check(m,seed,p,ref=None):
        pos,anchors,L=positions(m,seed)
        if ref is None:ref,_,_=probe(pos,anchors,L,p,'direct_chunked')
        own,stats,peak=probe(pos,anchors,L,p,'sparse_leaf');oracle,_,_=probe(pos,anchors,L,p,'complement_chunked')
        for u,v in zip(own,oracle):torch.testing.assert_close(u,v,atol=2e-9,rtol=2e-9)
        e=errors(own,ref,len(pos));row={'N':len(pos),'seed':seed,'p':p,'errors':e,'passed':passes(e),'oracle_pass':True,
                                   'peak_GiB':peak,'original_far_blocks':stats[0]['original_far_blocks'],'remaining_far_blocks':stats[0]['far_blocks'],
                                   'micro_blocks':stats[0]['exact_leaf_far_blocks'],'exact_physical_pairs':stats[0]['direct_pairs']}
        state['probes'].append(row);save();print('Probe',len(pos),seed,p,row['passed'],e['HVP_relative_errors'],flush=True)
        del pos,own,oracle;base.cleanup();return row['passed']
    try:
        pos,anchors,L=positions(4);reference,_,_=probe(pos,anchors,L,3,'direct_chunked');del pos
        for p in (3,4):
            if check(4,None,p,reference):state['selected_p']=p;save();break
        if state['selected_p'] is None:raise RuntimeError('Both p3/p4 development gates failed; no level/order expansion')
        p=state['selected_p']
        for m,seed in ((4,4741),(6,4742),(8,4743)):
            if m!=4 and not check(m,None,p):raise RuntimeError('Frozen-order base geometry failed')
            if not check(m,seed,p):raise RuntimeError('Frozen-order fresh geometry failed')
        state['completed']=True
    except Exception as exc:state['error']=repr(exc);(out/'failure.log').write_text(traceback.format_exc())
    finally:
        state['elapsed_seconds']=time.monotonic()-start;state['finished']=datetime.datetime.now(datetime.timezone.utc).isoformat()
        state['files_sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir() if p.is_file() and p.name!='status.json'};save()
    return 0 if state['completed'] else 1


if __name__=='__main__':main()
