"""Cloud-only bounded structure/cost pilot, analytic sources; no QM training."""
from pathlib import Path
import argparse,datetime,gc,hashlib,json,math,os,sys,time,traceback
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from biofmm.soft_hierarchy import build_soft_hierarchy
from biofmm.fmm import FMM
from biofmm.reference import smoothstep5
from scripts.stage4_depth_counter import count_tree,CountBudget
ORDER=int(os.environ.get('STAGE8_CANDIDATE_P','3'))
if ORDER not in (3,4):raise ValueError('Only the registered p3 or p4 candidate is permitted')


def geometry(m,distance):
    n=m**3;k=torch.arange(n,dtype=torch.float64)
    x=torch.cartesian_prod(*[torch.arange(m,dtype=torch.float64)]*3)*distance
    # Small fixed jitter avoids aligning every support with a grid vertex.
    x=x+.017*torch.stack([torch.sin(k*.7),torch.cos(k*.9),torch.sin(k*1.1)],1)
    anchors=(0,(m-1)*m*m,(m-1)*m,m-1)
    L=math.ceil(math.log2((distance*(m-1)+8)/1.5+2))
    return x,anchors,L


def tree_for(x,anchors,L):
    return build_soft_hierarchy(x,list(range(len(x))),list(range(len(x))),anchors=anchors,
        spacing=1.5,levels=L,origin=(-4.,)*3,radius_policy='singleton_exact',support_prune=(.01,.04))


def sources(x,theta,kernel):
    return torch.stack([.1*torch.sin(x[:,j%3]/(j+4+kernel)) for j in range(9)],1)*theta[kernel]


def operator_pair(strategy):
    ops=[]
    for power in (1,6):
        op=FMM(p=ORDER,smooth_mac=True,kernel_power=power,kernel_scale=1.,pair_switch=(5.,7.),
               use_lattice_m2l=True,m2l_chunk_size=2048)
        op.near_strategy=strategy;op.body_frame_energy=True;op.fast_grouping=True
        op.far_energy_recompute=True;op.near_pair_columns=64;ops.append(op)
    return ops


def direct_energy(x,q,power):
    n=len(x);energy=x.sum()*0+q.sum()*0
    coeff=x.new_tensor([.2,-.1,.03])
    for start in range(0,n,64):
        stop=min(start+64,n);ii=torch.arange(n,device=x.device)[:,None].expand(n,stop-start)
        jj=torch.arange(start,stop,device=x.device)[None,:].expand(n,stop-start);keep=ii<jj;i=ii[keep];j=jj[keep]
        product=q[i]*q[j];group=torch.stack([product[:,0],product[:,1:4].sum(-1),product[:,4:9].sum(-1)],1)
        r=(x[i]-x[j]).norm(dim=-1);kernel=r.pow(-power)*smoothstep5((r-5)/2)
        energy=energy+(group*coeff*kernel[:,None]).sum()
    return energy


def invoke(pos,theta,ops,anchors,L,training):
    x=pos.detach().clone().requires_grad_(True);e=x.sum()*0+theta.sum()*0;stats=[]
    tree=tree_for(x,anchors,L) if ops is not None else None
    prepared=ops[0].prepare(x,tree) if ops is not None else None
    for k,power in enumerate((1,6)):
        q=sources(x,theta,k)
        if ops is None:e=e+direct_energy(x,q,power)
        else:
            b,st=ops[k].energy_bilinears(x,q,tree,prepared=prepared);e=e+(b*x.new_tensor([.2,-.1,.03])).sum();stats.append(st)
    f,=torch.autograd.grad(-e,x,create_graph=training,retain_graph=training)
    return e,f,x,stats


def objective(e,f,n):return .001*(e/n).square()+.1*f.square().mean()


def cleanup():
    gc.collect();torch.cuda.empty_cache();torch.cuda.synchronize()


def numeric_probe(pos,anchors,L,strategy):
    theta=torch.linspace(.2,.8,18,device='cuda').reshape(2,9).detach().requires_grad_(True)
    ops=None if strategy=='direct_chunked' else operator_pair(strategy)
    e,f,x,stats=invoke(pos,theta,ops,anchors,L,True)
    direction=torch.cos(torch.arange(x.numel(),device='cuda',dtype=x.dtype)).reshape_as(x);direction/=direction.norm()
    h,=torch.autograd.grad((f*direction).sum(),x,retain_graph=True)
    g,=torch.autograd.grad(objective(e,f,len(x)),theta)
    values=[v.detach().cpu() for v in (e,f,h,g)]
    del e,f,h,g,x,theta,ops;cleanup();return values,stats


def benchmark(pos,anchors,L,strategy,mode,started):
    theta=torch.linspace(.2,.8,18,device='cuda').reshape(2,9).detach().requires_grad_(True)
    ops=None if strategy=='direct_chunked' else operator_pair(strategy)
    optimizer=torch.optim.Adam([theta],lr=0.);samples=[];peaks=[]
    training=mode=='force_loss_backward'
    for repeat in range(13):
        if time.monotonic()-started>1000:raise TimeoutError('Overall pilot budget guard')
        optimizer.zero_grad(set_to_none=True);torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();tick=time.perf_counter()
        e,f,x,stats=invoke(pos,theta,ops,anchors,L,training)
        if training:objective(e,f,len(x)).backward();optimizer.step()
        torch.cuda.synchronize();elapsed=time.perf_counter()-tick;peak=torch.cuda.max_memory_allocated()/2**30
        if peak>20:raise RuntimeError('20 GiB pilot guard; do not expand')
        if repeat>=8:samples.append(elapsed);peaks.append(peak)
        del e,f,x
    row={'N':len(pos),'strategy':strategy,'mode':mode,'p':None if ops is None else ORDER,'warmups':8,'repetitions':5,
         'seconds':samples,'median_seconds':float(np.median(samples)),'min_seconds':min(samples),'max_seconds':max(samples),
         'peak_allocated_GiB':max(peaks),'statistics':stats,
         'scope':'Analytic coordinate-dependent source operator including tree rebuild and complete force-loss/Adam step; no MACE backbone or QM training'}
    del optimizer,theta,ops;cleanup();return row


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',required=True);a=ap.parse_args();out=Path(a.output).resolve()
    if not out.is_relative_to((Path(__file__).resolve().parents[1] / 'artifacts').resolve()):raise RuntimeError('Output must be under artifacts/')
    out.mkdir(parents=True,exist_ok=False);torch.set_default_dtype(torch.float64);torch.set_num_threads(1)
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    start=time.monotonic();state={'completed':False,'started':datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'environment':{'torch':torch.__version__,'GPU':torch.cuda.get_device_name(0),'float':'float64'},
        'source_root':str(ROOT),'geometry':{'spacing_A':1.5,'radius_policy':'singleton_exact','support_prune':[.01,.04],'band':[.35,.5]},
        'p':ORDER,'candidate_scope':'primary p3' if ORDER==3 else 'separate p4 development; original p3 failure retained',
        'structure':[],'structure_rejections':[],'numeric_probes':[],'measurements':[],'server_power_changed':False,
        'scope':'Fixed-density lattice diagnostic and analytic-source operator costs, not molecular accuracy or trained-MACE timings'}
    def save():
        state['elapsed_seconds']=time.monotonic()-start
        (out/'status.json').write_text(json.dumps(state,indent=2),encoding='utf-8')
    resume=os.environ.get('STAGE8_RESUME_STATUS')
    if resume:
        previous=json.loads(Path(resume).read_text())
        assert previous['geometry']==state['geometry'] and previous['environment']==state['environment']
        state['structure']=previous.get('structure',[]);state['structure_rejections']=previous.get('structure_rejections',[])
        if previous.get('p',3)==ORDER:
            state['numeric_probes']=previous.get('numeric_probes',[]);state['measurements']=previous.get('measurements',[])
        else:state['previous_failed_candidate']={'p':previous.get('p',3),'error':previous.get('error'),'numeric_probes':previous.get('numeric_probes',[])}
        state['resumed_from']=resume
        if previous.get('error')=="CountLimit('Frontier size limit')" and len(state['structure'])==4:
            state['structure_rejections'].append({'N':216,'lattice_spacing_A':3.,'reason':previous['error'],'source':resume})
    save()
    try:
        for m,dist in ((4,8.),(6,8.),(8,8.),(10,8.),(6,3.)):
            if any(c['N']==m**3 and c['lattice_spacing_A']==dist for c in state['structure']+state['structure_rejections']):continue
            x,anchors,L=geometry(m,dist);tree=tree_for(x,anchors,L)
            try:counts=count_tree(x,tree,budget=CountBudget(seconds=45,max_visits=4_000_000,max_frontier=1_000_000))
            except Exception as exc:
                state['structure_rejections'].append({'N':len(x),'lattice_spacing_A':dist,'reason':repr(exc)});save();continue
            incidences=np.bincount([i for node in tree.nodes if not node.children for i in node.atoms],minlength=len(x))
            counts.update(N=len(x),lattice_spacing_A=dist,levels=L,max_leaf_occupancy=max(len(n.atoms) for n in tree.nodes if not n.children),
                          max_atom_supports=int(incidences.max()))
            state['structure'].append(counts);save();print('Structure',len(x),dist,'done',flush=True)
            del x,tree
        for m in (4,6,8):
            cpu,anchors,L=geometry(m,8.);pos=cpu.cuda();reference,_=numeric_probe(pos,anchors,L,'direct_chunked');values={}
            for strategy in ('sparse_leaf','complement_chunked'):
                v,stats=numeric_probe(pos,anchors,L,strategy);values[strategy]=v
                errors={'energy_meV_atom':float((v[0]-reference[0]).abs()*1000/len(pos)),
                        'force_RMSE_meV_A':float((v[1]-reference[1]).square().mean().sqrt()*1000),
                        'HVP_relative':float((v[2]-reference[2]).norm()/reference[2].norm().clamp_min(1e-30)),
                        'source_gradient_relative':float((v[3]-reference[3]).norm()/reference[3].norm().clamp_min(1e-30))}
                passed=errors['energy_meV_atom']<=.001 and errors['force_RMSE_meV_A']<=.001 and errors['HVP_relative']<=.001 and errors['source_gradient_relative']<=.001
                state['numeric_probes'].append({'N':len(pos),'strategy':strategy,'errors':errors,'passed':passed});save()
                if not passed:raise RuntimeError('Predeclared approximation gate failed; do not time inaccurate configuration')
            for v,w in zip(values['sparse_leaf'],values['complement_chunked']):torch.testing.assert_close(v,w,atol=2e-9,rtol=2e-9)
            if ORDER==4:
                # One predeclared fresh geometry per size, not used to choose p4.
                gen=torch.Generator().manual_seed({4:4741,6:4742,8:4743}[m])
                fresh=pos+.003*torch.randn(cpu.shape,generator=gen,dtype=cpu.dtype).cuda()
                ref,_=numeric_probe(fresh,anchors,L,'direct_chunked')
                own,_=numeric_probe(fresh,anchors,L,'sparse_leaf')
                errors={'energy_meV_atom':float((own[0]-ref[0]).abs()*1000/len(pos)),
                        'force_RMSE_meV_A':float((own[1]-ref[1]).square().mean().sqrt()*1000),
                        'HVP_relative':float((own[2]-ref[2]).norm()/ref[2].norm().clamp_min(1e-30)),
                        'source_gradient_relative':float((own[3]-ref[3]).norm()/ref[3].norm().clamp_min(1e-30))}
                passed=errors['energy_meV_atom']<=.001 and errors['force_RMSE_meV_A']<=.001 and errors['HVP_relative']<=.001 and errors['source_gradient_relative']<=.001
                state['numeric_probes'].append({'N':len(pos),'strategy':'sparse_leaf','fresh_seed':{4:4741,6:4742,8:4743}[m],'errors':errors,'passed':passed});save()
                if not passed:raise RuntimeError('Fresh-geometry p4 gate failed; no further order candidates')
                del fresh,ref,own;cleanup()
            for mode in ('energy_and_force','force_loss_backward'):
                # Reverse method order on alternate sizes; preserve all individual timings.
                methods=['sparse_leaf','complement_chunked','direct_chunked']
                if m==6:methods.reverse()
                for method in methods:
                    if any(r['N']==len(pos) and r['strategy']==method and r['mode']==mode for r in state['measurements']):continue
                    row=benchmark(pos,anchors,L,method,mode,start);state['measurements'].append(row);save()
                    print('Cost',len(pos),method,mode,row['median_seconds'],flush=True)
            del pos,reference,values;cleanup()
        state['completed']=True
    except Exception as exc:
        state['error']=repr(exc);(out/'failure.log').write_text(traceback.format_exc())
    finally:
        state['finished']=datetime.datetime.now(datetime.timezone.utc).isoformat();save()
        state['files_sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir() if p.is_file() and p.name!='status.json'};save()
    print(json.dumps({'completed':state['completed'],'structures':len(state['structure']),'measurements':len(state['measurements']),'error':state.get('error')}),flush=True)
    return 0 if state['completed'] else 1


if __name__=='__main__':raise SystemExit(main())
