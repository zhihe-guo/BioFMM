"""Cloud post-benchmark accounting and signed layer-HVP attribution."""
from pathlib import Path
import argparse,datetime,hashlib,json,os,subprocess,sys,time,traceback
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,torch
from biofmm.fmm import FMM,PreparedGeometry,WeightedBlocks
from biofmm.micro_far import exact_leaf_partition
from biofmm.node_support import sparse_node_pairs,node_support
from scripts import stage8_structure_and_cost as base


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',required=True);a=ap.parse_args();out=Path(a.output).resolve()
    assert out.is_relative_to((Path(__file__).resolve().parents[1] / 'artifacts').resolve());out.mkdir(parents=True,exist_ok=False)
    torch.set_default_dtype(torch.float64);torch.set_num_threads(1)
    start=time.monotonic();state={'completed':False,'counts':[],'attribution':{},'started':datetime.datetime.now(datetime.timezone.utc).isoformat(),'source_root':str(ROOT),'server_power_changed':False}
    def save():state['elapsed_seconds']=time.monotonic()-start;(out/'status.json').write_text(json.dumps(state,indent=2,default=lambda obj:obj.item()))
    save()
    try:
        setup=out/'setup_probe'
        argv=[sys.executable,str(ROOT/'scripts/stage10_cost.py'),'--worker','--setup-only','--case','Bucky148','--method','Direct_full','--output',str(setup)]
        tick=time.perf_counter()
        with (out/'setup.log').open('w') as log:subprocess.run(argv,stdout=log,stderr=subprocess.STDOUT,timeout=90,check=True)
        state['separate_setup_probe']=json.loads((setup/'Bucky148_Direct_full_setup.json').read_text());state['separate_setup_probe']['subprocess_wall_seconds']=time.perf_counter()-tick;save()
        previous=os.environ.get('STAGE8_RESUME_STATUS')
        if previous:
            cost=Path(previous).parent;state['benchmark_status']=previous;identity=[];absolute=[];unavailable=[]
            for case in ('64','216','512','1000','Bucky148'):
                refpath=cost/(case+'_Direct_full_values.pt')
                if not refpath.exists():continue
                ref=torch.load(refpath,map_location='cpu',weights_only=False)
                for method in ('Direct_full','Direct_chunked','A4','A5','B4','B5','Cartesian4','Cartesian5'):
                    path=cost/(case+'_'+method+'_values.pt')
                    if not path.exists():continue
                    values=torch.load(path,map_location='cpu',weights_only=False)
                    absolute.append({'case':case,'method':method,'reference_norms':[float(v.norm()) for v in ref],
                                     'absolute_error_norms':[float((u-v).norm()) for u,v in zip(values,ref)],'max_absolute_errors':[float((u-v).abs().max()) for u,v in zip(values,ref)]})
                for p in (4,5):
                    b=cost/(case+'_B'+str(p)+'_values.pt');c=cost/(case+'_Cartesian'+str(p)+'_values.pt')
                    if b.exists() and c.exists():
                        u=torch.load(b,map_location='cpu',weights_only=False);v=torch.load(c,map_location='cpu',weights_only=False)
                        for a0,b0 in zip(u,v):torch.testing.assert_close(a0,b0,atol=2e-9,rtol=2e-9)
                        identity.append({'case':case,'p':p,'passed':True,'max_absolute_errors':[float((a0-b0).abs().max()) for a0,b0 in zip(u,v)],'relative_norm_errors':[float((a0-b0).norm()/b0.norm().clamp_min(1e-30)) for a0,b0 in zip(u,v)]})
                    else:unavailable.append({'case':case,'p':p,'missing_values':[str(path) for path in (b,c) if not path.exists()]})
            state['full_size_same_polynomial_checks']=identity;state['unavailable_full_size_same_polynomial_checks']=unavailable;state['absolute_error_audit']=absolute;save()
        for m,expected in ((4,24066),(6,162859),(8,505020),(10,1316302)):
            cpu,anchors,L=base.geometry(m,8.);x=cpu.cuda();tree=base.tree_for(x,anchors,L);op=base.operator_pair('sparse_leaf')[0]
            prepared=op.prepare(x,tree);assert len(prepared.far)==expected
            far,near,removed=exact_leaf_partition(tree,prepared.far,prepared.near,x,2)
            i,j,w,R=sparse_node_pairs(x,tree,near,prepared);data=node_support(tree,x,2,prepared)
            row={'N':len(x),'original_far_blocks':expected,'removed_far_blocks':removed,'remaining_far_blocks':len(far),'removed_fraction':removed/expected,
                 'unique_exact_pairs':len(i),'all_pairs':len(x)*(len(x)-1)//2,'exact_pair_fraction':len(i)/(len(x)*(len(x)-1)//2),'expanded_support_products':R,
                 'stored_level012_support_incidences':data['incidences'],'support_bound_24N':24*len(x),'maximum_selected_node_occupancy':int(data['sizes'].max()),
                 'weight_min':float(w.min()),'weight_max':float(w.max()),'allocation_matrix_bytes':0,'support_matrix_bytes':0}
            assert data['incidences']<=24*len(x);assert row['weight_min']>=-2e-12 and row['weight_max']<=1+2e-12
            state['counts'].append(row);save();print('Counted original',len(x),flush=True)
        del x,tree,prepared,far,near,i,j,w,data;base.cleanup()
        # Original 64-point development gate and independent complement oracle.
        from scripts import stage9_accuracy as accuracy
        def aops(order,strategy):
            base.ORDER=order;ops=base.operator_pair(strategy)
            for op in ops:op.exact_max_level=2
            return ops
        accuracy.operators=aops
        pos,anchors,L=accuracy.positions(4)
        ref,_,_=accuracy.probe(pos,anchors,L,4,'direct_chunked');state['development_probes']=[]
        for p in (4,5):
            own,_,_=accuracy.probe(pos,anchors,L,p,'sparse_leaf');oracle,_,_=accuracy.probe(pos,anchors,L,p,'complement_chunked')
            for u,v in zip(own,oracle):torch.testing.assert_close(u,v,atol=2e-9,rtol=2e-9)
            err=accuracy.errors(own,ref,64);state['development_probes'].append({'p':p,'errors':err,'accuracy_passed':accuracy.passes(err),'complement_identity_passed':True});save()
        cpu,anchors,L=base.geometry(4,8.);pos=cpu.cuda();base.ORDER=4
        # Fresh graph for each group: derivatives include chart, lambda, phi and q.
        def evaluate(layer=None,exact=False,total=False):
            x=pos.detach().clone().requires_grad_(True);theta=torch.linspace(.2,.8,18,device='cuda').reshape(2,9).requires_grad_(True)
            tree=base.tree_for(x,anchors,L);ops=base.operator_pair('sparse_leaf');prepared=ops[0].prepare(x,tree);e=x.sum()*0
            if layer is not None:
                ids=[k for k,(a,b) in enumerate(prepared.far.pairs) if tuple(sorted((L-tree.nodes[a].depth,L-tree.nodes[b].depth)))==tuple(layer)]
                chosen=WeightedBlocks([prepared.far.pairs[k] for k in ids],prepared.far.weights[torch.tensor(ids,device='cuda')])
                selected=PreparedGeometry(prepared.centers,prepared.radii,chosen,WeightedBlocks([],x.new_empty(0)))
            for k,power in enumerate((1,6)):
                q=base.sources(x,theta,k)
                if total:
                    if exact:e=e+base.direct_energy(x,q,power)
                    else:b,_=ops[k].energy_bilinears(x,q,tree,prepared=prepared);e=e+(b*x.new_tensor([.2,-.1,.03])).sum()
                elif exact:
                    ii,jj,w,_=sparse_node_pairs(x,tree,chosen,prepared);prod=q[ii]*q[jj]
                    groups=torch.stack([prod[:,0],prod[:,1:4].sum(-1),prod[:,4:9].sum(-1)],-1)
                    e=e+(groups*x.new_tensor([.2,-.1,.03])*w[:,None]*ops[k].pair_kernel((x[ii]-x[jj]).norm(dim=-1))[:,None]).sum()
                else:b,_=ops[k].energy_bilinears(x,q,tree,prepared=selected);e=e+(b*x.new_tensor([.2,-.1,.03])).sum()
            f,=torch.autograd.grad(-e,x,create_graph=True);kk=torch.arange(x.numel(),device='cuda',dtype=x.dtype);g=torch.Generator(device='cuda').manual_seed(8191)
            directions=[torch.cos(kk).reshape_as(x),torch.sin(kk).reshape_as(x),torch.randn(x.shape,device='cuda',generator=g)]
            hv=[torch.autograd.grad((f*d/d.norm()).sum(),x,retain_graph=True)[0].detach().cpu() for d in directions]
            return hv
        tree=base.tree_for(pos,anchors,L);prepared=base.operator_pair('sparse_leaf')[0].prepare(pos,tree)
        layers=sorted(set(tuple(sorted((L-tree.nodes[a].depth,L-tree.nodes[b].depth))) for a,b in prepared.far.pairs))
        total=evaluate(total=True);reference=evaluate(total=True,exact=True);difference=[a-b for a,b in zip(total,reference)];parts=[]
        for layer in layers:
            t=evaluate(layer);d=evaluate(layer,exact=True);delta=[a-b for a,b in zip(t,d)];parts.append(delta)
            state['attribution'].setdefault('layers',[]).append({'levels':list(layer),'HVP_error_norm':[float(v.norm()) for v in delta],
                'signed_projection_on_total':[float((v*e).sum()/e.norm().clamp_min(1e-30)) for v,e in zip(delta,difference)],
                'relative_error_vs_total_reference':[float(v.norm()/r.norm().clamp_min(1e-30)) for v,r in zip(delta,reference)]});save();print('Layer',layer,flush=True)
        summed=[sum(part[k] for part in parts) for k in range(3)]
        for u,v in zip(summed,difference):torch.testing.assert_close(u,v,atol=2e-9,rtol=2e-9)
        state['attribution'].update(directions=['cos','sin','random8191'],p=4,N=64,geometry='original development',sum_identity_passed=True,
            total_HVP_error_norm=[float(v.norm()) for v in difference],total_HVP_relative=[float(v.norm()/r.norm()) for v,r in zip(difference,reference)],
            vector_sum_residual_norm=[float((u-v).norm()) for u,v in zip(summed,difference)],
            cancellation_ratio=[float(sum(part[k].norm() for part in parts)/difference[k].norm()) for k in range(3)])
        torch.save({'parts':parts,'sum':summed,'total_error':difference,'reference':reference,'layers':layers},out/'signed_layer_vectors.pt')
        # One explicitly instrumented A4 step: exploratory attribution only,
        # excluded from the 8+5 benchmark and from any speed ranking.
        cpu,anchors,L=base.geometry(10,8.);gen=torch.Generator().manual_seed(4744)
        pos=(cpu+.003*torch.randn(cpu.shape,generator=gen)).cuda();base.ORDER=4;ops=base.operator_pair('sparse_leaf')
        for op in ops:op.exact_max_level=2
        theta=torch.linspace(.2,.8,18,device='cuda').reshape(2,9).requires_grad_(True);optimizer=torch.optim.Adam([theta],lr=0.)
        timings={}
        def timed(name,func):
            torch.cuda.synchronize();tick=time.perf_counter();value=func();torch.cuda.synchronize();timings[name]=time.perf_counter()-tick;return value
        x=pos.detach().clone().requires_grad_(True)
        tree=timed('build_tree',lambda:base.tree_for(x,anchors,L));prepared=timed('traversal_and_exact_partition',lambda:ops[0].prepare(x,tree))
        e=x.sum()*0+theta.sum()*0
        for k,op in enumerate(ops):
            b,st=timed('energy_kernel_'+str((1,6)[k]),lambda k=k,op=op:op.energy_bilinears(x,base.sources(x,theta,k),tree,prepared=prepared))
            e=e+(b*x.new_tensor([.2,-.1,.03])).sum()
        f=timed('force_autograd',lambda:torch.autograd.grad(-e,x,create_graph=True,retain_graph=True)[0])
        timed('loss_backward',lambda:base.objective(e,f,len(x)).backward());timed('zero_lr_Adam',optimizer.step)
        state['instrumented_A4_N1000_step']={'seconds':timings,'sum_seconds':sum(timings.values()),'scope':'Single cold-cache synchronized attribution step; not a benchmark or independent repeat; source computation included with each energy kernel'}
        state['completed']=True
    except Exception as exc:state['error']=repr(exc);(out/'failure.log').write_text(traceback.format_exc())
    finally:
        state['finished']=datetime.datetime.now(datetime.timezone.utc).isoformat();state['files_sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir() if p.is_file() and p.name!='status.json'};save()
    return 0 if state['completed'] else 1


if __name__=='__main__':raise SystemExit(main())
