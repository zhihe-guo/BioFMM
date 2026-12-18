"""Memory-bounded batch correctness: coordinate and selected-parameter passes separate."""
from pathlib import Path
import argparse,gc,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from scripts.train_stage2 import reconstruct
from scripts.run_utils import Run
from biofmm.mace_adapter import graph_from_arrays,batch_graphs_from_arrays
from biofmm.hierarchy import choose_anchors
from biofmm.soft_hierarchy import build_soft_hierarchy


def quantities(model,builder,params,total,sizes):
    """Same partial derivatives; avoid retaining a full HVP graph for another pass."""
    for p in model.parameters():p.requires_grad_(False)
    graph,tree=builder();x=graph['positions'];cuda=x.device.type=='cuda'
    if cuda:torch.cuda.reset_peak_memory_stats()
    out=model(graph,tree,training=True)
    energy=out['energy'].detach();force=out['forces'].detach()
    direction=torch.cat([torch.sin(torch.arange(n*3,device=x.device,dtype=x.dtype)).reshape(n,3) for n in sizes])
    cross=None
    if len(sizes)>1:
        c,=torch.autograd.grad(out['energy'][0],x,retain_graph=True);cross=float(c[sizes[0]:].abs().max());del c
    hv,=torch.autograd.grad((out['forces']*direction).sum(),x)
    hv=hv.detach();coordinate_peak=torch.cuda.max_memory_allocated() if cuda else None;del out,graph,tree,x,direction
    for p in params:p.requires_grad_(True)
    graph,tree=builder()
    if cuda:torch.cuda.reset_peak_memory_stats()
    out=model(graph,tree,training=True)
    gg=torch.autograd.grad(.001*out['energy'].square().sum()+out['forces'].square().sum()/(3*total),params)
    result={'energy':energy,'force':force,'force_hvp':hv,'grads':[g.detach() for g in gg],'cross':cross,
        'coordinate_peak_bytes':coordinate_peak,'selected_gradient_peak_bytes':torch.cuda.max_memory_allocated() if cuda else None}
    return result


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--checkpoint',required=True);ap.add_argument('--data-root',required=True);ap.add_argument('--output',required=True)
    ap.add_argument('--backends',nargs='+',default=['direct','soft_support']);a=ap.parse_args()
    torch.set_default_dtype(torch.float64);torch.set_num_threads(1);state=torch.load(a.checkpoint,map_location='cpu',weights_only=True);systems=[]
    for name in ['bucky','tube']:
        with np.load(Path(a.data_root)/f'md22_{name}_quick.npz',allow_pickle=False) as f:d={k:f[k] for k in f.files}
        d['anchors']=choose_anchors(torch.tensor(d['positions'][0]));systems.append(d)
    run=Run(ROOT/a.output,'batch_memory_audit',vars(a));rows=[]
    def builder(selected,backend):
        xs=[torch.tensor(s['positions'][s['train_indices'][0]],device='cuda',requires_grad=True) for s in selected]
        zs=[torch.tensor(s['atomic_numbers'],device='cuda') for s in selected]
        graph=graph_from_arrays(xs[0],zs[0],state['elements'],neighbor_backend='cells') if len(selected)==1 else batch_graphs_from_arrays(xs,zs,state['elements'],neighbor_backend='cells')
        x=graph['positions'];ptr=graph['ptr'].tolist();trees=None
        if backend!='direct':
            trees=[build_soft_hierarchy(x[lo:hi],s['atom_to_group'],s['group_to_residue'],anchors=s['anchors']) for lo,hi,s in zip(ptr[:-1],ptr[1:],selected)]
            if len(trees)==1:trees=trees[0]
        return graph,trees
    try:
        for backend in a.backends:
            for indices in [[0,0],[0,1]]:
                model,_=reconstruct(dict(state,config=dict(state['config'],backend=backend,p=3)),'cuda');params=[model.coefficients,model.sources[0].to_source.weight,next(model.backbone.parameters())]
                selected=[systems[i] for i in indices];sizes=[len(s['atomic_numbers']) for s in selected];total=sum(sizes)
                try:
                    references=[]
                    for number,s in enumerate(selected):
                        run.say(f'{backend} {sizes} separate graph {number}')
                        references.append(quantities(model,lambda s=s:builder([s],backend),params,total,[len(s['atomic_numbers'])]))
                    run.say(f'{backend} {sizes} pooled graph')
                    pooled=quantities(model,lambda:builder(selected,backend),params,total,sizes);differences={}
                    for name in ['energy','force','force_hvp']:
                        reference=torch.cat([r[name] for r in references]);torch.testing.assert_close(pooled[name],reference,atol=2e-9,rtol=2e-9)
                        differences[name]=float((pooled[name]-reference).abs().max())
                    for k,name in enumerate(['readout_grad','source_grad','backbone_grad']):
                        reference=sum(r['grads'][k] for r in references);torch.testing.assert_close(pooled['grads'][k],reference,atol=2e-9,rtol=2e-9);differences[name]=float((pooled['grads'][k]-reference).abs().max())
                    assert pooled['cross']<1e-10
                    rows.append({'backend':backend,'graph_atom_counts':sizes,'completed':True,'max_differences':differences,'cross_graph_energy_gradient_max':pooled['cross'],
                        'coordinate_peak_bytes':pooled['coordinate_peak_bytes'],'selected_gradient_peak_bytes':pooled['selected_gradient_peak_bytes']})
                    del pooled,references
                except torch.cuda.OutOfMemoryError:rows.append({'backend':backend,'graph_atom_counts':sizes,'completed':False,'OOM':True})
                finally:del model,params;gc.collect();torch.cuda.empty_cache()
                run.save('rows.json',rows)
        run.finish({'completed':all(r['completed'] for r in rows),'scope':'Separate coordinate-HVP and three selected partial-parameter-gradient forwards; mathematically same partials. This is not a full-parameter training memory benchmark.','rows':rows})
    except BaseException:run.fail();raise


if __name__=='__main__':main()
