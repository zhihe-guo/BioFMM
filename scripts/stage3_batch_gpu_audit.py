"""Real homogeneous and heterogeneous graph batches: no cross-graph derivatives."""
from pathlib import Path
import argparse,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from scripts.train_stage2 import reconstruct
from scripts.run_utils import Run
from biofmm.mace_adapter import graph_from_arrays,batch_graphs_from_arrays
from biofmm.hierarchy import choose_anchors
from biofmm.soft_hierarchy import build_soft_hierarchy


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--checkpoint',required=True);ap.add_argument('--data-root',required=True);ap.add_argument('--output',required=True);a=ap.parse_args()
    torch.set_default_dtype(torch.float64);torch.set_num_threads(1);state=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    systems=[]
    for name in ['bucky','tube']:
        with np.load(Path(a.data_root)/f'md22_{name}_quick.npz',allow_pickle=False) as f:
            systems.append({k:f[k] for k in f.files})
    run=Run(ROOT/a.output,'batch_gpu_audit',vars(a));rows=[]
    def tree(x,d):return build_soft_hierarchy(x,d['atom_to_group'],d['group_to_residue'],anchors=choose_anchors(torch.tensor(d['positions'][0])))
    try:
        for backend in ['direct','soft_support']:
            model,_=reconstruct(dict(state,config=dict(state['config'],backend=backend,p=3)),'cuda')
            params=[model.coefficients,model.sources[0].to_source.weight,next(model.backbone.parameters())]
            for indices in [[0,0],[0,1]]:
                selected=[systems[i] for i in indices];sizes=[len(s['atomic_numbers']) for s in selected];total=sum(sizes)
                zs=[torch.tensor(s['atomic_numbers'],device='cuda') for s in selected];energies=[];forces=[];hvps=[];grads=[]
                for d,z in zip(selected,zs):
                    x=torch.tensor(d['positions'][d['train_indices'][0]],device='cuda',requires_grad=True)
                    out=model(graph_from_arrays(x,z,state['elements'],neighbor_backend='cells'),tree(x,d) if backend!='direct' else None,training=True)
                    direction=torch.sin(torch.arange(x.numel(),device='cuda',dtype=x.dtype)).reshape_as(x)
                    hv,=torch.autograd.grad((out['forces']*direction).sum(),x,retain_graph=True)
                    gg=torch.autograd.grad(.001*out['energy'].square().sum()+out['forces'].square().sum()/(3*total),params)
                    energies.append(out['energy'].detach());forces.append(out['forces'].detach());hvps.append(hv.detach());grads.append([g.detach() for g in gg])
                xs=[torch.tensor(d['positions'][d['train_indices'][0]],device='cuda',requires_grad=True) for d in selected]
                graph=batch_graphs_from_arrays(xs,zs,state['elements']);x=graph['positions'];ptr=graph['ptr'].tolist()
                trees=[tree(x[lo:hi],d) for lo,hi,d in zip(ptr[:-1],ptr[1:],selected)] if backend!='direct' else None
                out=model(graph,trees,training=True)
                direction=torch.cat([torch.sin(torch.arange(n*3,device='cuda',dtype=x.dtype)).reshape(n,3) for n in sizes])
                hv,=torch.autograd.grad((out['forces']*direction).sum(),x,retain_graph=True)
                cross,=torch.autograd.grad(out['energy'][0],x,retain_graph=True)
                gg=torch.autograd.grad(.001*out['energy'].square().sum()+out['forces'].square().sum()/(3*total),params)
                diffs={}
                for name,u,v in [('energy',out['energy'],torch.cat(energies)),('force',out['forces'],torch.cat(forces)),('force_hvp',hv,torch.cat(hvps)),
                                 *[(name,g,grads[0][k]+grads[1][k]) for k,(name,g) in enumerate(zip(['readout_grad','source_grad','backbone_grad'],gg))]]:
                    torch.testing.assert_close(u,v,atol=2e-9,rtol=2e-9);diffs[name]=float((u-v).abs().max())
                cross_max=float(cross[sizes[0]:].abs().max());assert cross_max<1e-10
                rows.append({'backend':backend,'graph_atom_counts':sizes,'max_differences':diffs,'cross_graph_energy_gradient_max':cross_max})
        run.finish({'completed':True,'scope':'Same weights, per-graph versus pooled MACE and FMM forest, real 148/370 atom geometries','rows':rows})
    except BaseException:run.fail();raise


if __name__=='__main__':main()
