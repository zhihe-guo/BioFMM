"""Independent full-atom moment sum versus hierarchical P2M/M2M, CPU."""
from pathlib import Path
import json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'artifacts/stage6_server/20261114/v21_1_source'))
import numpy as np,torch
from biofmm.hierarchy import choose_anchors
from biofmm.soft_hierarchy import build_soft_hierarchy
from biofmm.near_field import support_matrix
from biofmm.fmm import FMM
from biofmm.taylor import monomials

torch.set_default_dtype(torch.float64);torch.set_num_threads(1)
with np.load(ROOT/'artifacts/stage7_local/protein_1ubq/protein.npz') as data:
    mask=np.isin(data['residue_ids'],[0,1,74,75]);x=torch.tensor(data['positions'][mask],requires_grad=True);r=data['residue_ids'][mask]
_,res=np.unique(r,return_inverse=True);theta=torch.linspace(.4,1.2,9,requires_grad=True);q=torch.sin(x.norm(dim=-1)[:,None]/torch.arange(1,10))*theta
tree=build_soft_hierarchy(x,np.arange(len(x)),res,anchors=choose_anchors(x),levels=6,spacing=1.5,origin=(-32.,)*3,support_prune=(.01,.04))
op=FMM(p=3,smooth_mac=True);up,_,_=op._upward_batched(x,q,tree,tree.centers)
u,_=support_matrix(tree,x,all_nodes=True);raw=torch.stack([torch.einsum('na,nd,n->ad',monomials(x-c,3,divided=True),q,u[k]) for k,c in enumerate(tree.centers)])
torch.testing.assert_close(up,raw,atol=2e-9,rtol=2e-9)
# Normalize a projection to avoid mixing the units and magnitudes of moment orders.
projection=torch.cos(torch.arange(up.numel())).reshape_as(up)/(1+raw.detach().abs())
values=[]
for moment in [up,raw]:
    energy=(moment*projection).sum();f,=torch.autograd.grad(-energy,x,create_graph=True,retain_graph=True);d=torch.cos(torch.arange(x.numel())).reshape_as(x);d=d/d.norm();hv,=torch.autograd.grad((f*d).sum(),x,retain_graph=True);g,=torch.autograd.grad(energy.square()+.1*f.square().mean(),theta,retain_graph=True);values.append([v.detach() for v in [energy,f,hv,g]])
for a,b in zip(*values):torch.testing.assert_close(a,b,atol=2e-9,rtol=2e-9)
result={'completed':True,'atoms':len(x),'residue_units':4,'nodes':len(tree.nodes),'p':3,'all_moment_max_absolute_difference':float((up-raw).abs().max()),'energy_force_HVP_all9_source_gradient_max_differences':[float((a-b).abs().max()) for a,b in zip(*values)],'atol_rtol':2e-9,'scope':'Native two-terminal fragments, actual atom offsets retained. Independent dense atom moment sums versus P2M/M2M; no center-monopole replacement, no QM labels'}
(ROOT/'results/stage7_local/full_atomic_moment_identity.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
