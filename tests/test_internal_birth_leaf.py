import math
import pytest,torch
from biofmm.data import synthetic
from biofmm.hierarchy import choose_anchors,body_frame
from biofmm.soft_hierarchy import build_soft_hierarchy
from biofmm.fmm import FMM


@pytest.mark.parametrize('method',['A','B'])
@pytest.mark.parametrize('compact',[False,True])
def test_internal_singleton_to_two_atom_birth_matches_two_jets(method,compact):
    torch.set_default_dtype(torch.float64);torch.set_num_threads(1);s=synthetic(16);anchors=choose_anchors(s.positions[:8])
    pos=s.positions.clone();o,R=body_frame(pos,anchors);cell=pos.new_tensor([43.,24.,24.]);frac=0.
    if compact:
        lo,hi=0.,1.
        for _ in range(60):
            mid=(lo+hi)/2;v=mid**3*(10+mid*(-15+6*mid))
            if v<.04:lo=mid
            else:hi=mid
        frac=(lo+hi)/2
    pos[15]=o+((cell+pos.new_tensor([frac,.5,.5]))*1.5-32)@R.T
    pos[14]=o+((cell+pos.new_tensor([1.05,.5,.5]))*1.5-32)@R.T
    d=torch.zeros_like(pos);d[15]=R[:,0]
    def run(delta):
        x=(pos+delta*d).clone().requires_grad_(True);theta=torch.linspace(.2,.8,9,requires_grad=True)
        q=torch.cat([torch.sin(x/7),torch.cos(x/9),torch.sin(x/11)],1)*theta
        tree=build_soft_hierarchy(x,list(range(16)),list(range(16)),anchors=anchors,radius_policy='singleton_exact',support_prune=(.01,.04) if compact else None)
        op=FMM(p=4,smooth_mac=True,kernel_scale=1.,pair_switch=(5,7),use_lattice_m2l=True,
               exact_max_level=2 if method=='A' else None,singleton_bivariate=method=='B')
        op.near_strategy='sparse_leaf';op.body_frame_energy=True;op.far_energy_recompute=True
        b,_=op.energy_bilinears(x,q,tree);e=(b*x.new_tensor([.2,-.1,.03])).sum();f,=torch.autograd.grad(-e,x,create_graph=True)
        h,=torch.autograd.grad((f*d).sum(),x,retain_graph=True)
        gt,=torch.autograd.grad(e.square()+f.square().mean(),theta);assert torch.isfinite(gt).all()
        nodes={tuple(tree.template_lattice_centers[k]):(6-node.depth,node.atoms) for k,node in enumerate(tree.nodes)}
        return f.detach(),h.detach(),nodes
    center=run(0);errors=[];jumps=[]
    for eps in (1e-3,3e-4,1e-4):
        minus,plus=run(-eps),run(eps)
        switches=[minus[2][key][0] for key in minus[2].keys()&plus[2].keys() if len(minus[2][key][1])==1 and len(plus[2][key][1])==2]
        assert 1 in switches and 2 in switches,'Must exercise internal singleton dispatch birth'
        errors.append(float((((plus[0]-minus[0])/(2*eps))-center[1]).norm()))
        jumps.append(float((plus[1]-minus[1]).norm()))
    assert errors[-1]<=.5*errors[0]+1e-8
    assert jumps[-1]<=.5*jumps[0]+1e-8
