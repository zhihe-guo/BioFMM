import pytest,torch
from biofmm.data import synthetic
from biofmm.fmm import FMM
from biofmm.soft_hierarchy import build_soft_hierarchy


@pytest.mark.parametrize('forest',[False,True])
@pytest.mark.parametrize('lattice',[False,True])
def test_unique_grid_m2l_preserves_coordinates_hvp_and_source_gradient(forest,lattice):
    torch.set_default_dtype(torch.float64);torch.set_num_threads(1)
    s=synthetic(24);positions=s.positions.clone();positions[12:,0]+=18
    rotation=torch.tensor([[0.,1.,0.],[-1.,0.,0.],[0.,0.,1.]])
    def evaluate(unique):
        xs=[positions.clone()] if not forest else [positions.clone(),positions@rotation.T+torch.tensor([3.,1.,4.])]
        x=torch.cat(xs).requires_grad_(True);amplitude=x.new_tensor(.7,requires_grad=True);q=amplitude*torch.sin(x)
        op=FMM(p=2,kernel_scale=1.,pair_switch=(5,7),smooth_mac=True,use_unique_m2l=unique,dense_complement_threshold=256,use_lattice_m2l=lattice)
        trees=[build_soft_hierarchy(x[k*24:(k+1)*24],list(range(24)),list(range(24)),anchors=s.anchors) for k in range(len(xs))]
        if forest:tree,prepared=op.prepare_forest(x,trees,[0,24,48])
        else:tree=trees[0];prepared=op.prepare(x,tree)
        e,stats=op._evaluate_general(x,q,tree,return_stats=True,interaction_data=prepared)
        f,=torch.autograd.grad(-e,x,create_graph=True);direction=torch.cos(torch.arange(x.numel())).reshape_as(x)
        hv,=torch.autograd.grad((f*direction).sum(),x,retain_graph=True);grad,=torch.autograd.grad(e.square()+f.square().mean(),amplitude)
        assert stats['far_blocks']>0
        if unique:assert stats['unique_m2l_displacements']<stats['directed_m2l_blocks']
        return [v.detach() for v in [e,f,hv,grad]]
    for a,b in zip(evaluate(False),evaluate(True)):torch.testing.assert_close(a,b,atol=2e-9,rtol=2e-9)
