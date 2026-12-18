import torch
from biofmm.data import synthetic
from biofmm.fmm import FMM
from biofmm.soft_hierarchy import build_soft_hierarchy


def test_singleton_certified_geometry_preserves_full_coordinate_chain():
    torch.set_default_dtype(torch.float64);torch.set_num_threads(1);s=synthetic(24)
    def evaluate(certified):
        x=s.positions.clone();x[12:,0]+=18;x.requires_grad_(True);amplitude=x.new_tensor(.7,requires_grad=True);q=amplitude*torch.sin(x)
        tree=build_soft_hierarchy(x,list(range(24)),list(range(24)),anchors=s.anchors,certified_geometry=certified)
        op=FMM(p=2,smooth_mac=True,pair_switch=(5,7),kernel_scale=1.,use_template_geometry=certified)
        prepared=op.prepare(x,tree)
        if certified:assert not prepared.far.weights.requires_grad and not prepared.near.weights.requires_grad
        e=op.evaluate(x,q,tree,prepared=prepared);f,=torch.autograd.grad(-e,x,create_graph=True)
        d=torch.sin(torch.arange(x.numel())).reshape_as(x);h,=torch.autograd.grad((f*d).sum(),x,retain_graph=True)
        g,=torch.autograd.grad(e.square()+f.square().mean(),amplitude)
        return [v.detach() for v in [e,f,h,g]]
    a=evaluate(False);b=evaluate(True)
    for x,y in zip(a,b):torch.testing.assert_close(x,y,atol=2e-9,rtol=2e-9)
