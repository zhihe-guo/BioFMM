import pytest,torch
from biofmm.data import synthetic
from biofmm.fmm import FMM
from biofmm.soft_hierarchy import build_soft_hierarchy


@pytest.mark.parametrize('power',[1,6])
def test_complement_preserves_energy_force_hvp_and_source_gradient(power):
    torch.set_default_dtype(torch.float64);torch.set_num_threads(1);s=synthetic(24)
    def evaluate(threshold):
        x=s.positions.clone();x[12:,0]+=15;x.requires_grad_(True);amp=x.new_tensor(.7,requires_grad=True)
        q=amp*(.2+torch.sin(x[:,0]))[:,None]
        tree=build_soft_hierarchy(x,list(range(24)),list(range(24)),anchors=s.anchors)
        op=FMM(p=2,kernel_power=power,kernel_scale=1.,smooth_mac=True,pair_switch=(5,7),dense_complement_threshold=threshold)
        e,stats=op.evaluate(x,q,tree,return_stats=True);f,=torch.autograd.grad(-e,x,create_graph=True)
        d=torch.sin(torch.arange(x.numel())).reshape_as(x);hf,=torch.autograd.grad((f*d).sum(),x,retain_graph=True)
        g,=torch.autograd.grad(e.square()+f.square().sum(),amp)
        return [v.detach() for v in [e,f,hf,g]],stats
    ref,_=evaluate(0);opt,stats=evaluate(256)
    assert stats['far_blocks']>0 and stats['near_weight_construction']=='one_minus_far_cover'
    for x,y in zip(ref,opt):torch.testing.assert_close(x,y,atol=2e-9,rtol=2e-9)
