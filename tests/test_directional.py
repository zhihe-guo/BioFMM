import pytest,torch
from biofmm.directional import HessianFMM,direct_hessian_field,hessian_kernel
from biofmm.data import synthetic
from biofmm.soft_hierarchy import build_soft_hierarchy


def test_hessian_matrix_is_actual_kernel_derivative():
    torch.set_default_dtype(torch.float64);x=torch.tensor([2.,-3.,4.],requires_grad=True)
    value=x.square().sum().pow(-.5);g,=torch.autograd.grad(value,x,create_graph=True)
    h=torch.stack([torch.autograd.grad(v,x,retain_graph=True)[0] for v in g])
    torch.testing.assert_close(h,hessian_kernel(x[None],switch=None)[0],atol=1e-12,rtol=1e-12)
    op=HessianFMM(p=0,pair_switch=None)
    torch.testing.assert_close(op.matrix(x[None])[0,0,0],h,atol=1e-12,rtol=1e-12)


@pytest.mark.parametrize('far',[False,True])
def test_hessian_FMM_force_hvp_and_parameter_chain(far):
    torch.set_default_dtype(torch.float64);torch.set_num_threads(1);s=synthetic(16);positions=s.positions.clone();positions[8:,0]+=20
    def evaluate(direct):
        x=positions.clone().requires_grad_(True);amp=x.new_tensor(.7,requires_grad=True);q=amp*torch.sin(x)
        if direct:field=direct_hessian_field(x,q)
        else:
            tree=build_soft_hierarchy(x,list(range(16)),list(range(16)),anchors=s.anchors,spacing=.5,levels=8)
            op=HessianFMM(p=3,theta=.4 if far else 0,kernel_scale=1.,pair_switch=(5,7),smooth_mac=far,band=(.15,.2),dense_complement_threshold=256)
            field,stats=op.evaluate(x,q,tree,return_field=True,return_stats=True)
            assert (stats['far_blocks']>0)==far
        e=.5*(q*field).sum();f,=torch.autograd.grad(-e,x,create_graph=True)
        d=torch.cos(torch.arange(x.numel())).reshape_as(x);hf,=torch.autograd.grad((f*d).sum(),x,retain_graph=True)
        ga,=torch.autograd.grad(e.square()+f.square().sum(),amp)
        return [v.detach() for v in [e,f,hf,ga]]
    a=evaluate(True);b=evaluate(False)
    for x,y in zip(a,b):torch.testing.assert_close(x,y,atol=2e-6 if far else 2e-10,rtol=2e-3 if far else 2e-9)
