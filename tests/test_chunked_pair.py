import pytest,torch
from biofmm.data import synthetic
from biofmm.energy_residual import DirectPairOperator


@pytest.mark.parametrize('power',[1,6])
def test_chunked_exact_pair_force_hvp_and_source_gradient(power):
    torch.set_default_dtype(torch.float64);torch.set_num_threads(1);system=synthetic(16)
    def evaluate(chunk):
        x=system.positions.clone().requires_grad_(True);amp=x.new_tensor(.7,requires_grad=True)
        q=amp*torch.sin(x[:,0:1]*torch.arange(1,10,dtype=x.dtype)[None,:])
        op=DirectPairOperator(power,1.,(5,7));op.chunk_size=chunk
        energy=op.evaluate(x,q);force,=torch.autograd.grad(-energy,x,create_graph=True)
        direction=torch.cos(torch.arange(x.numel())).reshape_as(x)
        hvp,=torch.autograd.grad((force*direction).sum(),x,retain_graph=True)
        grad,=torch.autograd.grad(energy.square()+force.square().sum(),amp)
        return [v.detach() for v in [energy,force,hvp,grad]]
    a=evaluate(None);b=evaluate(7)
    for x,y in zip(a,b):torch.testing.assert_close(x,y,atol=1e-11,rtol=1e-11)
