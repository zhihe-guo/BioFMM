import pytest,torch
from biofmm.far_energy import mutual_energy,groups
torch.set_default_dtype(torch.float64)

@pytest.mark.parametrize('alias',[False,True])
def test_recursive_energy_all_derivatives_with_shared_ancestors(alias):
    torch.set_num_threads(1);torch.manual_seed(19);base=torch.randn(5,3,9)
    src=torch.tensor([0,1,3,2,0,4,1]);dst=torch.tensor([2,3,4,4,1,0,4]);mapping=torch.tensor([0,1,2,1,0,2,0])
    def evaluate(custom):
        x=base.clone().requires_grad_(True);a=x.sin();b=a if alias else x.cos();k=x.flatten()[:27].reshape(3,3,3).cos();w=x.flatten()[30:37].sigmoid()
        e=mutual_energy(a,b,k,w,src,dst,mapping,2) if custom else (groups(torch.einsum('kad,kab,kbd->kd',a[src],k[mapping],b[dst]))*w[:,None]).sum(0)
        value=(e*torch.tensor([.2,-.4,.1])).sum();f,=torch.autograd.grad(value,x,create_graph=True);d=torch.sin(torch.arange(x.numel())).reshape_as(x)
        hv,=torch.autograd.grad((f*d).sum(),x,create_graph=True,retain_graph=True);third,=torch.autograd.grad((hv*d).sum(),x,retain_graph=True)
        lossgrad,=torch.autograd.grad(value.square()+.1*f.square().mean(),x)
        return [v.detach() for v in [e,f,hv,third,lossgrad]]
    for a,b in zip(evaluate(False),evaluate(True)):torch.testing.assert_close(a,b,atol=2e-10,rtol=2e-10)

def test_constant_kernel_and_weights_still_support_double_backward():
    torch.manual_seed(12);a=torch.randn(3,2,9,dtype=torch.float64,requires_grad=True);k=torch.randn(2,2,2,dtype=torch.float64);w=torch.ones(4,dtype=torch.float64);s=torch.tensor([0,1,2,0]);t=torch.tensor([1,2,0,2]);m=torch.tensor([0,1,0,1])
    e=mutual_energy(a,a,k,w,s,t,m,3).sum();f,=torch.autograd.grad(e,a,create_graph=True);h,=torch.autograd.grad(f.square().sum(),a);assert torch.isfinite(h).all()
