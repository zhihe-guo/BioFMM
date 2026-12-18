import pytest,torch
from types import SimpleNamespace
from biofmm.far_energy import mutual_energy,groups
from biofmm.near_field import near_energy
def test_force_loss_gradient_for_learned_readout_and_coordinate_mixed_derivative():
    torch.set_default_dtype(torch.float64);torch.manual_seed(82);base=torch.randn(4,2,9);src=torch.tensor([0,1,2,3,0]);dst=torch.tensor([1,2,3,0,2]);mapping=torch.tensor([0,1,0,1,0]);kernel=torch.randn(2,2,2)
    def quantities(custom):
        x=base.clone().requires_grad_(True);c=torch.tensor([.2,-.3,.8],requires_grad=True);a=x.sin();b=x.cos();w=x.flatten()[:5].sigmoid()
        values=mutual_energy(a,b,kernel,w,src,dst,mapping,2) if custom else (groups(torch.einsum('kad,kab,kbd->kd',a[src],kernel[mapping],b[dst]))*w[:,None]).sum(0)
        energy=(values*c).sum();force,=torch.autograd.grad(energy,x,create_graph=True);gx,gc=torch.autograd.grad(energy.square()+force.square().mean(),(x,c),create_graph=True);mixed,=torch.autograd.grad(gc.sum(),x)
        return [v.detach() for v in [gx,gc,mixed]]
    for a,b in zip(quantities(False),quantities(True)):torch.testing.assert_close(a,b,atol=2e-10,rtol=2e-10)
def test_pair_tile_guard_rejects_multigraph_and_zero_width():
    x=torch.zeros((3,3));q=torch.zeros((3,9));op=SimpleNamespace(near_pair_columns=4)
    with pytest.raises(NotImplementedError):near_energy(op,x,q,SimpleNamespace(ptr=[0,1,3]),None,None,None)
    op.near_pair_columns=0
    with pytest.raises(ValueError):near_energy(op,x,q,SimpleNamespace(),None,None,None)
