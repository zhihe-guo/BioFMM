import torch
from biofmm.data import synthetic
from biofmm.hierarchy import build_hierarchy
from biofmm.fmm import FMM
from biofmm.reference import COULOMB
from biofmm.taylor import Taylor

def test_field_energy_reciprocal_contract():
    s=synthetic(16);tree=build_hierarchy(s.positions,s.atom_to_group,s.group_to_residue,leaf_size=1)
    fmm=FMM(p=3,smooth_mac=True)
    fields=fmm.evaluate(s.positions,s.charges,tree,return_field=True)
    energy=fmm.evaluate(s.positions,s.charges,tree)
    torch.testing.assert_close(.5*(s.charges*fields[:,0]).sum(),energy)

def test_batched_m2l_and_tensor_components():
    torch.manual_seed(123)
    t=Taylor(3);m=torch.randn(2,20,9,dtype=torch.float64)
    d=torch.tensor([[8.,1.,2.],[4.,-3.,7.]],dtype=torch.float64)
    batch=torch.einsum('kab,kad->kbd',t.m2l_matrix(d),m)
    torch.testing.assert_close(batch,torch.stack([t.m2l(m[i],d[i]) for i in range(2)]))

def test_singleton_zero_offset_second_derivatives():
    # Regresses a real NaN in force-loss backward through x**0/x**1 at x=0.
    t=Taylor(3);x=torch.tensor([[1.,2.,3.]],dtype=torch.float64,requires_grad=True)
    q=torch.ones(1,1,dtype=x.dtype);m=t.p2m(x,q,x.mean(0))
    e=t.m2l(m,torch.tensor([4.,2.,1.],dtype=x.dtype)).sum()
    f,=torch.autograd.grad(e,x,create_graph=True)
    dd,=torch.autograd.grad(f.sum(),x)
    assert torch.isfinite(dd).all()
