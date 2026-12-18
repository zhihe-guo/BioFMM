import pytest
import torch

def test_cg_transport_covariance_and_force_backward():
    with torch.serialization.safe_globals([slice]):
        from e3nn import o3
    from biofmm.angular_transport import EquivariantAngularTransport
    torch.manual_seed(41)
    tr=EquivariantAngularTransport()
    q=torch.randn(3,4,9,dtype=torch.float64,requires_grad=True)
    d=torch.randn(3,3,dtype=torch.float64,requires_grad=True)+torch.tensor([3.,1.,2.])
    rotation=o3.rand_matrix(dtype=torch.float64)
    irr=o3.Irreps('1x0e+1x1o+1x2e')
    rep=irr.D_from_matrix(rotation)
    out=tr(q,d)
    transformed=tr(q@rep.T,d@rotation.T)
    torch.testing.assert_close(transformed,out@rep.T,atol=1e-8,rtol=1e-8)
    grad,=torch.autograd.grad(out.square().sum(),d,create_graph=True)
    grad.square().sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in tr.parameters())


def test_cg_coupled_fmm_energy_is_rotation_invariant():
    from biofmm.data import synthetic
    from biofmm.hierarchy import build_hierarchy
    from biofmm.fmm import FMM
    from biofmm.angular_transport import EquivariantAngularTransport
    with torch.serialization.safe_globals([slice]):from e3nn import o3
    torch.manual_seed(17)
    s=synthetic(16)
    tree=build_hierarchy(s.positions,s.atom_to_group,s.group_to_residue,leaf_size=1)
    fmm=FMM(p=2,smooth_mac=True);tr=EquivariantAngularTransport()
    q=torch.randn(16,9,dtype=torch.float64)
    rot=o3.rand_matrix(dtype=torch.float64);rep=o3.Irreps('0e+1o+2e').D_from_matrix(rot)
    e=fmm.evaluate(s.positions,q,tree,transport=tr)
    er=fmm.evaluate(s.positions@rot.T,q@rep.T,tree,transport=tr)
    torch.testing.assert_close(e,er,atol=2e-8,rtol=2e-8)
