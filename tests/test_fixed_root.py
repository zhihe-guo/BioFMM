import numpy as np
import pytest
import torch
from biofmm.data import synthetic
from biofmm.hierarchy import build_hierarchy
from biofmm.fmm import FMM
from biofmm.reference import coulomb_energy_forces


def test_shared_fixed_root_preserves_coverage_covariance_and_exact_pair_limit():
    torch.set_default_dtype(torch.float64);system=synthetic(32)
    def build(x,**kwargs):return build_hierarchy(x,system.atom_to_group,system.group_to_residue,anchors=system.anchors,
        origin=(-32.,-32.,-32.),root_width=96.,max_depth=6,leaf_size=1,**kwargs)
    x=system.positions.clone().requires_grad_(True);tree=build(x)
    op=FMM(p=2,smooth_mac=True);c,r=op.geometry(x,tree);far,near=op.interactions(tree,c,r)
    coverage=tree.pair_coverage(far+near)
    assert np.all(coverage[np.triu_indices(32,1)]>=1)
    rotation,_=torch.linalg.qr(torch.tensor([[.3,.8,.1],[.6,-.3,.2],[.1,.2,.7]]))
    assert tree.signature==build(x@rotation.T+7).signature
    energy=FMM(theta=0).evaluate(x,system.charges,tree);force,=torch.autograd.grad(-energy,x)
    er,fr=coulomb_energy_forces(x,system.charges)
    torch.testing.assert_close(energy,er,atol=1e-11,rtol=1e-11)
    torch.testing.assert_close(force,fr,atol=1e-10,rtol=1e-10)
    with pytest.raises(ValueError,match='root domain exceeded'):
        build_hierarchy(x,system.atom_to_group,system.group_to_residue,anchors=system.anchors,
                        origin=(100.,100.,100.),root_width=1.)
