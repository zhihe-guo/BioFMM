import torch

from biofmm.angular_transport import EquivariantAngularTransport
from biofmm.data import synthetic
from biofmm.fmm import FMM
from biofmm.hierarchy import build_hierarchy
from scripts.trained_nve import ExactPairOperator


def test_independent_directed_pairs_match_weighted_fmm_field_and_derivatives():
    torch.set_default_dtype(torch.float64);torch.set_num_threads(1);torch.manual_seed(311)
    system=synthetic(16)
    transport=EquivariantAngularTransport().double()
    def evaluate(direct):
        x=system.positions.clone().requires_grad_(True)
        q=torch.sin(x[:,0,None]+torch.arange(9)[None,:]*.2)
        tree=build_hierarchy(x,system.atom_to_group,system.group_to_residue,anchors=system.anchors,leaf_size=1)
        gate=lambda r:(1+.03*torch.log1p(r))[:,None].expand(-1,9)
        operator=(ExactPairOperator() if direct else FMM(p=2,theta=0,all_near_fastpath=False,cpu_decisions=False))
        field=operator.evaluate(x,q,tree,gate,return_field=True,transport=transport)
        energy=.5*(q*field).sum()
        force,=torch.autograd.grad(-energy,x,create_graph=True,retain_graph=True)
        hvp,=torch.autograd.grad(force.square().sum(),x)
        return field.detach(),force.detach(),hvp.detach()
    for ref,opt in zip(evaluate(False),evaluate(True)):
        torch.testing.assert_close(ref,opt,atol=1e-9,rtol=1e-10)
