import pytest
import torch

from biofmm.data import synthetic
from biofmm.fmm import FMM
from biofmm.hierarchy import build_hierarchy
from biofmm.soft_hierarchy import build_soft_hierarchy


@pytest.mark.parametrize('soft',[False,True])
@pytest.mark.parametrize('band',[(.001,.002),(.35,.5),(.9,1.2)])
def test_execution_preserves_energy_force_hessian_and_source_gradient(soft,band):
    torch.set_default_dtype(torch.float64)
    system=synthetic(16)
    def evaluate(reference):
        x=system.positions.clone().requires_grad_(True)
        amplitude=x.new_tensor(.7,requires_grad=True)
        q=amplitude*torch.sin(x[:,0])+.2*torch.cos(x[:,1])
        tree=(build_soft_hierarchy(x,system.atom_to_group,system.group_to_residue,anchors=system.anchors)
              if soft else build_hierarchy(x,system.atom_to_group,system.group_to_residue,anchors=system.anchors,leaf_size=1))
        fmm=FMM(p=2,smooth_mac=True,band=band,all_near_fastpath=not reference,cpu_decisions=not reference,
                batched_translations=not reference,packed_derivatives=not reference)
        energy,stats=fmm.evaluate(x,q,tree,return_stats=True)
        force,=torch.autograd.grad(-energy,x,create_graph=True,retain_graph=True)
        direction=torch.sin(torch.arange(x.numel(),dtype=x.dtype)).reshape_as(x)
        hvp,=torch.autograd.grad((force*direction).sum(),x,retain_graph=True)
        source_grad,=torch.autograd.grad(force.square().mean()+energy.square(),amplitude)
        return energy.detach(),force.detach(),hvp.detach(),source_grad.detach(),stats
    reference=evaluate(True)
    optimized=evaluate(False)
    for ref,opt in zip(reference[:4],optimized[:4]):
        torch.testing.assert_close(ref,opt,atol=1e-9,rtol=1e-10)
    if band==(.001,.002):
        assert optimized[4]['all_near_fastpath']
        assert optimized[4]['direct_pairs']==16*15//2


def test_hard_decision_schedule_preserves_interaction_cover():
    system=synthetic(32)
    tree=build_hierarchy(system.positions,system.atom_to_group,system.group_to_residue,anchors=system.anchors,leaf_size=1)
    ref=FMM(p=2,cpu_decisions=False,all_near_fastpath=False).evaluate(system.positions,system.charges,tree)
    opt=FMM(p=2).evaluate(system.positions,system.charges,tree)
    torch.testing.assert_close(ref,opt,atol=1e-10,rtol=1e-12)
