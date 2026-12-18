import pytest
import torch
from biofmm.fmm import FMM
from biofmm.taylor import Taylor
from biofmm.energy_residual import DirectPairOperator
from biofmm.data import synthetic
from biofmm.soft_hierarchy import build_soft_hierarchy


@pytest.mark.parametrize('power',[1,2,4,6])
def test_power_derivatives_match_autograd(power):
    torch.set_default_dtype(torch.float64)
    t=Taylor(2,power);x=torch.tensor([2.,-3.,4.],requires_grad=True)
    value=x.square().sum().pow(-power/2)
    first,=torch.autograd.grad(value,x,create_graph=True)
    second=torch.stack([torch.autograd.grad(v,x,retain_graph=True)[0] for v in first])
    derivatives=t.derivative_values(x)
    for i in range(3):
        a=[0,0,0];a[i]=1
        torch.testing.assert_close(derivatives[t.dlookup[tuple(a)]],first[i])
        for j in range(3):
            a=[0,0,0];a[i]+=1;a[j]+=1
            torch.testing.assert_close(derivatives[t.dlookup[tuple(a)]],second[i,j])


@pytest.mark.parametrize('power',[1,2,4,6])
def test_switched_active_far_reference_force_hessian_and_exact_limit(power):
    torch.set_default_dtype(torch.float64);torch.set_num_threads(1)
    s=synthetic(16);position=s.positions.clone();position[8:,0]+=20
    groups=list(range(16));residues=groups
    def evaluate(batched,theta=.4):
        x=position.clone().requires_grad_(True)
        q=(.8+.1*torch.sin(x[:,0]))[:,None]
        tree=build_soft_hierarchy(x,groups,residues,anchors=s.anchors,spacing=.5,levels=8)
        op=FMM(p=2,theta=theta,kernel_power=power,kernel_scale=1.,pair_switch=(5.,7.),
               smooth_mac=theta!=0,batched_translations=batched,cpu_decisions=batched,
               all_near_fastpath=batched)
        e,stats=op.evaluate(x,q,tree,return_stats=True)
        f,=torch.autograd.grad(-e,x,create_graph=True)
        d=torch.cos(torch.arange(x.numel())).reshape_as(x)
        hv,=torch.autograd.grad((f*d).sum(),x)
        return e.detach(),f.detach(),hv.detach(),stats
    a=evaluate(False);b=evaluate(True)
    assert b[-1]['far_blocks']>0
    for aa,bb in zip(a[:3],b[:3]):torch.testing.assert_close(aa,bb,atol=1e-10,rtol=1e-9)
    x=position.clone().requires_grad_(True);q=(.8+.1*torch.sin(x[:,0]))[:,None]
    direct=DirectPairOperator(power,1.,(5.,7.)).evaluate(x,q)
    force,=torch.autograd.grad(-direct,x,create_graph=True)
    hess,=torch.autograd.grad((force*torch.cos(torch.arange(x.numel())).reshape_as(x)).sum(),x)
    exact=evaluate(True,theta=0)
    for aa,bb in zip((direct.detach(),force.detach(),hess.detach()),exact[:3]):
        torch.testing.assert_close(aa,bb,atol=1e-10,rtol=1e-9)
