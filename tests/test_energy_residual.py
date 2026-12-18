import torch

from biofmm.data import synthetic
from biofmm.energy_residual import build_warm_model
from biofmm.mace_adapter import graph_from_arrays
from scripts.train_md22 import make_model


def fixture():
    torch.set_default_dtype(torch.float64);torch.set_num_threads(1);torch.manual_seed(29)
    system=synthetic(16)
    elements=[6,8];base=make_model(elements,2,1,'local')
    parent={'config':{'channels':2,'p':1,'variant':'local'},'elements':elements,'model_state_dict':base.state_dict()}
    return system,elements,base,parent


def batch(system,elements,x=None):
    x=system.positions.clone().requires_grad_(True) if x is None else x
    return graph_from_arrays(x,system.atomic_numbers,elements)


def test_zero_readout_and_feature_gain_recover_original_backbone():
    system,elements,base,parent=fixture()
    reference=base(batch(system,elements),training=False,compute_force=True)
    models=[]
    for arm in ['feature','energy']:
        model,_=build_warm_model(parent,arm)
        output=model(batch(system,elements),None,training=False,compute_force=True)
        torch.testing.assert_close(output['energy'],reference['energy'],atol=1e-12,rtol=1e-12)
        torch.testing.assert_close(output['forces'],reference['forces'],atol=1e-12,rtol=1e-12)
        models.append(model)
    product=models[0].backbone.products[0];source=models[1].sources[0]
    for name in ['to_source','radial','angular']:
        a=getattr(product,name).state_dict();b=getattr(source,name).state_dict()
        for key in a:torch.testing.assert_close(a[key],b[key],atol=0,rtol=0)


def test_frozen_backbone_keeps_force_chain_and_branch_opens():
    system,elements,_,parent=fixture();model,local=build_warm_model(parent,'energy')
    for parameter in local.values():parameter.requires_grad_(False)
    with torch.no_grad():
        _,_,norm=model.components(batch(system,elements))
        model.scales.copy_(norm.clamp_min(1e-25))
    output=model(batch(system,elements),training=True)
    output['forces'].square().mean().backward()
    assert model.coefficients.grad.abs().max()>1e-15
    assert all(p.grad is None for p in local.values())
    model.zero_grad(set_to_none=True)
    with torch.no_grad():model.coefficients.fill_(.001)
    data=batch(system,elements);output=model(data,training=True)
    (output['forces'].square().mean()+output['energy'].square().sum()).backward()
    assert model.sources[0].to_source.weight.grad.abs().max()>1e-12
    # A detached feature tap would fail this finite-difference force check.
    direction=torch.sin(torch.arange(system.positions.numel())).reshape_as(system.positions)
    direction=direction/direction.norm();eps=2e-5
    values=[]
    for sign in [-1,1]:
        x=(system.positions+sign*eps*direction).clone().requires_grad_(True)
        values.append(model(batch(system,elements,x),compute_force=False)['energy'].sum().detach())
    fd=-(values[1]-values[0])/(2*eps)
    torch.testing.assert_close((output['forces'].detach()*direction).sum(),fd,atol=2e-6,rtol=2e-6)


def test_nonzero_residual_directional_second_derivative():
    system,elements,_,parent=fixture();model,_=build_warm_model(parent,'energy')
    with torch.no_grad():model.coefficients.fill_(.01)
    x=system.positions.clone().requires_grad_(True)
    out=model(batch(system,elements,x),training=True)
    direction=torch.cos(torch.arange(x.numel(),dtype=x.dtype)).reshape_as(x);direction/=direction.norm()
    hvp,=torch.autograd.grad((out['forces']*direction).sum(),x)
    eps=2e-5;forces=[]
    for sign in [-1,1]:
        xx=(x.detach()+sign*eps*direction).requires_grad_(True)
        forces.append(model(batch(system,elements,xx),training=False)['forces'].detach())
    torch.testing.assert_close(hvp,(forces[1]-forces[0])/(2*eps),atol=2e-6,rtol=2e-5)
