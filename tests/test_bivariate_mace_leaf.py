"""Cloud integration check: local feature/source chains and all model parameters."""
import torch
from biofmm.data import synthetic
from biofmm.energy_residual import build_warm_model
from biofmm.fmm import FMM
from biofmm.mace_adapter import graph_from_arrays
from biofmm.soft_hierarchy import build_soft_hierarchy
from scripts.train_md22 import make_model


def test_bivariate_mace_all_parameters():
    torch.set_default_dtype(torch.float64);torch.set_num_threads(1);torch.manual_seed(1729)
    system=synthetic(16)
    from scripts.stage8_structure_and_cost import geometry
    from biofmm.hierarchy import choose_anchors
    points,_,_=geometry(2,8.);system.positions=torch.cat([points,points+points.new_tensor([24.,0,0])]);system.positions[9]=system.positions[8]+points.new_tensor([1.3,.2,.1]);system.anchors=choose_anchors(system.positions)
    base=make_model([6,8],2,1,'local')
    parent={'config':{'channels':2,'p':1,'variant':'local'},'elements':[6,8],'model_state_dict':base.state_dict()}
    model,_=build_warm_model(parent,'energy',1729,[1,6],False,[5,7])
    with torch.no_grad():model.coefficients.fill_(.003)
    model.energy_only_execution=True
    def evaluate(strategy,backward=False):
        model.zero_grad(set_to_none=True)
        model.operators=[FMM(p=4,kernel_power=k,kernel_scale=1.,smooth_mac=True,
            pair_switch=(5,7),use_lattice_m2l=True,singleton_bivariate=strategy=='sparse_leaf') for k in (1,6)]
        for op in model.operators:
            op.near_strategy=strategy;op.body_frame_energy=True
            op.far_energy_recompute=True;op.m2l_chunk_size=64
        x=system.positions.clone().requires_grad_(True)
        tree=build_soft_hierarchy(x,list(range(16)),list(range(16)),
                                  anchors=system.anchors,radius_policy='singleton_exact',support_prune=(.005,.025))
        out=model(graph_from_arrays(x,system.atomic_numbers,[6,8]),tree,training=True)
        e,f=out['energy'],out['forces']
        objective=.001*(e.sum()/len(x)).square()+.1*f.square().mean()
        if backward:
            objective.backward();return [p.grad.detach().clone() if p.grad is not None else None for p in model.parameters()]
        direction=torch.sin(torch.arange(x.numel())).reshape_as(x)
        hv,=torch.autograd.grad((f*direction).sum(),x,retain_graph=True)
        grads=torch.autograd.grad(objective,list(model.parameters()),allow_unused=True)
        return [v.detach() if v is not None else None for v in (e,f,hv,*grads)]
    reference=evaluate('complement_chunked');sparse=evaluate('sparse_leaf')
    assert len(reference)>12
    for a,b in zip(reference,sparse):
        if a is None:assert b is None
        else:torch.testing.assert_close(a,b,atol=2e-9,rtol=2e-9)
    for a,b in zip(sparse[3:],evaluate('sparse_leaf',backward=True)):
        if a is None:assert b is None
        else:torch.testing.assert_close(a,b,atol=2e-9,rtol=2e-9)

