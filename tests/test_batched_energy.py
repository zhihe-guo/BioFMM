import pytest,torch
from biofmm.data import synthetic
from biofmm.energy_residual import build_warm_model
from biofmm.mace_adapter import graph_from_arrays,batch_graphs_from_arrays
from biofmm.soft_hierarchy import build_soft_hierarchy
from biofmm.fmm import FMM
from scripts.train_md22 import make_model


def test_cell_neighbor_list_matches_dense():
    torch.set_default_dtype(torch.float64)
    for n in [16,32,80]:
        s=synthetic(n);a=graph_from_arrays(s.positions,s.atomic_numbers,[6,8]);b=graph_from_arrays(s.positions,s.atomic_numbers,[6,8],neighbor_backend='cells')
        assert torch.equal(a['edge_index'],b['edge_index'])


@pytest.mark.parametrize('backend',['direct','soft','soft_complement'])
def test_disconnected_batch_energy_force_hvp_and_parameter_gradients(backend):
    torch.set_default_dtype(torch.float64);torch.set_num_threads(1);torch.manual_seed(1729)
    base=make_model([6,8],2,1,'local');parent={'config':{'channels':2,'p':1,'variant':'local'},'elements':[6,8],'model_state_dict':base.state_dict()}
    model,_=build_warm_model(parent,'energy',1729,[1,6],False,[5,7])
    with torch.no_grad():model.coefficients.fill_(.003)
    if backend!='direct':model.operators=[FMM(p=1,kernel_power=p,kernel_scale=1.,pair_switch=(5,7),smooth_mac=True,dense_complement_threshold=256 if backend=='soft_complement' else 0) for p in [1,6]]
    systems=[synthetic(16),synthetic(24,seed=1730)]
    for s in systems:s.positions[len(s.positions)//2:,0]+=20
    def tree(x,s):return build_soft_hierarchy(x,s.atom_to_group,s.group_to_residue,anchors=s.anchors)
    energies=[];forces=[];hvps=[];grads=[]
    params=[model.coefficients,model.sources[0].to_source.weight,next(model.backbone.parameters())]
    for s in systems:
        x=s.positions.clone().requires_grad_(True);out=model(graph_from_arrays(x,s.atomic_numbers,[6,8]),tree(x,s) if backend!='direct' else None,training=True)
        d=torch.cos(torch.arange(x.numel())).reshape_as(x);hv,=torch.autograd.grad((out['forces']*d).sum(),x,retain_graph=True)
        loss=.001*out['energy'].square().sum()+out['forces'].square().sum()/120
        grads.append(torch.autograd.grad(loss,params));energies.append(out['energy'].detach());forces.append(out['forces'].detach());hvps.append(hv.detach())
    xs=[s.positions.clone().requires_grad_(True) for s in systems]
    g=batch_graphs_from_arrays(xs,[s.atomic_numbers for s in systems],[6,8]);x=g['positions'];ptr=g['ptr'].tolist()
    trees=[tree(x[lo:hi],s) for lo,hi,s in zip(ptr[:-1],ptr[1:],systems)] if backend!='direct' else None
    out=model(g,trees,training=True)
    d=torch.cat([torch.cos(torch.arange(s.positions.numel())).reshape_as(s.positions) for s in systems])
    hv,=torch.autograd.grad((out['forces']*d).sum(),x,retain_graph=True)
    first,=torch.autograd.grad(out['energy'][0],x,retain_graph=True)
    torch.testing.assert_close(first[16:],torch.zeros_like(first[16:]),atol=1e-11,rtol=0)
    gg=torch.autograd.grad(.001*out['energy'].square().sum()+out['forces'].square().sum()/120,params)
    for a,b in [(out['energy'],torch.cat(energies)),(out['forces'],torch.cat(forces)),(hv,torch.cat(hvps))]:torch.testing.assert_close(a,b,atol=2e-8,rtol=2e-8)
    for i,g in enumerate(gg):torch.testing.assert_close(g,grads[0][i]+grads[1][i],atol=2e-8,rtol=2e-8)
