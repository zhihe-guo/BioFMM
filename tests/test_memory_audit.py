import pytest,torch
from biofmm.data import synthetic
from biofmm.energy_residual import build_warm_model
from biofmm.fmm import FMM
from biofmm.mace_adapter import batch_graphs_from_arrays
from biofmm.soft_hierarchy import build_soft_hierarchy
from scripts.train_md22 import make_model
from scripts.stage3_batch_gpu_audit_memory import quantities


@pytest.mark.parametrize('backend',['direct','soft'])
def test_memory_split_keeps_same_hvp_and_selected_partial_gradients(backend):
    torch.set_default_dtype(torch.float64);torch.set_num_threads(1);torch.manual_seed(1729)
    base=make_model([6,8],2,1,'local');parent={'config':{'channels':2,'p':1,'variant':'local'},'elements':[6,8],'model_state_dict':base.state_dict()}
    model,_=build_warm_model(parent,'energy',1729,[1,6],False,[5,7])
    with torch.no_grad():model.coefficients.fill_(.003)
    if backend=='soft':model.operators=[FMM(p=1,kernel_power=p,kernel_scale=1.,pair_switch=(5,7),smooth_mac=True,dense_complement_threshold=256) for p in [1,6]]
    systems=[synthetic(16),synthetic(24,seed=1730)]
    for s in systems:s.positions[len(s.positions)//2:,0]+=20
    def builder():
        xs=[s.positions.clone().requires_grad_(True) for s in systems];g=batch_graphs_from_arrays(xs,[s.atomic_numbers for s in systems],[6,8]);x=g['positions'];ptr=g['ptr'].tolist()
        trees=[build_soft_hierarchy(x[lo:hi],s.atom_to_group,s.group_to_residue,anchors=s.anchors) for lo,hi,s in zip(ptr[:-1],ptr[1:],systems)] if backend=='soft' else None
        return g,trees
    params=[model.coefficients,model.sources[0].to_source.weight,next(model.backbone.parameters())]
    g,tree=builder();x=g['positions'];out=model(g,tree,training=True)
    direction=torch.cat([torch.sin(torch.arange(n*3)).reshape(n,3) for n in [16,24]])
    hv,=torch.autograd.grad((out['forces']*direction).sum(),x,retain_graph=True)
    expected=[out['energy'].detach(),out['forces'].detach(),hv.detach()]
    gg=torch.autograd.grad(.001*out['energy'].square().sum()+out['forces'].square().sum()/120,params)
    actual=quantities(model,builder,params,40,[16,24])
    for a,b in zip([actual[k] for k in ['energy','force','force_hvp']],expected):torch.testing.assert_close(a,b,atol=2e-9,rtol=2e-9)
    for a,b in zip(actual['grads'],gg):torch.testing.assert_close(a,b,atol=2e-9,rtol=2e-9)
    assert actual['cross']<1e-10
