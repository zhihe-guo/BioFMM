import pytest,torch
from torch.utils.checkpoint import checkpoint,set_checkpoint_early_stop
from biofmm.data import synthetic
from biofmm.fmm import FMM
from biofmm.soft_hierarchy import build_soft_hierarchy
from biofmm.energy_residual import build_warm_model
from biofmm.mace_adapter import graph_from_arrays
from scripts.train_md22 import make_model


def test_streamed_checkpoint_keeps_force_hvp_and_amplitude_gradient():
    torch.set_default_dtype(torch.float64);torch.set_num_threads(1);s=synthetic(24);positions=s.positions.clone();positions[12:,0]+=18
    def evaluate(streamed):
        x=positions.clone().requires_grad_(True);amplitude=x.new_tensor(.7,requires_grad=True)
        def fn(xx,amp):
            op=FMM(p=2,kernel_scale=1.,pair_switch=(5,7),smooth_mac=True,dense_complement_threshold=256,m2l_chunk_size=128 if streamed else 0,checkpoint_m2l_chunks=streamed)
            tree=build_soft_hierarchy(xx,list(range(24)),list(range(24)),anchors=s.anchors);e,stats=op.evaluate(xx,amp*torch.sin(xx),tree,return_stats=True)
            assert stats['far_blocks']>0
            f,=torch.autograd.grad(-e,xx,create_graph=True,retain_graph=True);return e,f
        e,f=checkpoint(fn,x,amplitude,use_reentrant=False) if streamed else fn(x,amplitude)
        d=torch.sin(torch.arange(x.numel())).reshape_as(x);h,=torch.autograd.grad((f*d).sum(),x,retain_graph=True);g,=torch.autograd.grad(e.square()+f.square().mean(),amplitude)
        return [v.detach() for v in [e,f,h,g]]
    for a,b in zip(evaluate(False),evaluate(True)):torch.testing.assert_close(a,b,atol=2e-9,rtol=2e-9)


@pytest.mark.parametrize('parameter_subset',['selected','all'])
@pytest.mark.parametrize('training',[True,False])
def test_model_force_checkpoint_keeps_full_parameter_chain(training,parameter_subset):
    torch.set_default_dtype(torch.float64);torch.set_num_threads(1);torch.manual_seed(1729);s=synthetic(16);s.positions[8:,0]+=20
    base=make_model([6,8],2,1,'local');parent={'config':{'channels':2,'p':1,'variant':'local'},'elements':[6,8],'model_state_dict':base.state_dict()}
    model,_=build_warm_model(parent,'energy',1729,[1,6],False,[5,7])
    with torch.no_grad():model.coefficients.fill_(.003)
    params=list(model.parameters()) if parameter_subset=='all' else [model.coefficients,model.sources[0].to_source.weight,next(model.backbone.parameters())]
    def evaluate(streamed):
        for p in model.parameters():p.requires_grad_(training)
        model.operators=[FMM(p=1,kernel_power=m,kernel_scale=1.,pair_switch=(5,7),smooth_mac=True,dense_complement_threshold=256,m2l_chunk_size=64 if streamed else 0,checkpoint_m2l_chunks=streamed) for m in [1,6]]
        x=s.positions.clone().requires_grad_(True)
        def fn(xx):
            tree=build_soft_hierarchy(xx,s.atom_to_group,s.group_to_residue,anchors=s.anchors);out=model(graph_from_arrays(xx,s.atomic_numbers,[6,8]),tree,training=training)
            return out['energy'],out['forces']
        if streamed and training:
            with set_checkpoint_early_stop(False):e,f=checkpoint(fn,x,use_reentrant=False)
        else:e,f=fn(x)
        gg=torch.autograd.grad(.01*e.square().sum()+f.square().mean(),params,allow_unused=True) if training else []
        return [e.detach(),f.detach(),*[g.detach() if g is not None else None for g in gg]]
    for a,b in zip(evaluate(False),evaluate(True)):
        if a is None:assert b is None
        else:torch.testing.assert_close(a,b,atol=2e-9,rtol=2e-9)
