import pytest,torch
from biofmm.data import synthetic
from biofmm.soft_hierarchy import build_soft_hierarchy
from biofmm.fmm import FMM
from biofmm.energy_residual import build_warm_model
from biofmm.mace_adapter import graph_from_arrays
from scripts.train_md22 import make_model

torch.set_default_dtype(torch.float64);torch.set_num_threads(1)

@pytest.mark.parametrize('power',[1,6])
@pytest.mark.parametrize('stream',[False,True])
def test_mutual_energy_matches_fields_for_coordinates_hvp_and_all_source_parameters(power,stream):
    s=synthetic(24);positions=s.positions.clone();positions[12:,0]+=40
    def evaluate(energy_only):
        x=positions.clone().requires_grad_(True);theta=torch.linspace(.2,.8,9,requires_grad=True)
        q=torch.cat([torch.sin(x/7),torch.cos(x/9),torch.sin(x/11)],1)*theta
        tree=build_soft_hierarchy(x,list(range(24)),list(range(24)),anchors=s.anchors,levels=5,spacing=94.5/31,radius_policy='singleton_exact',support_prune=(.005,.025))
        op=FMM(p=2,kernel_power=power,kernel_scale=1.,smooth_mac=True,pair_switch=(5,7),dense_complement_threshold=256,use_lattice_m2l=True,m2l_chunk_size=64 if stream else 0,checkpoint_m2l_chunks=stream)
        if energy_only:bilinear,stats=op.energy_bilinears(x,q,tree)
        else:
            field,stats=op.evaluate(x,q,tree,return_field=True,return_stats=True);v=.5*q*field;bilinear=torch.stack([v[:,0].sum(),v[:,1:4].sum(),v[:,4:9].sum()])
        assert stats['far_blocks']>0
        e=(bilinear*torch.tensor([.2,-.1,.03])).sum();f,=torch.autograd.grad(-e,x,create_graph=True);d=torch.cos(torch.arange(x.numel())).reshape_as(x)
        h,=torch.autograd.grad((f*d).sum(),x,retain_graph=True);g,=torch.autograd.grad(e.square()+f.square().mean(),theta)
        return [v.detach() for v in [bilinear,f,h,g]]
    for a,b in zip(evaluate(False),evaluate(True)):torch.testing.assert_close(a,b,atol=2e-9,rtol=2e-9)

@pytest.mark.parametrize('backend',['direct','fmm'])
def test_model_energy_only_keeps_force_hvp_and_every_model_parameter_gradient(backend):
    torch.manual_seed(1729);s=synthetic(16);s.positions[8:,0]+=20
    base=make_model([6,8],2,1,'local');parent={'config':{'channels':2,'p':1,'variant':'local'},'elements':[6,8],'model_state_dict':base.state_dict()}
    model,_=build_warm_model(parent,'energy',1729,[1,6],False,[5,7])
    with torch.no_grad():model.coefficients.fill_(.003)
    if backend=='fmm':model.operators=[FMM(p=1,kernel_power=m,kernel_scale=1.,smooth_mac=True,pair_switch=(5,7),dense_complement_threshold=256,use_lattice_m2l=True,m2l_chunk_size=64,checkpoint_m2l_chunks=True) for m in [1,6]]
    def evaluate(energy_only):
        model.energy_only_execution=energy_only;x=s.positions.clone().requires_grad_(True)
        tree=None if backend=='direct' else build_soft_hierarchy(x,s.atom_to_group,s.group_to_residue,anchors=s.anchors,support_prune=(.005,.025))
        out=model(graph_from_arrays(x,s.atomic_numbers,[6,8]),tree,training=True);e=out['energy'];f=out['forces'];d=torch.sin(torch.arange(x.numel())).reshape_as(x)
        h,=torch.autograd.grad((f*d).sum(),x,retain_graph=True);grads=torch.autograd.grad(e.square().sum()+f.square().mean(),list(model.parameters()),allow_unused=True)
        return [v.detach() if v is not None else None for v in [e,f,h,*grads]]
    for a,b in zip(evaluate(False),evaluate(True)):
        if a is None:assert b is None
        else:torch.testing.assert_close(a,b,atol=2e-9,rtol=2e-9)
