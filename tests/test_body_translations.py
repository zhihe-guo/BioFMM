import numpy as np
import pytest,torch
from biofmm.data import synthetic
from biofmm.fmm import FMM
from biofmm.soft_hierarchy import build_soft_hierarchy
from biofmm.body_translations import ConstantTranslations
from biofmm.taylor import Taylor


@pytest.mark.parametrize('power',[1,6])
@pytest.mark.parametrize('policy',['singleton_exact','legacy'])
def test_body_energy_full_chart_chain_and_cross_frame_reuse(power,policy):
    torch.set_default_dtype(torch.float64);torch.set_num_threads(1);s=synthetic(24);base=s.positions.clone();base[12:,0]+=40
    groups=list(range(24)) if policy=='singleton_exact' else s.atom_to_group;residues=list(range(24)) if policy=='singleton_exact' else s.group_to_residue
    def operator(body):
        op=FMM(p=3,kernel_power=power,kernel_scale=1.,smooth_mac=True,pair_switch=(5,7),use_lattice_m2l=True);op.near_strategy='complement_chunked';op.near_pair_columns=7;op.far_energy_recompute=True;op.m2l_chunk_size=257;op.body_frame_energy=body;op.fast_grouping=body;return op
    world,body=operator(False),operator(True)
    def evaluate(pos,op):
        x=pos.clone().requires_grad_(True);theta=torch.linspace(.2,.8,9,requires_grad=True)
        tree=build_soft_hierarchy(x,groups,residues,anchors=s.anchors,levels=5,spacing=94.5/31,radius_policy=policy,support_prune=(.005,.025))
        rad=((x-x.mean(0)).square().sum(-1)+.1).sqrt();q=torch.stack([torch.sin(rad/k) for k in range(1,10)],-1)*theta
        val,stats=op.energy_bilinears(x,q,tree);assert stats['far_blocks']>0;e=(val*torch.tensor([.2,-.1,.03])).sum();f,=torch.autograd.grad(-e,x,create_graph=True)
        d=torch.cos(torch.arange(x.numel())).reshape_as(x);d=d/d.norm();hv,=torch.autograd.grad((f*d).sum(),x,create_graph=True,retain_graph=True);third,=torch.autograd.grad((hv*d).sum(),x,retain_graph=True)
        g,=torch.autograd.grad(e.square()+f.square().mean(),theta)
        return [v.detach() for v in [e,f,hv,third,g]]
    rotation,_=torch.linalg.qr(torch.tensor([[.3,.8,.2],[.6,-.3,.1],[.1,.2,.7]]));deform=base+.003*torch.sin(torch.arange(base.numel())).reshape_as(base)
    for pos in [base,base@rotation.T+3,deform,base*torch.tensor([-1.,1.,1.])]:
        for a,b in zip(evaluate(pos,world),evaluate(pos,body)):torch.testing.assert_close(a,b,atol=2e-9,rtol=2e-9)
    assert body.body_translation_cache.hits>0


def test_constant_cache_identity_budget_and_graph_lifetime():
    torch.set_default_dtype(torch.float64);cache=ConstantTranslations(max_bytes=1024*1024);like=torch.zeros(1);t=Taylor(2,1)
    a=np.array([[3,2,1],[2,3,1]]);b=np.array([[8,2,1],[2,8,1]])
    first=cache.get(t,'m2l',a,1.5,like);theta=torch.ones_like(first,requires_grad=True);loss=(first*theta).sum()
    for offsets in [a,b,a]:torch.testing.assert_close(cache.get(t,'m2l',offsets,1.5,like),t.m2l_matrix(torch.tensor(offsets)*.75),atol=1e-13,rtol=1e-13)
    torch.testing.assert_close(cache.get(t,'m2l',a,2.,like),t.m2l_matrix(torch.tensor(a)*1.),atol=1e-13,rtol=1e-13)
    loss.backward();torch.testing.assert_close(theta.grad,first);assert cache.hits>0
    assert all(not table.requires_grad and table.grad_fn is None for table,mapping in cache.tables.values())
    limited=ConstantTranslations(max_bytes=8)
    with pytest.raises(RuntimeError,match='budget'):limited.get(t,'m2l',a,1.5,like)
    assert cache.get(t,'m2l',np.empty((0,3),dtype=int),1.5,like).shape==(0,10,10)
