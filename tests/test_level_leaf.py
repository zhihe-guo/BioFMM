import math
from unittest.mock import patch
import pytest,torch
from biofmm.data import synthetic
from biofmm.hierarchy import choose_anchors,body_frame,build_hierarchy
from biofmm.soft_hierarchy import build_soft_hierarchy
from biofmm.fmm import FMM


@pytest.mark.parametrize('level',[1,2])
@pytest.mark.parametrize('power',[1,6])
@pytest.mark.parametrize('chemical',[False,True])
@pytest.mark.parametrize('body',[False,True])
@pytest.mark.parametrize('device',['cpu','cuda'])
def test_levels_sparse_vs_independent_complement_all_derivatives(power,chemical,body,device,level):
    if device=='cuda' and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    torch.set_default_dtype(torch.float64);torch.set_num_threads(1);s=synthetic(24)
    pos=s.positions.to(device).clone();pos[8:16,0]+=14;pos[16:,0]+=40
    def evaluate(strategy):
        x=pos.clone().requires_grad_(True);theta=torch.linspace(.2,.8,9,device=device,requires_grad=True)
        q=torch.cat([torch.sin(x/7),torch.cos(x/9),torch.sin(x/11)],1)*theta
        ag,gr=(s.atom_to_group,s.group_to_residue) if chemical else (list(range(24)),list(range(24)))
        tree=build_soft_hierarchy(x,ag,gr,anchors=s.anchors,levels=6,spacing=1.5,
             radius_policy='legacy' if chemical else 'singleton_exact',support_prune=(.01,.04))
        op=FMM(p=3,smooth_mac=True,kernel_power=power,kernel_scale=1.,pair_switch=(5,7),use_lattice_m2l=True,exact_max_level=level)
        op.near_strategy=strategy;op.body_frame_energy=body;op.far_energy_recompute=True;op.m2l_chunk_size=64
        prepared=op.prepare(x,tree)
        assert prepared.exact_leaf_far_blocks>0
        assert prepared.original_far_blocks==len(prepared.far)+prepared.exact_leaf_far_blocks
        assert all(tree.nodes[a].kind!='soft_leaf' or tree.nodes[b].kind!='soft_leaf' for a,b in prepared.far.pairs)
        if strategy=='sparse_leaf':
            with patch('biofmm.near_field.prepare_geometry',side_effect=AssertionError('dense call')),patch('torch.triu_indices',side_effect=AssertionError('global triangle')):
                b,stats=op.energy_bilinears(x,q,tree,prepared)
        else:
            # complement_chunked ignores explicit near blocks, using only the
            # remaining far support adjacency in 1-U^T F_remaining U.
            b,stats=op.energy_bilinears(x,q,tree,prepared)
        e=(b*x.new_tensor([.2,-.1,.03])).sum();f,=torch.autograd.grad(-e,x,create_graph=True)
        hv=[]
        for d in (torch.sin(torch.arange(x.numel(),device=device)).reshape_as(x),torch.cos(torch.arange(x.numel(),device=device)).reshape_as(x)):
            h,=torch.autograd.grad((f*d).sum(),x,retain_graph=True);hv.append(h)
        g,=torch.autograd.grad(.001*(e/len(x)).square()+.1*f.square().mean(),theta)
        return [v.detach() for v in (e,f,*hv,g)]
    for a,b in zip(evaluate('sparse_leaf'),evaluate('complement_chunked')):torch.testing.assert_close(a,b,atol=2e-9,rtol=2e-9)


@pytest.mark.parametrize('level',[1,2])
@pytest.mark.parametrize('method',['evaluate','_evaluate_general'])
def test_internal_level_field_api_rejected(level,method):
    op=FMM(p=1,exact_max_level=level)
    with pytest.raises(NotImplementedError,match='energy_bilinears'):
        getattr(op,method)(None,None,None)


@pytest.mark.parametrize('level',[1,2])
def test_internal_level_requires_supported_near_execution(level):
    op=FMM(p=1,exact_max_level=level)
    with pytest.raises(NotImplementedError,match='sparse_leaf'):
        op.energy_bilinears(None,None,None)


@pytest.mark.parametrize('method',['evaluate','_evaluate_general'])
def test_internal_level_prepared_field_api_rejected(method):
    from types import SimpleNamespace
    op=FMM(p=1);key='prepared' if method=='evaluate' else 'interaction_data'
    with pytest.raises(NotImplementedError,match='energy_bilinears'):
        getattr(op,method)(None,None,None,**{key:SimpleNamespace(exact_max_level=2)})



