import math
from unittest.mock import patch
import pytest
import torch
from biofmm.complexity import residual_near_reach
from biofmm.data import synthetic
from biofmm.fmm import FMM
from biofmm.soft_hierarchy import build_soft_hierarchy


@pytest.mark.parametrize('power',[1,6])
@pytest.mark.parametrize('chemical',[False,True])
@pytest.mark.parametrize('body',[False,True])
@pytest.mark.parametrize('device',['cpu','cuda'])
def test_sparse_matches_reference_and_dense_complete_derivatives(power,chemical,body,device):
    if device=='cuda' and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    torch.set_default_dtype(torch.float64);torch.set_num_threads(1)
    s=synthetic(24);pos=s.positions.clone().to(device);pos[12:,0]+=40
    def evaluate(strategy):
        x=pos.clone().requires_grad_(True);theta=torch.linspace(.2,.8,9,device=device,requires_grad=True)
        q=torch.cat([torch.sin(x/7),torch.cos(x/9),torch.sin(x/11)],1)*theta
        ag,gr=(s.atom_to_group,s.group_to_residue) if chemical else (list(range(24)),list(range(24)))
        tree=build_soft_hierarchy(x,ag,gr,anchors=s.anchors,levels=5,spacing=94.5/31,
              radius_policy='legacy' if chemical else 'singleton_exact',support_prune=(.005,.025))
        op=FMM(p=2,kernel_power=power,kernel_scale=1.,smooth_mac=True,pair_switch=(5,7),use_lattice_m2l=True)
        op.near_strategy=strategy;op.body_frame_energy=body;op.far_energy_recompute=True;op.m2l_chunk_size=64
        # The sparse branch must not silently use either quadratic construction.
        if strategy=='sparse_leaf':
            with patch('biofmm.near_field.prepare_geometry',side_effect=AssertionError('dense geometry called')),patch('torch.triu_indices',side_effect=AssertionError('global pairs called')):
                bilinear,stats=op.energy_bilinears(x,q,tree)
            assert stats['allocation_matrix_bytes']==stats['support_matrix_bytes']==0
            assert stats['near_weight_construction']=='sparse_leaf'
        else:bilinear,stats=op.energy_bilinears(x,q,tree)
        assert stats['far_blocks']>0
        e=(bilinear*x.new_tensor([.2,-.1,.03])).sum()
        f,=torch.autograd.grad(-e,x,create_graph=True)
        v=torch.cos(torch.arange(x.numel(),device=device)).reshape_as(x)
        hv,=torch.autograd.grad((f*v).sum(),x,retain_graph=True)
        grad,=torch.autograd.grad(e.square()+f.square().mean(),theta)
        return [value.detach() for value in (e,f,hv,grad)]
    reference=evaluate('reference')
    for strategy in ('sparse_leaf','complement_chunked'):
        for actual,expected in zip(evaluate(strategy),reference):torch.testing.assert_close(actual,expected,atol=2e-9,rtol=2e-9)


def test_sparse_all_near_and_empty_near():
    torch.set_default_dtype(torch.float64);s=synthetic(16)
    def evaluate(strategy):
        x=s.positions.clone().requires_grad_(True)
        tree=build_soft_hierarchy(x,s.atom_to_group,s.group_to_residue,anchors=s.anchors)
        q=torch.cat([torch.sin(x),torch.cos(x),torch.sin(x/2)],1)
        op=FMM(p=1,smooth_mac=True,band=(.0001,.0002),kernel_scale=1.,pair_switch=(5.,7.));op.near_strategy=strategy
        if strategy=='sparse_leaf':
            with patch('torch.triu_indices',side_effect=AssertionError('global pairs called')):b,st=op.energy_bilinears(x,q,tree)
            assert st['far_blocks']==0 and st['direct_pairs']==120
            from biofmm.fmm import WeightedBlocks
            from biofmm.near_field import sparse_leaf_energy
            empty,_=sparse_leaf_energy(op,x,q,tree,WeightedBlocks([],x.new_empty(0)))
            gx,=torch.autograd.grad(empty.sum(),x,retain_graph=True)
            torch.testing.assert_close(gx,torch.zeros_like(x))
        else:b,st=op.energy_bilinears(x,q,tree)
        f,=torch.autograd.grad(-b.sum(),x,create_graph=True)
        return b.detach(),f.detach()
    for a,b in zip(evaluate('sparse_leaf'),evaluate('reference')):torch.testing.assert_close(a,b,atol=2e-9,rtol=2e-9)


def test_certificate_is_sufficient_and_not_assumed_15_angstrom():
    r=math.sqrt(3)*1.5
    cert=residual_near_reach(r)
    assert cert['sufficient_zero_near_atom_distance']==pytest.approx(20.04230220186844)
    assert residual_near_reach(7.39762100364172)['sufficient_zero_near_atom_distance']>57
    for r in (.1,1.,5.,10.):
        c=residual_near_reach(r);d=c['full_acceptance_leaf_center_distance']
        assert 2*r/d<=.35+1e-15 and d-2*r>=7.5-1e-14
    with pytest.raises(ValueError):residual_near_reach(-1.)
