import math
from unittest.mock import patch
import pytest,torch
from biofmm.data import synthetic
from biofmm.hierarchy import choose_anchors,body_frame,build_hierarchy
from biofmm.soft_hierarchy import build_soft_hierarchy
from biofmm.fmm import FMM


@pytest.mark.parametrize('power',[1,6])
@pytest.mark.parametrize('chemical',[False,True])
@pytest.mark.parametrize('body',[False,True])
@pytest.mark.parametrize('device',['cpu','cuda'])
def test_exact_leaf_sparse_vs_independent_complement_all_derivatives(power,chemical,body,device):
    if device=='cuda' and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    torch.set_default_dtype(torch.float64);torch.set_num_threads(1);s=synthetic(24)
    pos=s.positions.to(device).clone();pos[8:16,0]+=14;pos[16:,0]+=40
    def evaluate(strategy):
        x=pos.clone().requires_grad_(True);theta=torch.linspace(.2,.8,9,device=device,requires_grad=True)
        q=torch.cat([torch.sin(x/7),torch.cos(x/9),torch.sin(x/11)],1)*theta
        ag,gr=(s.atom_to_group,s.group_to_residue) if chemical else (list(range(24)),list(range(24)))
        tree=build_soft_hierarchy(x,ag,gr,anchors=s.anchors,levels=6,spacing=1.5,
             radius_policy='legacy' if chemical else 'singleton_exact',support_prune=(.01,.04))
        op=FMM(p=3,smooth_mac=True,kernel_power=power,kernel_scale=1.,pair_switch=(5,7),use_lattice_m2l=True,exact_leaf_far=True)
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


def test_fixed_template_contract_and_shared_policy_guard():
    torch.set_default_dtype(torch.float64);s=synthetic(16);x=s.positions.clone().requires_grad_(True)
    tree=build_soft_hierarchy(x,s.atom_to_group,s.group_to_residue,anchors=s.anchors)
    base=FMM(p=1,smooth_mac=True);candidate=FMM(p=1,smooth_mac=True,exact_leaf_far=True)
    with pytest.raises(ValueError,match='different exact-leaf policy'):candidate.energy_bilinears(x,torch.ones((16,9)),tree,base.prepare(x,tree))
    with pytest.raises(ValueError,match='certified soft template'):candidate.prepare(x,build_hierarchy(x,s.atom_to_group,s.group_to_residue,anchors=s.anchors))
    with pytest.raises(ValueError,match='shared geometry'):FMM(exact_leaf_far=True,shared_geometry=False)


@pytest.mark.parametrize('compact',[False,True])
def test_exact_leaf_support_birth_HVP_force_difference(compact):
    torch.set_default_dtype(torch.float64);torch.set_num_threads(1);s=synthetic(16)
    anchors=choose_anchors(s.positions[:8]);pos=s.positions.clone();pos[8:,0]+=14
    origin,frame=body_frame(pos,anchors);moving=15;body=(pos[moving]-origin)@frame
    grid=(body+32)/1.5;cell=torch.floor(grid)
    frac=0.
    if compact:
        lo,hi=0.,1.
        for _ in range(60):
            mid=(lo+hi)/2;smooth=mid**3*(10+mid*(-15+6*mid))
            if smooth<.04:lo=mid
            else:hi=mid
        frac=(lo+hi)/2
    target=(cell+torch.tensor([frac,.5,.5]))*1.5-32
    pos[moving]=origin+target@frame.T;direction=torch.zeros_like(pos);direction[moving]=frame[:,0]
    signatures=[]
    def evaluate(delta,second=False):
        x=(pos+delta*direction).clone().requires_grad_(True);theta=torch.linspace(.2,.8,9,requires_grad=True)
        q=torch.cat([torch.sin(x/7),torch.cos(x/9),torch.sin(x/11)],1)*theta
        tree=build_soft_hierarchy(x,list(range(16)),list(range(16)),anchors=anchors,radius_policy='singleton_exact',support_prune=(.01,.04) if compact else None)
        op=FMM(p=3,smooth_mac=True,kernel_scale=1.,pair_switch=(5,7),use_lattice_m2l=True,exact_leaf_far=True);op.near_strategy='sparse_leaf';op.body_frame_energy=True;op.far_energy_recompute=True
        b,_=op.energy_bilinears(x,q,tree);e=(b*x.new_tensor([.2,-.1,.03])).sum();f,=torch.autograd.grad(-e,x,create_graph=True)
        h,=torch.autograd.grad((f*direction).sum(),x,retain_graph=True)
        g,=torch.autograd.grad(e.square()+f.square().mean(),theta)
        assert torch.isfinite(g).all()
        return e.detach(),f.detach(),h.detach(),tree.signature
    center=evaluate(0);errors=[];jumps=[]
    for eps in (1e-3,3e-4,1e-4):
        minus=evaluate(-eps);plus=evaluate(eps);signatures.append((minus[3],plus[3]))
        fd=(plus[1]-minus[1])/(2*eps);errors.append(float((fd-center[2]).norm()))
        jumps.append(float((plus[2]-minus[2]).norm()))
    assert all(a!=b for a,b in signatures),'Probe must cross an actual support membership boundary'
    assert errors[-1]<=.5*errors[0]+1e-8
    assert jumps[-1]<=.5*jumps[0]+1e-8
    assert errors[-1]/max(float(center[2].norm()),1e-14)<1e-3
