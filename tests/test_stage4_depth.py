import math
import numpy as np
import pytest,torch
from biofmm.data import synthetic
from biofmm.hierarchy import choose_anchors
from biofmm.soft_hierarchy import build_soft_hierarchy
from biofmm.fmm import FMM
from biofmm.taylor import Taylor,monomials
from biofmm.error_bounds import kernel_partial_bounds,symmetric_kernel_bound
from scripts.stage4_depth_counter import CountBudget,count_tree

torch.set_default_dtype(torch.float64);torch.set_num_threads(1)

def fixture_tree(policy='legacy',L=6):
    s=synthetic(24);x=s.positions.clone();x[12:,0]+=18
    tree=build_soft_hierarchy(x,np.arange(len(x)),np.arange(len(x)),anchors=s.anchors,radius_policy=policy,levels=L,spacing=94.5/(2**L-1))
    return x,tree

def test_singleton_radius_removes_only_certified_constant_and_default_is_unchanged():
    x,a=fixture_tree();_,b=fixture_tree('singleton_exact')
    torch.testing.assert_close(a.radii-b.radii,torch.full_like(a.radii,1e-9+math.log(len(x))/8),rtol=2e-14,atol=2e-14)
    assert a.signature==b.signature
    torch.testing.assert_close(a.centers,b.centers,atol=0,rtol=0)
    for k,node in enumerate(b.nodes):assert torch.linalg.vector_norm(x[list(node.atoms)]-b.centers[k],dim=-1).max()<=b.radii[k]+1e-12
    s=synthetic(16)
    with pytest.raises(ValueError,match='one atom'):build_soft_hierarchy(s.positions,s.atom_to_group,s.group_to_residue,anchors=s.anchors,radius_policy='singleton_exact')

@pytest.mark.parametrize('policy',['legacy','singleton_exact'])
def test_depth_two_is_exact_near_and_stream_counter_preserves_each_pair(policy):
    x,tree=fixture_tree(policy,2);op=FMM(p=1,smooth_mac=True,pair_switch=(5,7),kernel_scale=1.)
    prep=op.prepare(x,tree);stats=count_tree(x,tree,collect_pair_weights=True)
    assert len(prep.far)==stats['far_blocks']==0
    assert stats['per_pair_coverage_missing']==0 and stats['per_pair_coverage_max_error']<3e-13
    q=torch.sin(x);e=op.evaluate(x,q,tree)
    ii,jj=torch.triu_indices(len(x),len(x),1);r=(x[ii]-x[jj]).norm(dim=-1);ref=(op.pair_kernel(r)*(q[ii]*q[jj]).sum(-1)).sum()
    torch.testing.assert_close(e,ref,atol=2e-12,rtol=2e-12)

@pytest.mark.parametrize('policy',['legacy','singleton_exact'])
def test_stream_counter_matches_production_lists_near_pairs_and_pair_unity(policy):
    x,tree=fixture_tree(policy);op=FMM(p=1,smooth_mac=True,pair_switch=(5,7),kernel_scale=1.)
    prep=op.prepare(x,tree);ii,jj,ww,expanded=op._near_pairs(x,tree,prep.near);s=count_tree(x,tree,collect_pair_weights=True)
    assert s['far_blocks']==len(prep.far)>0 and s['near_blocks']==len(prep.near)
    assert s['unique_near_physical_pairs']==len(ii) and s['expanded_near_valid_pairs']==expanded
    assert abs(s['near_pair_weight_sum']-float(ww.sum()))<2e-11
    assert s['per_pair_coverage_max_error']<5e-13 and s['total_coverage_mass_error']<5e-14
    aa=[a for a,b in prep.far.pairs]+[b for a,b in prep.far.pairs];bb=[b for a,b in prep.far.pairs]+[a for a,b in prep.far.pairs]
    _,unique=op._translation_matrix(tree,tree.centers,aa,bb,prep)
    assert s['unique_M2L_displacements']==unique

@pytest.mark.parametrize('power',[1,6])
@pytest.mark.parametrize('p',[0,1,2,3])
def test_rectangular_value_and_independent_coordinate_derivative_bounds(power,p):
    torch.manual_seed(912+p);s=(torch.randn(3)*.08).requires_grad_(True);t=(torch.randn(3)*.09).requires_grad_(True);R=torch.tensor([3.2,.5,-.3],requires_grad=True)
    polynomial=(monomials(s,p,True)@Taylor(p,power).m2l_matrix(R)@monomials(t,p)).sum()
    error=(R+t-s).norm().pow(-power)-polynomial
    bounds=kernel_partial_bounds(power,p,.4,.4,float(R.detach().norm()))
    assert abs(float(error.detach()))<=bounds['value']
    grads=torch.autograd.grad(error,[s,t,R],create_graph=True,allow_unused=True)
    for grad,key in zip(grads,['source_offset_gradient','target_offset_gradient','center_displacement_gradient']):assert float(grad.detach().norm())<=bounds[key]
    matrix=torch.stack([torch.autograd.grad(grads[0][k],t,retain_graph=True)[0] for k in range(3)])
    assert float(torch.linalg.matrix_norm(matrix).detach())<=bounds['source_target_mixed_hessian']
    with pytest.raises(ValueError):symmetric_kernel_bound(power,p,1,1,1.5)


def test_integer_displacement_reuse_keeps_force_hvp_and_source_gradient_on_fractional_grid():
    s=synthetic(24);positions=s.positions.clone();positions[12:,0]+=40
    def evaluate(lattice):
        x=positions.clone().requires_grad_(True);theta=torch.tensor(.7,requires_grad=True);q=theta*torch.sin(x/7)
        tree=build_soft_hierarchy(x,np.arange(24),np.arange(24),anchors=s.anchors,spacing=94.5/31,levels=5,radius_policy='singleton_exact')
        op=FMM(p=2,kernel_scale=1.,smooth_mac=True,pair_switch=(5,7),use_lattice_m2l=lattice)
        e,stats=op.evaluate(x,q,tree,return_stats=True);f,=torch.autograd.grad(-e,x,create_graph=True)
        d=torch.cos(torch.arange(x.numel())).reshape_as(x);h,=torch.autograd.grad((f*d).sum(),x,retain_graph=True)
        g,=torch.autograd.grad(e.square()+f.square().mean(),theta)
        return [v.detach() for v in [e,f,h,g]],stats
    old,so=evaluate(False);new,sn=evaluate(True)
    assert sn['far_blocks']>0 and sn['unique_m2l_displacements']<so['unique_m2l_displacements']
    for a,b in zip(old,new):torch.testing.assert_close(a,b,atol=2e-9,rtol=2e-9)


@pytest.mark.parametrize('power',[1,6])
def test_compact_support_keeps_exact_pair_energy_force_hvp_and_parameter_gradient(power):
    s=synthetic(24);positions=s.positions.clone();positions[12:,0]+=18
    def evaluate(compact):
        x=positions.clone().requires_grad_(True);theta=torch.tensor(.7,requires_grad=True);q=theta*torch.sin(x/7)
        op=FMM(p=1,kernel_power=power,kernel_scale=1.,theta=0,smooth_mac=False,pair_switch=(5,7),all_near_fastpath=False)
        if compact:
            tree=build_soft_hierarchy(x,np.arange(24),np.arange(24),anchors=s.anchors,support_prune=(.005,.025))
            e=op.evaluate(x,q,tree)
        else:
            i,j=torch.triu_indices(24,24,1);e=(op.pair_kernel((x[i]-x[j]).norm(dim=-1))*(q[i]*q[j]).sum(-1)).sum()
        f,=torch.autograd.grad(-e,x,create_graph=True);d=torch.cos(torch.arange(x.numel())).reshape_as(x)
        h,=torch.autograd.grad((f*d).sum(),x,retain_graph=True);g,=torch.autograd.grad(e.square()+f.square().mean(),theta)
        return [v.detach() for v in [e,f,h,g]]
    for a,b in zip(evaluate(False),evaluate(True)):torch.testing.assert_close(a,b,atol=2e-9,rtol=2e-9)


def test_compact_support_counter_still_covers_every_pair_and_reduces_memberships():
    s=synthetic(24);x=s.positions.clone();x[12:,0]+=18
    base=build_soft_hierarchy(x,np.arange(24),np.arange(24),anchors=s.anchors)
    tree=build_soft_hierarchy(x,np.arange(24),np.arange(24),anchors=s.anchors,support_prune=(.01,.04))
    assert sum(len(n.atoms) for n in tree.nodes if not n.children)<sum(len(n.atoms) for n in base.nodes if not n.children)
    count=count_tree(x,tree,collect_pair_weights=True);op=FMM(p=1,smooth_mac=True,pair_switch=(5,7),kernel_scale=1.);prep=op.prepare(x,tree)
    assert count['far_blocks']==len(prep.far) and count['near_blocks']==len(prep.near)
    assert count['per_pair_coverage_max_error']<5e-13
    with pytest.raises(ValueError,match='1/8'):build_soft_hierarchy(x,np.arange(24),np.arange(24),anchors=s.anchors,support_prune=(.1,.2))
