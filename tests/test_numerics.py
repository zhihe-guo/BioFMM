import math
import numpy as np
import pytest
import torch
from biofmm.reference import coulomb_energy_forces,value_force,directional_fd,smoothstep5,blend_energy,cutoff_c2
from biofmm.taylor import Taylor,indices
from biofmm.data import synthetic,deform
from biofmm.hierarchy import build_hierarchy,body_frame
from biofmm.fmm import FMM
from biofmm.model import BioFMMEnergy,stf_basis

torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)

def tree_for(s,x=None,**kw):
    return build_hierarchy(s.positions if x is None else x,s.atom_to_group,
                           s.group_to_residue,anchors=s.anchors,**kw)

def rotation():
    q,_=torch.linalg.qr(torch.tensor([[.3,.7,-.2],[.8,-.2,.5],[.1,.6,.9]]))
    return q

def test_reference_force_and_symmetries():
    s=synthetic(16)
    x=s.positions.clone().requires_grad_(True)
    e,f=coulomb_energy_forces(x,s.charges)
    fad,=torch.autograd.grad(-e,x)
    torch.testing.assert_close(f,fad,atol=1e-12,rtol=1e-12)
    torch.testing.assert_close(f.sum(0),torch.zeros(3),atol=1e-12,rtol=0)
    rr=rotation()
    er,fr=coulomb_energy_forces(x@rr.T+2,s.charges)
    torch.testing.assert_close(e,er,atol=1e-12,rtol=1e-12)
    torch.testing.assert_close(fr,f@rr.T,atol=1e-12,rtol=1e-12)

def test_derivative_conventions():
    t=Taylor(3)
    assert len(indices(3))==20
    d=torch.tensor([2.,3.,4.],requires_grad=True)
    val=1/torch.linalg.norm(d)
    grad,=torch.autograd.grad(val,d,create_graph=True)
    dd=t.derivative_values(d)
    for i in range(3):
        a=[0,0,0];a[i]=1
        torch.testing.assert_close(dd[t.dlookup[tuple(a)]],grad[i])
    hess=torch.stack([torch.autograd.grad(grad[i],d,retain_graph=True)[0] for i in range(3)])
    for i in range(3):
        for j in range(3):
            a=[0,0,0];a[i]+=1;a[j]+=1
            torch.testing.assert_close(dd[t.dlookup[tuple(a)]],hess[i,j])

def test_m2m_matches_direct_moments():
    s=synthetic(16);t=Taylor(3)
    c1=s.positions[:8].mean(0);c2=s.positions[8:].mean(0);p=s.positions.mean(0)
    q=s.charges[:,None]
    m=t.m2m(t.p2m(s.positions[:8],q[:8],c1),c1-p)
    m=m+t.m2m(t.p2m(s.positions[8:],q[8:],c2),c2-p)
    torch.testing.assert_close(m,t.p2m(s.positions,q,p),atol=1e-11,rtol=1e-11)

def test_l2l_preserves_polynomial():
    gen=torch.Generator().manual_seed(7);t=Taylor(3)
    local=torch.randn(20,2,generator=gen)
    center=torch.tensor([.5,-.2,.1]);child=torch.tensor([-.3,.2,.7])
    x=torch.randn(5,3,generator=gen)
    ll=t.l2l(local,child-center)
    torch.testing.assert_close(t.l2p(ll,x,child),t.l2p(local,x,center))

def test_two_cluster_expansion_converges_and_reciprocal():
    gen=torch.Generator().manual_seed(10)
    xa=.2*torch.randn(7,3,generator=gen);xb=.2*torch.randn(9,3,generator=gen)+torch.tensor([8.,1.,2.])
    qa=torch.randn(7,1,generator=gen);qb=torch.randn(9,1,generator=gen)
    ca=xa.mean(0);cb=xb.mean(0)
    direct=((qa@qb.T)/torch.cdist(xa,xb)).sum()
    errors=[]
    for p in [0,2,4]:
        t=Taylor(p);ma=t.p2m(xa,qa,ca);mb=t.p2m(xb,qb,cb)
        ea=(t.l2p(t.m2l(ma,cb-ca),xb,cb)*qb).sum()
        eb=(t.l2p(t.m2l(mb,ca-cb),xa,ca)*qa).sum()
        torch.testing.assert_close(ea,eb,atol=1e-12,rtol=1e-12)
        errors.append(float(abs(ea-direct)))
    assert errors[-1]<errors[0]*1e-3

def test_hierarchy_coverage_and_hard_limit():
    s=synthetic(32);tree=tree_for(s)
    fmm=FMM(2,theta=.4)
    c,r=fmm.geometry(s.positions,tree)
    far,near=fmm.interactions(tree,c,r)
    counts=tree.pair_coverage(far+near)
    assert np.all(counts[np.triu_indices(32,1)]==1)
    exact=FMM(1,theta=0).evaluate(s.positions,s.charges,tree)
    ref,_=coulomb_energy_forces(s.positions,s.charges)
    torch.testing.assert_close(exact,ref,atol=1e-11,rtol=1e-11)

def test_multipole_force_fd_and_rotation():
    s=synthetic(16);tree=tree_for(s,leaf_size=1)
    fmm=FMM(3,theta=.7)
    fn=lambda x:fmm.evaluate(x,s.charges,tree)
    x=s.positions.clone().requires_grad_(True)
    e,f=value_force(fn,x)
    u=torch.randn_like(x);u=u/u.norm()
    err=abs((f*u).sum()-directional_fd(fn,x.detach(),u,1e-5))
    assert err<1e-7
    rr=rotation();er,fr=value_force(fn,x.detach()@rr.T+2)
    torch.testing.assert_close(e,er,atol=1e-10,rtol=1e-10)
    torch.testing.assert_close(fr,f@rr.T,atol=1e-9,rtol=1e-9)

def test_smooth_mac_pair_weight_sum_and_grad():
    s=synthetic(16);tree=tree_for(s,leaf_size=1);fmm=FMM(1,smooth_mac=True)
    x=s.positions.clone().requires_grad_(True)
    c,r=fmm.geometry(x,tree);far,near=fmm.interactions(tree,c,r)
    coverage=torch.zeros(16,16)
    for a,b,w in far+near:
        aa,bb=tree.nodes[a].atoms,tree.nodes[b].atoms
        pairs=[(i,j) for i in aa for j in bb if i<j] if a==b else [(min(i,j),max(i,j)) for i in aa for j in bb]
        for i,j in pairs:coverage[i,j]+=w.detach()
    torch.testing.assert_close(coverage[torch.triu_indices(16,16,1).unbind()],torch.ones(120))
    e,f=value_force(lambda xx:fmm.evaluate(xx,s.charges,tree),x,True)
    (f.square().mean()+e.square()).backward()
    assert torch.isfinite(x.grad).all()

def test_blend_full_force_and_c2_endpoints():
    for val in [-.1,0.,.4,1.,1.1]:
        x=torch.tensor(val,requires_grad=True)
        ea=x*x+1;eb=2*x*x+3*x+2
        en=blend_energy(ea,eb,x)
        force,=torch.autograd.grad(-en,x,create_graph=True)
        s=smoothstep5(x);ds,=torch.autograd.grad(s,x,create_graph=True)
        explicit=(1-s)*(-2*x)+s*(-4*x-3)-(eb-ea)*ds
        torch.testing.assert_close(force,explicit)
        if val in [0.,1.]:
            d2,=torch.autograd.grad(ds,x)
            assert abs(float(ds))<1e-12 and abs(float(d2))<1e-12

def test_local_cutoff_two_derivatives_vanish():
    r=torch.tensor(5.,requires_grad=True)
    v=cutoff_c2(r);d,=torch.autograd.grad(v,r,create_graph=True)
    dd,=torch.autograd.grad(d,r)
    assert max(abs(float(v)),abs(float(d)),abs(float(dd)))<1e-12

def test_stf_and_learnable_model_second_backward():
    b=stf_basis()
    torch.testing.assert_close(torch.einsum('aij,bij->ab',b,b),torch.eye(5))
    s=synthetic(16);tree=tree_for(s,leaf_size=1)
    torch.manual_seed(12);model=BioFMMEnergy(p=1)
    x=s.positions.clone().requires_grad_(True)
    fn=lambda xx:model(xx,s.atomic_numbers,s.charges,tree)
    e,f=value_force(fn,x,True)
    ref,rf=coulomb_energy_forces(x,s.charges)
    loss=(e-ref).square()+.1*(f-rf).square().mean()
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    rr=rotation();er,fr=value_force(fn,x.detach()@rr.T)
    torch.testing.assert_close(e,er,rtol=1e-9,atol=1e-9)
    torch.testing.assert_close(fr,f.detach()@rr.T,rtol=1e-8,atol=1e-8)

def test_frame_covariance_and_rebuilt_topology():
    s=synthetic(32);rr=rotation()
    o,f=body_frame(s.positions,s.anchors)
    oo,ff=body_frame(s.positions@rr.T+3,s.anchors)
    torch.testing.assert_close(ff,rr@f)
    assert tree_for(s).signature==tree_for(s,s.positions@rr.T+3).signature
