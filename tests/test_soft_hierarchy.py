import torch
from biofmm.data import synthetic
from biofmm.hierarchy import choose_anchors,body_frame
from biofmm.soft_hierarchy import build_soft_hierarchy
from biofmm.fmm import FMM
from biofmm.reference import coulomb_energy_forces,value_force,directional_fd
from biofmm.model import BioFMMEnergy

torch.set_default_dtype(torch.float64);torch.set_num_threads(1)

def make(s,x):
    return build_soft_hierarchy(x,s.atom_to_group,s.group_to_residue,anchors=s.anchors,spacing=1.5)

def test_weighted_p2p_exactly_recovers_reference_and_excludes_self():
    s=synthetic(16);fmm=FMM(p=1,theta=0)
    fn=lambda x:fmm.evaluate(x,s.charges,make(s,x))
    e,f=value_force(fn,s.positions)
    er,fr=coulomb_energy_forces(s.positions,s.charges)
    torch.testing.assert_close(e,er,atol=2e-10,rtol=2e-10)
    torch.testing.assert_close(f,fr,atol=2e-9,rtol=2e-9)

def test_sparse_birth_boundary_force_and_second_backward():
    s=synthetic(16);s.anchors=choose_anchors(s.positions[:8])
    x=s.positions.clone();x[8:,1]+=20
    o,frame=body_frame(x,s.anchors);ids=torch.arange(12,16)
    coord=float(((x[ids].mean(0)-o)@frame)[0])
    target=(int((coord+32)//1.5)+1)*1.5-32
    x[ids]+= (target-coord)*frame[:,0]
    model=BioFMMEnergy(p=1,smooth_mac=True)
    fn=lambda xx:model(xx,s.atomic_numbers,s.charges,make(s,xx))
    d=torch.zeros_like(x);d[ids]=frame[:,0];d=d/d.norm()
    for eps in [-1e-7,0,1e-7]:
        xx=(x+eps*d).requires_grad_(True)
        e,f=value_force(fn,xx,True)
        fd=directional_fd(fn,xx.detach(),d,1e-5)
        assert abs(float((f*d).sum()-fd))<2e-6
        (e.square()+f.square().mean()).backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        model.zero_grad(set_to_none=True)

def test_soft_full_model_rebuilt_covariance():
    s=synthetic(16);model=BioFMMEnergy(p=1,smooth_mac=True)
    fn=lambda x:model(x,s.atomic_numbers,s.charges,make(s,x))
    e,f=value_force(fn,s.positions)
    q,_=torch.linalg.qr(torch.tensor([[.3,.8,.1],[.6,-.3,.2],[.1,.2,.7]]))
    er,fr=value_force(fn,s.positions@q.T+3)
    torch.testing.assert_close(e,er,atol=2e-8,rtol=2e-8)
    torch.testing.assert_close(fr,f@q.T,atol=2e-7,rtol=2e-7)
