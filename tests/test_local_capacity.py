import pytest
import torch
import hashlib,sys
from biofmm.energy_residual import build_warm_model
from biofmm.mace_adapter import graph_from_arrays
from biofmm.data import synthetic
from scripts.train_md22 import make_model


def models(channels=2):
    torch.set_default_dtype(torch.float64);torch.set_num_threads(1);torch.manual_seed(1729)
    base=make_model([6,8],channels,1,'local')
    parent={'config':{'channels':channels,'p':1,'variant':'local'},'elements':[6,8],'model_state_dict':base.state_dict()}
    return base,{a:build_warm_model(parent,a,1729,[1,6],False,[5,7])[0] for a in ['energy','local_quadratic','local_mlp']}


def graph(system,x):return graph_from_arrays(x,system.atomic_numbers,[6,8])


def test_capacity_and_identical_sources():
    base,arms=models(16);n=sum(p.numel() for p in base.parameters())
    assert {k:sum(p.numel() for p in m.parameters())-n for k,m in arms.items()}=={'energy':102,'local_quadratic':102,'local_mlp':301}
    for a,b in zip(arms['energy'].sources,arms['local_quadratic'].sources):
        torch.testing.assert_close(a.to_source.weight,b.to_source.weight,atol=0,rtol=0)


@pytest.mark.parametrize('arm',['local_quadratic','local_mlp'])
def test_local_head_initialization_force_hvp_and_gradients(arm):
    base,arms=models();m=arms[arm];s=synthetic(16)
    x=s.positions.clone().requires_grad_(True)
    ref=base(graph(s,x),training=True,compute_force=True)
    out=m(graph(s,x),training=True)
    torch.testing.assert_close(ref['energy'],out['energy'],atol=1e-12,rtol=1e-12)
    torch.testing.assert_close(ref['forces'],out['forces'],atol=1e-12,rtol=1e-12)
    with torch.no_grad():
        _,_,norm=m.components(graph(s,x));m.scales.copy_(norm.clamp_min(1e-12))
        if arm=='local_quadratic':m.coefficients.fill_(.002)
        else:m.head[-1].weight.fill_(.002)
    x=s.positions.clone().requires_grad_(True);out=m(graph(s,x),training=True)
    direction=torch.cos(torch.arange(x.numel())).reshape_as(x);direction/=direction.norm()
    hvp,=torch.autograd.grad((out['forces']*direction).sum(),x,retain_graph=True)
    grads=torch.autograd.grad(out['forces'].square().mean()+.01*out['energy'].square().sum(),list(m.parameters()),allow_unused=True)
    assert all(torch.isfinite(g).all() for g in grads if g is not None)
    extra=list(m.sources.parameters()) if arm=='local_quadratic' else list(m.head.parameters())
    assert any(float(g.abs().max())>1e-10 for p,g in zip(m.parameters(),grads) if any(p is e for e in extra) and g is not None)
    eps=2e-5;es=[];fs=[]
    for sign in [-1,1]:
        xx=(x.detach()+sign*eps*direction).requires_grad_(True)
        oo=m(graph(s,xx),training=False);es.append(oo['energy'].detach().sum());fs.append(oo['forces'].detach())
    torch.testing.assert_close(-(es[1]-es[0])/(2*eps),(out['forces'].detach()*direction).sum(),atol=2e-6,rtol=2e-6)
    torch.testing.assert_close(hvp,(fs[1]-fs[0])/(2*eps),atol=3e-6,rtol=3e-5)
    rotation=torch.tensor([[0.,1.,0.],[-1.,0.,0.],[0.,0.,1.]])
    xx=(x.detach()@rotation.T).requires_grad_(True);oo=m(graph(s,xx),training=False)
    torch.testing.assert_close(oo['energy'],out['energy'],atol=1e-9,rtol=1e-9)
    torch.testing.assert_close(oo['forces'],out['forces']@rotation.T,atol=1e-8,rtol=1e-8)


@pytest.mark.parametrize('arm',['local_quadratic','local_mlp'])
def test_local_control_checkpoint_resume_matches_continuous(tmp_path,monkeypatch,arm):
    from scripts.train_stage2 import main,ROOT,reconstruct
    torch.set_default_dtype(torch.float64);torch.set_num_threads(1);torch.manual_seed(1729)
    base=make_model([1,6,7,8],2,1,'local');parent=tmp_path/'parent.pt'
    torch.save({'config':{'variant':'local','channels':2,'p':1},'elements':[1,6,7,8],'step':-1,
        'dataset_sha256':hashlib.sha256((ROOT/'artifacts/data/md22_ala3_pilot.npz').read_bytes()).hexdigest(),'model_state_dict':base.state_dict()},parent)
    def train(name,steps,resume=None):
        out=tmp_path/name;argv=['train_stage2.py','--parent',str(parent),'--arm',arm,'--analytic','--powers','1','6',
            '--device','cpu','--channels','2','--p','1','--steps',str(steps),'--freeze','0','--calibration-frames','2',
            '--validation-frames','1','--eval-at','0','2','4','--order','epoch','--output',str(out),'--max-seconds','120']
        if resume:argv+=['--resume',str(resume)]
        monkeypatch.setattr(sys,'argv',argv);main();return next(out.glob('*/last.pt'))
    full=train('full',4);first=train('first',2);resumed=train('resumed',4,first)
    a=torch.load(full,map_location='cpu',weights_only=True);b=torch.load(resumed,map_location='cpu',weights_only=True)
    reconstruct(b)
    assert a['total_updates']==b['total_updates']==4
    for key,v in a['model_state_dict'].items():torch.testing.assert_close(v,b['model_state_dict'][key],atol=1e-12,rtol=1e-12)
    for x,y in zip(a['training_records'],b['training_records']):assert x['loss']==pytest.approx(y['loss'],abs=1e-12)
