import pytest,torch
from biofmm.data import synthetic
from biofmm.soft_hierarchy import build_soft_hierarchy
from biofmm.fmm import FMM
from biofmm.near_field import prepare_geometry

@pytest.mark.parametrize('power',[1,6])
@pytest.mark.parametrize('strategy',['near_chunked','complement_chunked'])
@pytest.mark.parametrize('columns',[3,13])
def test_factorized_allocation_energy_force_hvp_parameter_gradients(power,strategy,columns):
    torch.set_default_dtype(torch.float64);torch.set_num_threads(1);s=synthetic(24);pos=s.positions.clone();pos[12:,0]+=40
    def evaluate(method):
        x=pos.clone().requires_grad_(True);theta=torch.linspace(.2,.8,9,requires_grad=True)
        q=torch.cat([torch.sin(x/7),torch.cos(x/9),torch.sin(x/11)],1)*theta
        tree=build_soft_hierarchy(x,list(range(24)),list(range(24)),anchors=s.anchors,levels=5,spacing=94.5/31,radius_policy='singleton_exact',support_prune=(.005,.025))
        op=FMM(p=2,kernel_power=power,kernel_scale=1.,smooth_mac=True,pair_switch=(5,7),use_lattice_m2l=True)
        op.near_strategy=method;op.near_pair_columns=columns
        b,stats=op.energy_bilinears(x,q,tree);assert stats['far_blocks']>0
        e=(b*torch.tensor([.2,-.1,.03])).sum();f,=torch.autograd.grad(-e,x,create_graph=True)
        d=torch.cos(torch.arange(x.numel())).reshape_as(x);hv,=torch.autograd.grad((f*d).sum(),x,retain_graph=True)
        g,=torch.autograd.grad(e.square()+f.square().mean(),theta)
        return [v.detach() for v in [e,f,hv,g]]
    for a,b in zip(evaluate('reference'),evaluate(strategy)):torch.testing.assert_close(a,b,atol=2e-9,rtol=2e-9)

def test_complement_partition_for_multigroup_and_immutable_chunk_queries():
    torch.set_default_dtype(torch.float64);s=synthetic(24);x=s.positions.clone().requires_grad_(True);x2=torch.cat([x[:12],x[12:]+torch.tensor([40.,0,0])])
    tree=build_soft_hierarchy(x2,s.atom_to_group,s.group_to_residue,anchors=s.anchors,support_prune=(.005,.025));op=FMM(p=2,smooth_mac=True,pair_switch=(5,7));shared=op.prepare(x2,tree)
    assert len(shared.far)>0
    u,z,_=prepare_geometry(x2,tree,shared.far,shared.near,shared,'near_chunked',768*2**20)
    a,b,_=prepare_geometry(x2,tree,shared.far,shared.near,shared,'complement_chunked',768*2**20)
    mask=~torch.eye(len(x2),dtype=torch.bool);torch.testing.assert_close((u.T@z+a.T@b)[mask],torch.ones(mask.sum()),atol=2e-12,rtol=0)
