import pytest,torch
from biofmm.bivariate_far import rectangular_radial
from biofmm.taylor import Taylor,monomials
from biofmm.data import synthetic
from biofmm.soft_hierarchy import build_soft_hierarchy
from biofmm.fmm import FMM


@pytest.mark.parametrize('p',range(6))
@pytest.mark.parametrize('power',[1,6])
@pytest.mark.parametrize('device',['cpu','cuda'])
def test_bivariate_same_polynomial_complete_derivatives(p,power,device):
    if device=='cuda' and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    torch.set_default_dtype(torch.float64);torch.set_num_threads(1)
    pos=torch.tensor([[.3,-.2,.1],[-.1,.4,.2],[12.,3.,-2.]],device=device)
    def evaluate(fast):
        z=pos.clone().requires_grad_(True);theta=z.new_tensor(.7,requires_grad=True);u,v,D=z
        if fast:value=rectangular_radial(u[None],v[None],D[None],p,power).sum()
        else:
            t=Taylor(p,power);matrix=t.m2l_matrix(D[None]);a=monomials(u[None],p,True);b=monomials(v[None],p,False)
            value=torch.einsum('ka,kab,kb->',a,matrix,b)
        e=value*theta**2;g,=torch.autograd.grad(e,z,create_graph=True)
        d=torch.cos(torch.arange(z.numel(),device=device,dtype=z.dtype)).reshape_as(z)
        h,=torch.autograd.grad((g*d).sum(),z,retain_graph=True)
        gt,=torch.autograd.grad(e.square()+g.square().sum(),theta)
        return [v.detach() for v in (e,g,h,gt)]
    for a,b in zip(evaluate(False),evaluate(True)):torch.testing.assert_close(a,b,atol=2e-9,rtol=2e-9)


@pytest.mark.parametrize('p',[4,5])
@pytest.mark.parametrize('body',[False,True])
def test_singleton_dispatch_preserves_whole_operator(p,body):
    torch.set_default_dtype(torch.float64);torch.set_num_threads(1)
    from scripts.stage8_structure_and_cost import geometry,tree_for
    pos,anchors,L=geometry(2,8.);pos=torch.cat([pos,pos[:1]+pos.new_tensor([[.15,.13,.1]])])
    def evaluate(fast):
        x=pos.clone().requires_grad_(True);theta=torch.linspace(.2,.8,9,requires_grad=True)
        q=torch.cat([torch.sin(x/7),torch.cos(x/9),torch.sin(x/11)],1)*theta
        tree=tree_for(x,anchors,L)
        op=FMM(p=p,smooth_mac=True,kernel_scale=1.,pair_switch=(5,7),use_lattice_m2l=True,singleton_bivariate=fast)
        op.near_strategy='sparse_leaf';op.body_frame_energy=body;op.far_energy_recompute=True;op.m2l_chunk_size=512;op.singleton_chunk_size=512
        b,st=op.energy_bilinears(x,q,tree)
        if fast:assert st['singleton_bivariate_blocks']>0
        e=(b*x.new_tensor([.2,-.1,.03])).sum();f,=torch.autograd.grad(-e,x,create_graph=True)
        h,=torch.autograd.grad((f*torch.cos(torch.arange(x.numel())).reshape_as(x)).sum(),x,retain_graph=True)
        g,=torch.autograd.grad(e.square()+f.square().mean(),theta)
        return [v.detach() for v in (e,f,h,g)]
    for a,b in zip(evaluate(False),evaluate(True)):torch.testing.assert_close(a,b,atol=2e-9,rtol=2e-9)
