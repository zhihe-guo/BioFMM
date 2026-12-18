import torch
from biofmm.data import synthetic
from biofmm.soft_hierarchy import build_soft_hierarchy
from biofmm.fmm import FMM


def test_cpu_topology_preserves_tree_weights_forces_hessian_and_source_gradient():
    torch.set_default_dtype(torch.float64);torch.set_num_threads(1)
    system=synthetic(16);position=system.positions.clone();position[8:,0]+=20
    def evaluate(cpu):
        x=position.clone().requires_grad_(True);amplitude=x.new_tensor(.7,requires_grad=True)
        tree=build_soft_hierarchy(x,list(range(16)),list(range(16)),anchors=system.anchors,spacing=.5,levels=8,cpu_topology=cpu)
        q=(amplitude+.1*torch.sin(x[:,0]))[:,None]
        energy=FMM(p=2,smooth_mac=True).evaluate(x,q,tree)
        force,=torch.autograd.grad(-energy,x,create_graph=True)
        direction=torch.sin(torch.arange(x.numel())).reshape_as(x)
        hessian,=torch.autograd.grad((force*direction).sum(),x,retain_graph=True)
        source,=torch.autograd.grad(energy.square()+force.square().mean(),amplitude)
        return tree,energy.detach(),force.detach(),hessian.detach(),source.detach()
    a=evaluate(False);b=evaluate(True)
    assert a[0].signature==b[0].signature
    torch.testing.assert_close(a[0].centers,b[0].centers,atol=0,rtol=0)
    torch.testing.assert_close(a[0].radii,b[0].radii,atol=0,rtol=0)
    for k in a[0].leaf_weights:torch.testing.assert_close(a[0].leaf_weights[k],b[0].leaf_weights[k],atol=0,rtol=0)
    for reference,optimized in zip(a[1:],b[1:]):torch.testing.assert_close(reference,optimized,atol=1e-10,rtol=1e-11)
