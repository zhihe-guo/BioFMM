import pytest
import torch
from biofmm.taylor import Taylor


@pytest.mark.parametrize('p',[1,2,3,4])
@pytest.mark.parametrize('power',[1,6])
def test_packed_kernel_derivatives_preserve_two_coordinate_derivatives(p,power):
    torch.set_default_dtype(torch.float64)
    def evaluate(packed):
        delta=torch.tensor([[0.,2.,3.],[4.,0.,-1.],[2.,1.,0.]],requires_grad=True)
        value=Taylor(p,power,packed).derivative_values(delta)
        weights=torch.cos(torch.arange(value.numel())).reshape_as(value)
        first,=torch.autograd.grad((value*weights).sum(),delta,create_graph=True)
        second,=torch.autograd.grad((first*torch.sin(torch.arange(delta.numel())).reshape_as(delta)).sum(),delta)
        return value.detach(),first.detach(),second.detach()
    for reference,packed in zip(evaluate(False),evaluate(True)):
        torch.testing.assert_close(reference,packed,atol=2e-10,rtol=2e-11)
