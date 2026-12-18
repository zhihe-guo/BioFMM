"""Learned CG-coupled M2L feature transport in an e3nn irrep basis.

The same equivariant linear map acts on every Cartesian spatial coefficient.
This preserves joint feature/spatial covariance. Its learned angular modulation
does not inherit a classical Coulomb truncation bound automatically.
"""
import torch
from torch import nn


class EquivariantAngularTransport(nn.Module):
    def __init__(self,channels=1,width=8):
        super().__init__()
        with torch.serialization.safe_globals([slice]):from e3nn import o3
        features=o3.Irreps(f'{channels}x0e + {channels}x1o + {channels}x2e')
        angular=o3.Irreps.spherical_harmonics(2)
        self.harmonics=o3.SphericalHarmonics(angular,normalize=True,normalization='component')
        self.tensor_product=o3.FullyConnectedTensorProduct(features,angular,features,
                                                          internal_weights=False,shared_weights=False)
        self.radial=nn.Sequential(nn.Linear(2,width),nn.SiLU(),nn.Linear(width,self.tensor_product.weight_numel))
        self.gain=nn.Parameter(torch.tensor(1e-3,dtype=torch.float64))
        self.double()

    def forward(self,coefficients,delta):
        # coefficients: (blocks, spatial coefficients, feature dimensions)
        r=delta.square().sum(-1).sqrt()
        inv=torch.stack([torch.log1p(r),1/(1+r)],-1)
        weights=self.radial(inv)
        y=self.harmonics(delta)
        batch,spatial,dim=coefficients.shape
        yy=y[:,None,:].expand(-1,spatial,-1).reshape(batch*spatial,-1)
        ww=weights[:,None,:].expand(-1,spatial,-1).reshape(batch*spatial,-1)
        correction=self.tensor_product(coefficients.reshape(batch*spatial,dim),yy,ww).reshape(batch,spatial,dim)
        return coefficients+self.gain*correction
