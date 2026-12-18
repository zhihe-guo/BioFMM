"""Learnable l=0,1,2 tensor sources with a documented Cartesian STF basis.

The 5 STF coordinates are an orthonormal basis of traceless symmetric 3x3
tensors. Frobenius contraction equals their Euclidean dot product. No particular
e3nn real-harmonic ordering is assumed.
"""
from __future__ import annotations
import math
import torch
from torch import nn
from .reference import cutoff_c2
from .fmm import FMM


def stf_basis(dtype=torch.float64):
    b=torch.zeros(5,3,3,dtype=dtype)
    b[0,0,0]=1/math.sqrt(2);b[0,1,1]=-1/math.sqrt(2)
    b[1,0,0]=b[1,1,1]=1/math.sqrt(6);b[1,2,2]=-2/math.sqrt(6)
    for k,(i,j) in enumerate([(0,1),(0,2),(1,2)],2):
        b[k,i,j]=b[k,j,i]=1/math.sqrt(2)
    return b


class TensorSources(nn.Module):
    def __init__(self,width=12,channels=1):
        super().__init__();self.channels=channels
        self.net=nn.Sequential(nn.Linear(4,width),nn.SiLU(),nn.Linear(width,3*channels))
        self.register_buffer('basis',stf_basis())
        self.gains=nn.Parameter(torch.tensor([.08,.03,.03],dtype=torch.float64))
        self.double()

    def forward(self,x,z,charge):
        delta=x[None,:,:]-x[:,None,:]
        r2=delta.square().sum(-1)
        r=(r2+1e-18).sqrt()
        eye=torch.eye(len(x),device=x.device,dtype=x.dtype)
        w=cutoff_c2(r)*(1-eye)/(1+r2)
        vector=(w[:,:,None]*delta).sum(1)
        outer=delta[:,:,:,None]*delta[:,:,None,:]
        traceless=outer-r2[:,:,None,None]*torch.eye(3,device=x.device,dtype=x.dtype)/3
        tensor=(w[:,:,None,None]*traceless).sum(1)
        stf=torch.einsum('nij,kij->nk',tensor,self.basis)
        inv=torch.stack([z.to(x.dtype)/10,charge,w.sum(1)/10,
                         vector.square().sum(-1)/(1+vector.square().sum(-1))],-1)
        g=self.net(inv).reshape(len(x),3,self.channels)
        scalar=charge[:,None]*(1+self.gains[0]*torch.tanh(g[:,0]))/math.sqrt(self.channels)
        vec=self.gains[1]*g[:,1,:,None]*vector[:,None,:]
        ten=self.gains[2]*g[:,2,:,None]*stf[:,None,:]
        return torch.cat([scalar,vec.flatten(1),ten.flatten(1)],-1)


class BioFMMEnergy(nn.Module):
    def __init__(self,p=3,channels=1,width=12,theta=.4,smooth_mac=False):
        super().__init__();self.channels=channels
        self.sources=TensorSources(width,channels)
        self.radial=nn.Sequential(nn.Linear(2,width),nn.SiLU(),nn.Linear(width,3))
        self.fmm=FMM(p,theta,smooth_mac)
        self.double()

    def gate(self,r):
        inv=torch.stack([torch.log1p(r),1/(1+r)],-1)
        g=1+.05*torch.tanh(self.radial(inv))
        c=self.channels
        return torch.cat([g[:,0,None].expand(-1,c),g[:,1,None].expand(-1,3*c),
                          g[:,2,None].expand(-1,5*c)],-1)

    def forward(self,x,z,charge,tree,return_stats=False):
        q=self.sources(x,z,charge)
        return self.fmm.evaluate(x,q,tree,self.gate,return_stats)
