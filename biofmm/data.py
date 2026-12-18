"""Small deterministic systems. Synthetic labels are NOT quantum labels."""
from __future__ import annotations
from dataclasses import dataclass
import torch
from .hierarchy import choose_anchors


@dataclass
class System:
    positions: torch.Tensor
    charges: torch.Tensor
    atomic_numbers: torch.Tensor
    atom_to_group: list
    group_to_residue: list
    anchors: tuple
    name: str


def synthetic(n=64,seed=1729):
    if n%8 or n<16:raise ValueError('Use N >= 16 divisible by eight')
    gen=torch.Generator().manual_seed(seed)
    k=torch.arange(n//2,dtype=torch.float64)
    half=torch.stack([.4*k,.25*torch.sin(.7*k),.3*torch.cos(.45*k)],1)
    x=torch.cat([half,half+torch.tensor([.15,9.,.25])])
    x=x+.015*torch.randn(x.shape,generator=gen,dtype=x.dtype)
    q=.25*torch.where(torch.arange(n)%2==0,1.,-1.).to(x.dtype)
    q=q+.01*torch.randn(n,generator=gen,dtype=x.dtype)
    q=q-q.mean()
    groups=(torch.arange(n)//2).tolist()
    residues=(torch.arange(n//2)//2).tolist()
    z=torch.where(torch.arange(n)%3==0,8,6)
    return System(x,q,z,groups,residues,choose_anchors(x),'synthetic_double_chain')


def deform(system,amount,kind='separation'):
    x=system.positions.clone()
    if kind=='separation':x[len(x)//2:,1]+=amount
    elif kind=='single_residue':x[-4:,0]+=amount
    elif kind=='torsion':
        angle=torch.as_tensor(amount,dtype=x.dtype)
        c,s=torch.cos(angle),torch.sin(angle)
        rot=torch.stack([torch.stack([c,-s]),torch.stack([s,c])])
        ids=torch.arange(len(x)//2,len(x))
        center=x[ids].mean(0)
        xx=x[ids]-center
        x[ids,1:]=xx[:,1:]@rot.T+center[1:]
    else:raise ValueError(kind)
    return x
