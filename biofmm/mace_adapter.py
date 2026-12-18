"""Explicit first-product injection for the verified MACE 0.3.16 Python API.

The wrapped product has an explicit per-forward context (no forward hooks).
Single-graph eager execution only; not thread-safe or TorchScript-compatible.
The context is always cleared. DDP processes can each own their model instance.
"""
from __future__ import annotations
from dataclasses import dataclass
import torch
from torch import nn
from .fmm import FMM
from .angular_transport import EquivariantAngularTransport


@dataclass
class Context:
    positions: torch.Tensor
    tree: object


class InjectedProduct(nn.Module):
    def __init__(self,product,irreps,p=2,source_channels=1):
        super().__init__()
        with torch.serialization.safe_globals([slice]):from e3nn import o3
        self.product=product
        source=o3.Irreps(f'{source_channels}x0e + {source_channels}x1o + {source_channels}x2e')
        self.to_source=o3.Linear(irreps,source)
        self.from_field=o3.Linear(source,irreps)
        self.gain=nn.Parameter(torch.tensor(1e-3,dtype=torch.float64))
        self.source_channels=source_channels
        self.radial=nn.Sequential(nn.Linear(2,8),nn.SiLU(),nn.Linear(8,3))
        self.angular=EquivariantAngularTransport(source_channels)
        self.fmm=FMM(p=p,smooth_mac=True)
        self.context=None
        self.last_stats={}

    def gate(self,r):
        g=1+.05*torch.tanh(self.radial(torch.stack([torch.log1p(r),1/(1+r)],-1)))
        c=self.source_channels
        return torch.cat([g[:,0,None].expand(-1,c),g[:,1,None].expand(-1,3*c),
                          g[:,2,None].expand(-1,5*c)],-1)

    def forward(self,node_feats,sc,node_attrs):
        h=self.product(node_feats=node_feats,sc=sc,node_attrs=node_attrs)
        if self.context is None:raise RuntimeError('Missing explicit Bio-FMM graph context')
        q=self.to_source(h)
        field,stats=self.fmm.evaluate(self.context.positions,q,self.context.tree,self.gate,
                                     return_field=True,return_stats=True,transport=self.angular)
        self.last_stats=stats
        return h+self.gain*self.from_field(field)


class MACEBioFMM(nn.Module):
    def __init__(self,backbone,hidden_irreps,p=2,source_channels=1):
        super().__init__();self.backbone=backbone
        if not len(backbone.products):raise ValueError('MACE has no product blocks')
        backbone.products[0]=InjectedProduct(backbone.products[0],hidden_irreps,p,source_channels)

    def forward(self,data,tree,training=False,compute_force=True):
        if len(data['ptr'])!=2:raise ValueError('Prototype adapter supports one graph per forward')
        product=self.backbone.products[0]
        if product.context is not None:raise RuntimeError('Concurrent/reentrant forward is unsupported')
        positions=data['positions']
        if compute_force and not positions.requires_grad:
            positions=positions.detach().clone().requires_grad_(True)
            data=dict(data,positions=positions)
        product.context=Context(positions,tree)
        try:
            out=self.backbone(data,training=training,compute_force=False)
            if compute_force:
                force,=torch.autograd.grad(-out['energy'].sum(),positions,create_graph=training,retain_graph=training)
                out['forces']=force
            out['biofmm_stats']=dict(product.last_stats)
            return out
        finally:product.context=None


def graph_from_arrays(x,z,elements,cutoff=5,neighbor_backend='dense'):
    """Nonperiodic explicit graph; no third-party neighbor-list ABI needed."""
    zz=torch.as_tensor(elements,device=x.device)
    attrs=(z[:,None]==zz[None,:]).to(x.dtype)
    if not bool((attrs.sum(1)==1).all()):raise ValueError('Unsupported atomic number')
    if neighbor_backend=='dense':
        r=torch.cdist(x.detach(),x.detach())
        i,j=torch.where((r<cutoff)&(~torch.eye(len(x),device=x.device,dtype=torch.bool)))
    elif neighbor_backend=='cells':
        import itertools,numpy as np
        positions=x.detach().cpu().numpy();cells=np.floor(positions/cutoff).astype(np.int64);buckets={}
        for k,key in enumerate(map(tuple,cells)):buckets.setdefault(key,[]).append(k)
        ii=[];jj=[]
        for key,ids in buckets.items():
            for offset in itertools.product([-1,0,1],repeat=3):
                other=tuple(a+b for a,b in zip(key,offset))
                if other<key or other not in buckets:continue
                a=np.asarray(ids,dtype=np.int64);b=np.asarray(buckets[other],dtype=np.int64)
                delta=positions[a,None,:]-positions[b][None,:,:]
                ia,ib=np.where((delta*delta).sum(-1)<cutoff**2)
                aa=a[ia];bb=b[ib];keep=aa<bb if other==key else aa!=bb;aa=aa[keep];bb=bb[keep]
                ii.extend(aa.tolist());jj.extend(bb.tolist());ii.extend(bb.tolist());jj.extend(aa.tolist())
        codes=np.asarray(ii,dtype=np.int64)*len(x)+np.asarray(jj,dtype=np.int64);order=np.argsort(codes)
        i=torch.as_tensor(np.asarray(ii,dtype=np.int64)[order],device=x.device)
        j=torch.as_tensor(np.asarray(jj,dtype=np.int64)[order],device=x.device)
    else:raise ValueError('Unknown neighbor backend')
    return {'positions':x,'node_attrs':attrs,'edge_index':torch.stack([i,j]),
            'shifts':x.new_zeros((len(i),3)),'unit_shifts':x.new_zeros((len(i),3)),
            'cell':x.new_zeros((3,3)),'batch':torch.zeros(len(x),device=x.device,dtype=torch.long),
            'ptr':torch.tensor([0,len(x)],device=x.device),'head':torch.tensor([0],device=x.device)}


def batch_graphs_from_arrays(positions,atomic_numbers,elements,cutoff=5,neighbor_backend='cells'):
    """Disconnected atom graphs. Build spatial trees from views of returned positions."""
    if not positions or len(positions)!=len(atomic_numbers):raise ValueError('Empty or mismatched graph batch')
    graphs=[graph_from_arrays(x,z,elements,cutoff,neighbor_backend) for x,z in zip(positions,atomic_numbers)]
    sizes=[len(x) for x in positions];ptr=[0]
    for n in sizes:ptr.append(ptr[-1]+n)
    x=torch.cat(positions);edges=torch.cat([g['edge_index']+offset for g,offset in zip(graphs,ptr[:-1])],-1)
    return {'positions':x,'node_attrs':torch.cat([g['node_attrs'] for g in graphs]),'edge_index':edges,
        'shifts':x.new_zeros((edges.shape[1],3)),'unit_shifts':x.new_zeros((edges.shape[1],3)),
        'cell':x.new_zeros((len(graphs),3,3)),
        'batch':torch.repeat_interleave(torch.arange(len(graphs),device=x.device),torch.tensor(sizes,device=x.device)),
        'ptr':torch.tensor(ptr,device=x.device),'head':torch.zeros(len(graphs),device=x.device,dtype=torch.long)}
