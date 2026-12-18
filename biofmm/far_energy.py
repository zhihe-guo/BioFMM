"""Tiled multilinear far energy with recursively recomputed adjoints.

Only compact node moments, unique kernel matrices, weights and edge indices
are saved. Backward uses an opaque tiled adjoint; its backward differentiates
the multilinear directional derivative through the same primitive. No tensor
is detached from the coordinate or learned-source chain.
"""
import torch
from torch.autograd import Function

def groups(value):return torch.stack([value[...,0],value[...,1:4].sum(-1),value[...,4:9].sum(-1)],-1)

class MutualEnergy(Function):
    @staticmethod
    def forward(ctx,a,b,k,w,source,target,mapping,chunk):
        ctx.save_for_backward(a,b,k,w,source,target,mapping);ctx.chunk=chunk;ctx.needs=ctx.needs_input_grad[:4];ctx.set_materialize_grads(False)
        result=a.new_zeros(3)
        for lo in range(0,len(source),chunk):
            hi=lo+chunk;aa=a[source[lo:hi]];bb=b[target[lo:hi]];kk=k[mapping[lo:hi]]
            values=torch.einsum('kad,kab,kbd->kd',aa,kk,bb)
            result+= (groups(values)*w[lo:hi,None]).sum(0)
        return result

    @staticmethod
    def backward(ctx,g):
        if g is None:return (None,)*8
        a,b,k,w,source,target,mapping=ctx.saved_tensors
        grads=MutualAdjoint.apply(a,b,k,w,g,source,target,mapping,ctx.chunk,ctx.needs)
        return (*grads,None,None,None,None)

class MutualAdjoint(Function):
    @staticmethod
    def forward(ctx,a,b,k,w,g,source,target,mapping,chunk,needs):
        ctx.save_for_backward(a,b,k,w,g,source,target,mapping);ctx.chunk=chunk;ctx.needs=needs;ctx.set_materialize_grads(False)
        ga=torch.zeros_like(a) if needs[0] else None;gb=torch.zeros_like(b) if needs[1] else None;gk=torch.zeros_like(k) if needs[2] else None;gw=torch.zeros_like(w) if needs[3] else None
        channel=torch.cat([g[:1],g[1:2].expand(3),g[2:3].expand(5)])
        for lo in range(0,len(source),chunk):
            hi=lo+chunk;si=source[lo:hi];ti=target[lo:hi];mi=mapping[lo:hi];aa=a[si];bb=b[ti];kk=k[mi];ww=w[lo:hi,None,None]
            if ga is not None:ga.index_add_(0,si,torch.einsum('kab,kbd->kad',kk,bb)*ww*channel)
            if gb is not None:gb.index_add_(0,ti,torch.einsum('kab,kad->kbd',kk,aa)*ww*channel)
            if gk is not None:gk.index_add_(0,mi,torch.einsum('kad,kbd->kab',aa*channel,bb)*ww)
            if gw is not None:gw[lo:hi]=(torch.einsum('kad,kab,kbd->kd',aa,kk,bb)*channel).sum(-1)
        return ga,gb,gk,gw

    @staticmethod
    def backward(ctx,va,vb,vk,vw):
        a,b,k,w,g,source,target,mapping=ctx.saved_tensors;higher=torch.is_grad_enabled();directions=(va,vb,vk,vw)
        with torch.enable_grad():
            # Separate proxies give partial derivatives even when inputs alias
            # or share coordinate ancestors. Clones preserve higher derivatives.
            values=[value.clone() if need else value for value,need in zip((a,b,k,w),ctx.needs)]
            direction=None
            for i,v in enumerate(directions):
                if v is None:continue
                args=list(values);args[i]=v
                term=MutualEnergy.apply(*args,source,target,mapping,ctx.chunk)
                direction=term if direction is None else direction+term
            if direction is None:return (None,)*10
            scalar=(direction*g).sum();requested=[v for v,need in zip(values,ctx.needs) if need]
            derivatives=torch.autograd.grad(scalar,requested,create_graph=higher,allow_unused=True) if requested and scalar.requires_grad else [None]*len(requested)
            it=iter(derivatives);result=[next(it) if need else None for need in ctx.needs]
        return (*result,direction if higher else direction.detach(),None,None,None,None,None)

def mutual_energy(a,b,k,w,source,target,mapping,chunk):
    if mapping is None:mapping=torch.arange(len(source),device=source.device)
    return MutualEnergy.apply(a,b,k,w,source,target,mapping,max(1,chunk))
