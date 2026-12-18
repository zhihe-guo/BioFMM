"""Structured direction-dependent vector kernel, with matching analytic M2L.

This is a prototype for the 1o->1o channel, not a general learned CG operator.
Hessian K_m(delta) = m*r^(-m-2)*[(m+2) n n^T - I].
The atom-distance window multiplies this declared matrix kernel.
"""
import torch
from .fmm import FMM,PreparedGeometry
from .taylor import Taylor,multi_factorial,monomials
from .reference import smoothstep5


def hessian_kernel(delta,power=1,switch=(5.,7.)):
    r2=delta.square().sum(-1);r=r2.sqrt();outer=delta[:,:,None]*delta[:,None,:]/r2[:,None,None]
    value=power*r.pow(-power-2)[:,None,None]*((power+2)*outer-torch.eye(3,device=delta.device,dtype=delta.dtype))
    if switch is not None:value=value*smoothstep5((r-switch[0])/(switch[1]-switch[0]))[:,None,None]
    return value


def direct_hessian_field(x,q,power=1,switch=(5.,7.)):
    i,j=torch.triu_indices(len(x),len(x),1,device=x.device);matrix=hessian_kernel(x[i]-x[j],power,switch)
    return torch.zeros_like(q).index_add(0,i,torch.bmm(matrix,q[j,:,None]).squeeze(-1)).index_add(0,j,torch.bmm(matrix,q[i,:,None]).squeeze(-1))


class HessianFMM(FMM):
    def __init__(self,p=2,kernel_power=1,**kwargs):
        if p>4:raise ValueError('Prototype Hessian kernel supports p<=4')
        super().__init__(p=p,kernel_power=kernel_power,**kwargs)
        self.high_derivatives=Taylor(p+1,kernel_power)

    def matrix(self,delta):
        aa=self.taylor.aa;lookup=[]
        for source in aa:
            row=[]
            for target in aa:
                channels=[]
                for i in range(3):
                    js=[]
                    for j in range(3):
                        d=[u+v for u,v in zip(source,target)];d[i]+=1;d[j]+=1
                        js.append(self.high_derivatives.dlookup[tuple(d)])
                    channels.append(js)
                row.append(channels)
            lookup.append(row)
        factors=delta.new_tensor([[(-1)**sum(a)/multi_factorial(b) for b in aa] for a in aa])
        return self.high_derivatives.derivative_values(delta)[...,torch.tensor(lookup,device=delta.device)]*factors[None,:,:,None,None]

    def evaluate(self,x,q,tree,gate=None,return_stats=False,return_field=False,transport=None,prepared=None):
        if q.shape!=(len(x),3) or gate is not None or transport is not None:raise ValueError('Vector sources and declared Hessian kernel required')
        data=self.prepare(x,tree) if prepared is None else prepared;centers,radii,far,near=data
        shared=data if isinstance(data,PreparedGeometry) else None;t=self.taylor
        mm,leaf_edges,levels=self._upward_batched(x,q,tree,centers,shared);local=torch.zeros_like(mm)
        if far:
            a=[a for a,b in far.pairs]+[b for a,b in far.pairs];b=[b for a,b in far.pairs]+[a for a,b in far.pairs]
            w=torch.cat([far.weights,far.weights]);delta=centers[b]-centers[a]
            values=torch.einsum('kabij,kaj->kbi',self.matrix(delta),mm[a])
            local=local.index_add(0,torch.tensor(b,device=x.device),values*w[:,None,None])
        for level,(parents,children) in enumerate(reversed(levels)):
            key=(t.p,level);matrix=shared.down_matrices.get(key) if shared is not None else None
            if matrix is None:
                matrix=t.l2l_matrix(centers[children]-centers[parents])
                if shared is not None:shared.down_matrices[key]=matrix
            local=local.index_add(0,children,torch.bmm(matrix,local[parents]))
        leaves,atoms,weights=leaf_edges;basis=monomials(x[atoms]-centers[leaves],t.p)
        field=torch.zeros_like(q).index_add(0,atoms,torch.einsum('ea,ead->ed',basis,local[leaves])*weights[:,None])
        if shared is not None and shared.near_pairs is not None:near_data=shared.near_pairs
        elif not far:
            i,j=torch.triu_indices(len(x),len(x),1,device=x.device);near_data=(i,j,x.new_ones(len(i)),len(i))
        elif self.dense_complement_threshold and len(x)<=self.dense_complement_threshold:near_data=self._near_complement(x,tree,far,shared)
        else:near_data=self._near_pairs(x,tree,near)
        if shared is not None:shared.near_pairs=near_data
        i,j,w,expanded=near_data
        if len(i):
            matrix=hessian_kernel(x[i]-x[j],self.kernel_power,self.pair_switch)*w[:,None,None]
            field=field.index_add(0,i,torch.bmm(matrix,q[j,:,None]).squeeze(-1)).index_add(0,j,torch.bmm(matrix,q[i,:,None]).squeeze(-1))
        field=field*self.kernel_scale;result=field if return_field else .5*(q*field).sum()
        stats={'nodes':len(tree.nodes),'far_blocks':len(far),'near_blocks':len(near),'direct_pairs':len(i),'expanded_weight_pairs':expanded,'tree_id':tree.signature,'kernel':'windowed_Hessian_r^-'+str(self.kernel_power)}
        return (result,stats) if return_stats else result
