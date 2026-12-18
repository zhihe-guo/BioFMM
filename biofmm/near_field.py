"""Exact near allocation using dense capacity or sparse residual-leaf paths.

No atomic Cartesian-product expansion. Resident geometry is quadratic in
active nodes in the capacity path. The explicit sparse_leaf path avoids these
matrices, but its cost still depends on actual leaf occupancy and residual pairs.
"""
import numpy as np
import torch
from torch.utils.checkpoint import checkpoint,set_checkpoint_early_stop

def support_matrix(tree,x,all_nodes=False):
    leaves=[k for k,n in enumerate(tree.nodes) if not n.children]
    mapping={k:i for i,k in enumerate(leaves)}
    rows=[];atoms=[];values=[]
    for k in leaves:
        ids=tree.nodes[k].atoms;rows.extend([k if all_nodes else mapping[k]]*len(ids));atoms.extend(ids)
        values.append(tree.leaf_weights[k] if hasattr(tree,'leaf_weights') else x.new_ones(len(ids)))
    weights=torch.cat(values);index=lambda z:torch.as_tensor(z,device=x.device,dtype=torch.long)
    u=x.new_zeros((len(tree.nodes) if all_nodes else len(leaves),len(x))).index_put((index(rows),index(atoms)),weights,accumulate=True)
    if all_nodes:
        height=[0]*len(tree.nodes);levels={}
        for k,n in enumerate(tree.nodes):
            if n.children:
                height[k]=1+max(height[c] for c in n.children)
                pp,cc=levels.setdefault(height[k],([],[]));pp.extend([k]*len(n.children));cc.extend(n.children)
        for h,(pp,cc) in sorted(levels.items()):u=u.index_add(0,index(pp),u[index(cc)])
    return u,mapping

def prepare_geometry(x,tree,far,near,shared,strategy,max_matrix_bytes):
    cache=getattr(shared,'near_v20_geometry',{}) if shared is not None else {}
    if strategy in cache:return cache[strategy]
    complement=strategy=='complement_chunked';size=len(tree.nodes) if complement else sum(not n.children for n in tree.nodes)
    estimate=size*size*x.element_size()
    if estimate>max_matrix_bytes:raise RuntimeError('Resident allocation-matrix guard: '+str(estimate)+' bytes')
    u,mapping=support_matrix(tree,x,complement);blocks=far if complement else near
    pairs=blocks.pairs if hasattr(blocks,'pairs') else [(a,b) for a,b,w in blocks]
    weights=blocks.weights if hasattr(blocks,'weights') else torch.stack([w for a,b,w in blocks]) if pairs else x.new_empty(0)
    if pairs:
        ab=np.asarray(pairs,dtype=np.int64)
        if not complement:ab=np.asarray([(mapping[a],mapping[b]) for a,b in pairs],dtype=np.int64)
        a=torch.as_tensor(ab[:,0],device=x.device);b=torch.as_tensor(ab[:,1],device=x.device);off=a!=b
        ii=torch.cat([a,b[off]]);jj=torch.cat([b,a[off]]);vv=torch.cat([weights,weights[off]])
        adjacency=x.new_zeros((size,size)).index_put((ii,jj),vv,accumulate=True)
    else:adjacency=x.new_zeros((size,size))
    z=adjacency@u
    meta={'near_weight_construction':strategy,'expanded_near_pairs':0,'expanded_far_pairs':0,
          'allocation_matrix_dimension':size,'allocation_matrix_bytes':estimate,'support_matrix_bytes':u.numel()*u.element_size(),
          'pair_enumeration':'all unordered graph pairs in tiles; quadratic enumeration, dense geometry contractions',
          'direct_pairs':len(x)*(len(x)-1)//2,'geometry_block_entries':len(pairs)}
    result=(u,z,meta)
    if shared is not None:cache[strategy]=result;shared.near_v20_geometry=cache
    return result

def near_energy(op,x,q,tree,far,near,shared):
    if len(getattr(tree,'ptr',(0,len(x))))!=2:raise NotImplementedError('Tiled allocation pilot supports a single graph')
    if op.near_strategy=='sparse_leaf':return sparse_leaf_energy(op,x,q,tree,near,shared)
    if op.near_pair_columns<=0:raise ValueError('Positive near pair tile width required')
    strategy=op.near_strategy;u,z,meta=prepare_geometry(x,tree,far,near,shared,strategy,op.near_matrix_bytes_limit)
    width=op.near_pair_columns;n=len(x);energy=q.sum()*0+x.sum()*0+x.new_zeros(3)
    for begin in range(0,n,width):
        end=min(begin+width,n)
        def tile(xx,qq,uu,zz,start=begin,stop=end,complement=strategy=='complement_chunked'):
            omega=uu.T@zz[:,start:stop]
            if complement:omega=1-omega
            rows=torch.arange(n,device=xx.device)[:,None].expand(n,stop-start)
            cols=torch.arange(start,stop,device=xx.device)[None,:].expand(n,stop-start)
            keep=rows<cols;i=rows[keep];j=cols[keep]
            product=qq[i]*qq[j];group=torch.stack([product[:,0],product[:,1:4].sum(-1),product[:,4:9].sum(-1)],-1)
            kernel=op.pair_kernel((xx[i]-xx[j]).norm(dim=-1))
            return (group*(omega[keep]*kernel)[:,None]).sum(0)
        if op.near_checkpoint and torch.is_grad_enabled():
            with set_checkpoint_early_stop(True):value=checkpoint(tile,x,q,u,z,use_reentrant=False,preserve_rng_state=False)
        else:value=tile(x,q,u,z)
        energy=energy+value
    return energy,dict(meta,near_pair_columns=width,near_checkpoint=op.near_checkpoint,max_pair_tile_items=n*min(n,width))


def sparse_leaf_energy(op,x,q,tree,near,shared=None):
    """Exact residual-leaf sum, coalesced BEFORE evaluating physical pair kernels.

    Uses the existing reference identity and its complete differentiable weights.
    No distance truncation, epsilon pruning, dense adjacency/support matrices or
    graph-wide triangular index is introduced. np.unique in _near_pairs makes
    discrete coalescing O(R log R) for R expanded residual-support entries; this
    is not a claim that arbitrary geometries or full training cost are linear.
    """
    cached=getattr(shared,'sparse_leaf_pairs',None) if shared is not None else None
    if cached is None:
        if any(tree.nodes[k].children for pair in near.pairs for k in pair):
            from .node_support import sparse_node_pairs
            cached=sparse_node_pairs(x,tree,near,shared)
        else:cached=op._near_pairs(x,tree,near)
        if shared is not None:shared.sparse_leaf_pairs=cached
    i,j,weights,expanded=cached
    energy=q.sum()*0+x.sum()*0+x.new_zeros(3)
    if len(i):
        product=q[i]*q[j]
        groups=torch.stack([product[:,0],product[:,1:4].sum(-1),product[:,4:9].sum(-1)],-1)
        kernel=op.pair_kernel((x[i]-x[j]).norm(dim=-1))
        energy=energy+(groups*(weights*kernel)[:,None]).sum(0)
    return energy,{'near_weight_construction':'sparse_leaf',
                   'expanded_near_pairs':expanded,'expanded_far_pairs':0,
                   'direct_pairs':len(i),'allocation_matrix_bytes':0,
                   'support_matrix_bytes':0,
                   'pair_enumeration':'residual leaf products coalesced by physical pair; no global pair enumeration',
                   'near_checkpoint':False,
                   'complexity_scope':'O(R log R) discrete coalescing, O(R+P) near storage; no uniform sparsity guarantee'}
