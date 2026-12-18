"""Ragged differentiable node--atom support, grouped by fixed template level."""
import numpy as np
import torch


def node_support(tree,x,max_level=None,shared=None):
    if getattr(tree,'template_lattice_centers',None) is None or not hasattr(tree,'leaf_weights'):
        raise ValueError('Certified soft template required')
    L=max(n.depth for n in tree.nodes);limit=L if max_level is None else min(int(max_level),L)
    cache=getattr(shared,'ragged_support',{}) if shared is not None else {}
    if limit in cache:return cache[limit]
    levels=np.asarray([L-n.depth for n in tree.nodes]);sizes=np.asarray([len(n.atoms) if levels[k]<=limit else 0 for k,n in enumerate(tree.nodes)],dtype=np.int64)
    offsets=np.zeros(len(sizes),dtype=np.int64);atoms=[];values=[];cursor=0;starts=[]
    tensor=lambda a:torch.as_tensor(a,device=x.device,dtype=torch.long)
    for level in range(limit+1):
        nodes=np.flatnonzero(levels==level);start=cursor;starts.append(start)
        for k in nodes:offsets[k]=cursor;atoms.extend(tree.nodes[k].atoms);cursor+=sizes[k]
        if level==0:weights=torch.cat([tree.leaf_weights[int(k)] for k in nodes])
        else:
            src=[];dst=[]
            for k in nodes:
                parent=np.asarray(tree.nodes[k].atoms)
                for child in tree.nodes[k].children:
                    if levels[child]!=level-1:raise ValueError('Expected adjacent fixed template levels')
                    src.extend((offsets[child]+np.arange(sizes[child])-starts[level-1]).tolist())
                    dst.extend((offsets[k]+np.searchsorted(parent,tree.nodes[child].atoms)-start).tolist())
            weights=x.new_zeros(cursor-start).index_add(0,tensor(dst),values[-1][tensor(src)])
        values.append(weights)
    result={'sizes':sizes,'offsets':offsets,'atoms':np.asarray(atoms,dtype=np.int64),
            'values':torch.cat(values),'levels':levels,'incidences':cursor,'max_level':limit}
    if shared is not None:cache[limit]=result;shared.ragged_support=cache
    return result


def sparse_node_pairs(x,tree,blocks,shared=None,max_expanded=8_000_000):
    empty=torch.empty(0,device=x.device,dtype=torch.long)
    if not len(blocks):return empty,empty,x.new_empty(0),0
    L=max(n.depth for n in tree.nodes);limit=max(L-tree.nodes[k].depth for pair in blocks.pairs for k in pair)
    data=node_support(tree,x,limit,shared);sizes,offsets,atoms=data['sizes'],data['offsets'],data['atoms']
    ab=np.asarray(blocks.pairs,dtype=np.int64);a,b=ab.T;counts=sizes[a]*sizes[b]
    total=int(counts.sum())
    if total>max_expanded:raise RuntimeError('Sparse support-product guard: '+str(total))
    ends=np.cumsum(counts);starts=ends-counts;ids=np.repeat(np.arange(len(a)),counts)
    local=np.arange(total)-np.repeat(starts,counts)
    ai=offsets[a[ids]]+local//sizes[b[ids]];bi=offsets[b[ids]]+local%sizes[b[ids]]
    ii,jj=atoms[ai],atoms[bi];valid=(ii!=jj)&((a[ids]!=b[ids])|(ai<bi))
    ii,jj,ai,bi,ids=(v[valid] for v in (ii,jj,ai,bi,ids))
    codes=np.minimum(ii,jj)*len(x)+np.maximum(ii,jj);unique,inverse=np.unique(codes,return_inverse=True)
    tensor=lambda a:torch.as_tensor(a,device=x.device,dtype=torch.long)
    weights=blocks.weights[tensor(ids)]*data['values'][tensor(ai)]*data['values'][tensor(bi)]
    weight=x.new_zeros(len(unique)).index_add(0,tensor(inverse),weights)
    return tensor(unique//len(x)),tensor(unique%len(x)),weight,len(codes)
