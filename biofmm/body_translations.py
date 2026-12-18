"""Constant grid translations; molecular coordinates retain their full chart chain."""
from collections import OrderedDict
import copy
import numpy as np
import torch


class ConstantTranslations:
    """Bounded per-operator cache of immutable constant displacement tables."""
    def __init__(self,max_bytes=256*2**20):
        self.max_bytes=max_bytes;self.tables=OrderedDict();self.hits=0;self.misses=0;self.evictions=0

    def clear(self):self.tables.clear()

    def get(self,taylor,kind,offsets,spacing,like):
        offsets=np.asarray(offsets,dtype=np.int64).reshape(-1,3)
        if not len(offsets):return like.new_empty((0,len(taylor.aa),len(taylor.aa)))
        unique,inverse=np.unique(offsets,axis=0,return_inverse=True)
        key=(kind,taylor.p,taylor.kernel_power if kind=='m2l' else None,float(spacing).hex(),str(like.device),str(like.dtype))
        table,mapping=self.tables.pop(key,(None,{}));new=[tuple(row) for row in unique.tolist() if tuple(row) not in mapping]
        width=len(taylor.aa)**2;needed=(len(mapping)+len(new))*width*like.element_size()
        if needed>self.max_bytes:
            table=None;mapping={};new=[tuple(row) for row in unique.tolist()];needed=len(new)*width*like.element_size();self.evictions+=1
        if needed>self.max_bytes:raise RuntimeError('Constant translation table exceeds configured byte budget')
        if new:
            with torch.no_grad():
                delta=like.new_tensor(new)*(float(spacing)/2)
                values=taylor.m2l_matrix(delta) if kind=='m2l' else taylor.m2m_matrix(delta)
                base=len(mapping);table=values if table is None else torch.cat([table,values],0)
                mapping.update({row:base+i for i,row in enumerate(new)})
            self.misses+=len(new)
        self.hits+=len(unique)-len(new);self.tables[key]=(table,mapping)
        while sum(v[0].numel()*v[0].element_size() for v in self.tables.values())>self.max_bytes:
            self.tables.popitem(last=False);self.evictions+=1
        with torch.no_grad():
            rows=[mapping[tuple(row)] for row in unique.tolist()]
            ids=torch.as_tensor(np.asarray(rows)[inverse],device=like.device,dtype=torch.long)
            result=table[ids]
        assert not result.requires_grad and result.grad_fn is None
        return result

    def statistics(self):
        return {'body_cache_hits':self.hits,'body_cache_misses':self.misses,'body_cache_evictions':self.evictions,
                'body_cache_bytes':sum(v[0].numel()*v[0].element_size() for v in self.tables.values()),'body_cache_limit_bytes':self.max_bytes}


def body_geometry(x,tree,prepared):
    if getattr(tree,'body_positions',None) is None or getattr(tree,'template_lattice_centers',None) is None:
        raise ValueError('Body energy requires a certified single soft grid with differentiable body positions')
    if len(getattr(tree,'ptr',(0,len(x))))!=2:raise NotImplementedError('Body energy pilot supports a single chart')
    cached=getattr(prepared,'body_energy_geometry',None) if prepared is not None else None
    if cached is not None:return cached
    from .fmm import PreparedGeometry
    view=copy.copy(tree);view.body_coordinate_execution=True;view.centers=x.new_tensor(tree.template_centers)
    shared=PreparedGeometry(view.centers,prepared.radii,prepared.far,prepared.near) if prepared is not None else None
    result=(tree.body_positions,view,shared)
    if prepared is not None:prepared.body_energy_geometry=result
    return result
