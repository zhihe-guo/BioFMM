"""Exact bounded integer grouping; no coordinate/parameter tensors are cached."""
from collections import OrderedDict
import hashlib
import numpy as np
import torch

def packed_unique(keys):
    keys=np.asarray(keys,dtype=np.int64)
    if not len(keys):return np.empty(0,dtype=np.int64),np.empty(0,dtype=np.int64)
    lows=[int(keys[:,j].min()) for j in range(keys.shape[1])];widths=[int(keys[:,j].max())-lo+1 for j,lo in enumerate(lows)];capacity=1
    for width in widths:capacity*=width
    if capacity>np.iinfo(np.int64).max:
        _,indices,inverse=np.unique(keys,axis=0,return_index=True,return_inverse=True);return indices,inverse
    codes=np.zeros(len(keys),dtype=np.int64)
    for j,(lo,width) in enumerate(zip(lows,widths)):codes=codes*width+(keys[:,j]-lo)
    _,indices,inverse=np.unique(codes,return_index=True,return_inverse=True)
    return indices,inverse

class BodyGrouping:
    def __init__(self,max_bytes=64*2**20):self.max_bytes=max_bytes;self.entries=OrderedDict();self.hits=0;self.misses=0
    def clear(self):self.entries.clear()
    def get(self,tree,centers,aa,bb,request):
        grid=np.asarray(tree.template_lattice_centers,dtype=np.int64);graphs=np.asarray(getattr(tree,'template_graphs',np.zeros(len(grid),dtype=np.int64)),dtype=np.int64)
        h=hashlib.sha256(grid.tobytes());h.update(graphs.tobytes());key=(request,h.digest(),str(centers.device))
        if key in self.entries:
            self.hits+=1;value=self.entries.pop(key);self.entries[key]=value;return value
        self.misses+=1;a=np.asarray(aa,dtype=np.int64);b=np.asarray(bb,dtype=np.int64)
        if np.any(graphs[a]!=graphs[b]):raise AssertionError('Cross-chart block')
        keys=np.column_stack([graphs[a],grid[b]-grid[a]]);indices,inverse=packed_unique(keys)
        value=tuple(torch.as_tensor(x,device=centers.device,dtype=torch.long) for x in [a[indices],b[indices],inverse]);size=sum(t.numel()*t.element_size() for t in value)
        if size<=self.max_bytes:
            self.entries[key]=value
            while self.bytes()>self.max_bytes:self.entries.popitem(last=False)
        return value
    def bytes(self):return sum(t.numel()*t.element_size() for value in self.entries.values() for t in value)
    def statistics(self):return {'body_group_cache_hits':self.hits,'body_group_cache_misses':self.misses,'body_group_cache_bytes':self.bytes(),'body_group_cache_limit_bytes':self.max_bytes}
