import numpy as np,torch
from types import SimpleNamespace
from biofmm.body_grouping import packed_unique,BodyGrouping

def test_packed_integer_grouping_matches_lexicographic_oracle_and_overflow():
    rng=np.random.default_rng(612)
    for keys in [rng.integers(-50,50,(500,4)),np.array([[0,0,0,0],[0,1,0,0],[0,0,0,1],[0,0,0,0]]),np.array([[-2**62,0],[2**62,1]],dtype=np.int64)]:
        _,indices,inverse=np.unique(keys,axis=0,return_index=True,return_inverse=True);a,b=packed_unique(keys);np.testing.assert_array_equal(a,indices);np.testing.assert_array_equal(b,inverse)

def test_discrete_cache_invalidates_equal_length_requests_and_tree_layout():
    x=torch.zeros((1,3),dtype=torch.float64);tree=SimpleNamespace(template_lattice_centers=np.array([[0,0,0],[2,1,0],[3,2,1],[4,3,2]]));cache=BodyGrouping()
    requests=[([0,0,1],[1,2,3],b'a'),([0,1,2],[2,3,3],b'b')]
    for a,b,key in requests:
        value=cache.get(tree,x,a,b,key);keys=np.column_stack([np.zeros(len(a),dtype=int),tree.template_lattice_centers[b]-tree.template_lattice_centers[a]]);_,ind,inv=np.unique(keys,axis=0,return_index=True,return_inverse=True)
        for u,v in zip(value,[np.array(a)[ind],np.array(b)[ind],inv]):np.testing.assert_array_equal(u.numpy(),v)
    cache.get(tree,x,*requests[0]);assert cache.hits==1
    tree.template_lattice_centers[2]+=np.array([1,0,0]);cache.get(tree,x,*requests[0]);assert cache.misses==3
    assert all(not tensor.requires_grad for value in cache.entries.values() for tensor in value)
    small=BodyGrouping(max_bytes=1);small.get(tree,x,*requests[0]);assert small.bytes()==0
