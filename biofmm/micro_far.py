"""Fixed-template leaf--leaf exact blocks; no occupancy-dependent switching."""
import torch


def exact_leaf_partition(tree,far,near,like,max_level=0):
    from .fmm import WeightedBlocks
    if getattr(tree,'template_lattice_centers',None) is None or not hasattr(tree,'leaf_weights'):
        raise ValueError('Exact leaf far requires a certified soft template')
    if len(getattr(tree,'ptr',(0,)))>2:raise NotImplementedError('Single soft chart required')
    if any(not node.children and node.kind!='soft_leaf' for node in tree.nodes):
        raise ValueError('Only fixed template level-zero leaves may be selected')
    def weighted(blocks):
        if isinstance(blocks,WeightedBlocks):return blocks
        return WeightedBlocks([(a,b) for a,b,w in blocks],torch.stack([w for a,b,w in blocks]) if blocks else like.new_empty(0))
    far,near=weighted(far),weighted(near)
    L=max(n.depth for n in tree.nodes)
    selected=[];remaining=[]
    for k,(a,b) in enumerate(far.pairs):
        (selected if max(L-tree.nodes[a].depth,L-tree.nodes[b].depth)<=max_level else remaining).append(k)
    def take(ids):return far.weights[torch.tensor(ids,device=like.device,dtype=torch.long)]
    return (WeightedBlocks([far.pairs[k] for k in remaining],take(remaining)),
            WeightedBlocks(near.pairs+[far.pairs[k] for k in selected],torch.cat([near.weights,take(selected)])),len(selected))
