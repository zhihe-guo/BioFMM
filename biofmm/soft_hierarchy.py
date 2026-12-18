"""Sparse evaluation of a fixed-depth C2 overlap octree template.

Residues distribute to eight grid vertices. The fixed chemical mapping is
retained; only active nodes are materialized. Geometry bounds do not depend on
the active atom set. Valid on a declared root domain and nondegenerate fixed
anchor chart. This is an eager reference, not a fused GPU implementation.
"""
from dataclasses import dataclass
import itertools,math
import torch
from .hierarchy import Hierarchy,Node,body_frame
from .reference import smoothstep5


@dataclass
class SoftHierarchy(Hierarchy):
    leaf_weights: dict
    centers: torch.Tensor
    radii: torch.Tensor
    flat_leaf_weights: object = None
    template_centers: object = None
    template_spacing: object = None
    template_lattice_centers: object = None
    body_positions: object = None


def build_soft_hierarchy(x,atom_to_group,group_to_residue,*,anchors,
                         spacing=1.5,levels=6,origin=(-32.,-32.,-32.),cpu_topology=True,certified_geometry=True,
                         radius_policy='legacy',support_prune=None):
    if spacing<=0 or levels<1:raise ValueError('Invalid grid template')
    if radius_policy not in ('legacy','singleton_exact'):raise ValueError('Unknown radius policy')
    if support_prune is not None:
        lo,hi=support_prune
        if not 0<lo<hi<1/8:raise ValueError('Support pruning requires 0 < lo < hi < 1/8')
    groups=torch.as_tensor(atom_to_group,device=x.device,dtype=torch.long)
    gr=torch.as_tensor(group_to_residue,device=x.device,dtype=torch.long)
    atom_res=gr[groups]
    nr=int(atom_res.max())+1
    atom_res_cpu=atom_res.detach().cpu().tolist()
    # One pass preserves the previous atom order without scanning all N atoms
    # once for each chemical unit (quadratic for singleton units).
    residue_atoms=[[] for _ in range(nr)]
    for i,rid in enumerate(atom_res_cpu):residue_atoms[rid].append(i)
    if not cpu_topology:residue_atoms=[torch.tensor(ids,device=x.device) for ids in residue_atoms]
    if any(len(ids)==0 for ids in residue_atoms):raise ValueError('Residues must be nonempty and contiguous')
    singleton=all(len(ids)==1 for ids in residue_atoms)
    if radius_policy=='singleton_exact' and not singleton:
        raise ValueError('singleton_exact requires one atom per chemical unit')
    counts=x.new_tensor([len(ids) for ids in residue_atoms])
    centers_res=x.new_zeros((nr,3)).index_add(0,atom_res,x)/counts[:,None]
    base,frame=body_frame(x,anchors)
    low=x.new_tensor(origin)
    coords=((centers_res-base)@frame-low)/spacing
    cell=torch.floor(coords.detach()).long()
    if bool(((cell<0)|(cell+1>=2**levels)).any()):
        raise ValueError('Soft hierarchy root domain exceeded; do not silently rebuild the root')
    frac=coords-cell.to(x.dtype);s=smoothstep5(frac)
    leaf_content={};residue_weight_sum=x.new_zeros(nr);all_weights=[];all_keys=[]
    for bits in itertools.product([0,1],repeat=3):
        bit=torch.tensor(bits,device=x.device)
        key_tensor=cell+bit
        w=torch.where(bit.bool(),s,1-s).prod(-1)
        residue_weight_sum=residue_weight_sum+w
        all_weights.append(w);all_keys.append(key_tensor)
    weight_matrix=torch.stack(all_weights)
    if support_prune is not None:
        # C2 compactification, followed by exact partition normalization.
        # One original weight is >=1/8, hence the denominator is >=1/8.
        # f(w), f'(w), f''(w) vanish when support enters at w=lo.
        compact=weight_matrix*smoothstep5((weight_matrix-lo)/(hi-lo))
        weight_matrix=compact/compact.sum(0,keepdim=True)
        residue_weight_sum=weight_matrix.sum(0)
    keys_cpu=torch.stack(all_keys).detach().cpu().tolist()
    weights_cpu=weight_matrix.detach().cpu().tolist()
    for b in range(8):
        for r in range(nr):
            # Exact support pruning, with first/second derivatives zero at entry.
            if weights_cpu[b][r]==0:continue
            key=tuple(keys_cpu[b][r])
            ids=residue_atoms[r]
            if cpu_topology:leaf_content.setdefault(key,[]).extend((i,b*nr+r) for i in ids)
            else:leaf_content.setdefault(key,[]).append((ids,weight_matrix[b,r].expand(len(ids))))
    if not torch.allclose(residue_weight_sum,torch.ones_like(residue_weight_sum),atol=2e-14,rtol=0):
        raise AssertionError('Partition of unity failed')
    dist=((x-centers_res[atom_res]).square().sum(-1)+1e-18).sqrt()
    # For singleton chemical units x-center_res is identically zero. Preserve
    # the original conservative logsumexp VALUE, with its exact zero derivative.
    if radius_policy=='singleton_exact':
        # Every atom equals its own unit center identically, including all
        # coordinate derivatives. The spatial support radius is unchanged.
        max_radius=x.new_tensor(0.)
    else:
        max_radius=(x.new_tensor(1e-9+math.log(len(x))/8) if certified_geometry and singleton
                    else torch.logsumexp(8*dist,0)/8)
    nodes=[];node_centers=[];node_radii=[];node_lattice_centers=[];leaf_weights={};active={}
    def add(key,level,atoms,children):
        scale=2**level
        body=[spacing*(value*scale+(scale-1)/2) for value in key]
        radius=math.sqrt(3)*spacing*(1+(scale-1)/2)
        idx=len(nodes)
        nodes.append(Node(tuple(atoms),tuple(children),'soft_leaf' if level==0 else 'soft_spatial',levels-level))
        node_centers.append(body);node_radii.append(radius)
        node_lattice_centers.append([2*value*scale+scale-1 for value in key])
        return idx
    gather_indices=[];leaf_ranges={}
    for key,parts in sorted(leaf_content.items()):
        if cpu_topology:
            parts.sort();ids=[i for i,w in parts];begin=len(gather_indices)
            gather_indices.extend(w for i,w in parts);k=add(key,0,ids,[])
            leaf_ranges[k]=(begin,len(gather_indices))
        else:
            ids=torch.cat([i for i,w in parts]);weights=torch.cat([w for i,w in parts])
            order=torch.argsort(ids);ids=ids[order];weights=weights[order]
            k=add(key,0,ids.tolist(),[]);leaf_weights[k]=weights
        active[key]=k
    if cpu_topology:
        # All membership/sorting decisions are integers. One gather preserves
        # the differentiable overlap weights, avoiding per-leaf CUDA syncs.
        weights=weight_matrix.flatten()[torch.tensor(gather_indices,device=x.device)]
        leaf_weights={k:weights[begin:end] for k,(begin,end) in leaf_ranges.items()}
    for level in range(1,levels+1):
        parents={}
        for key,child in active.items():
            parent=tuple(k//2 for k in key);parents.setdefault(parent,[]).append(child)
        new={}
        for key,ch in sorted(parents.items()):
            atoms=sorted({a for c in ch for a in nodes[c].atoms})
            new[key]=add(key,level,atoms,ch)
        active=new
    if len(active)!=1:raise AssertionError('Template must have one root')
    import numpy as np
    body_centers=np.asarray(node_centers,dtype=float)
    return SoftHierarchy(nodes,next(iter(active.values())),anchors,0.,True,
                         leaf_weights,base+(low+x.new_tensor(node_centers))@frame.T,max_radius+x.new_tensor(node_radii),
                         weights if cpu_topology else None,body_centers if certified_geometry else None,spacing,
                         np.asarray(node_lattice_centers,dtype=np.int64) if certified_geometry else None,
                         (x-base)@frame-low if certified_geometry else None)
