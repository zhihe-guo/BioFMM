"""Fixed chemical reductions and auditable Morton/octant spatial hierarchies."""
from __future__ import annotations
from dataclasses import dataclass
import hashlib
from functools import lru_cache
import numpy as np
import torch


def choose_anchors(x):
    """Choose once per system; these identities remain fixed along a trajectory."""
    a = np.asarray(x.detach().cpu(), dtype=float)
    i0 = 0
    i1 = int(np.argmax(((a-a[i0])**2).sum(1)))
    v = a[i1]-a[i0]
    perp = a-a[i0] - ((a-a[i0]) @ v)[:, None]*v/(v@v)
    i2 = int(np.argmax((perp**2).sum(1)))
    normal = np.cross(v, a[i2]-a[i0])
    i3 = int(np.argmax(np.abs((a-a[i0]) @ normal)))
    return (i0, i1, i2, i3)


def body_frame(x, anchors):
    """Three polar Gram-Schmidt vectors: covariant under O(3), no cross product."""
    origin = x[anchors[0]]
    basis = []
    for idx in anchors[1:]:
        v = x[idx]-origin
        for b in basis:
            v = v - (v*b).sum()*b
        norm = v.square().sum().sqrt()
        if float(norm.detach()) < 1e-7:
            raise ValueError("Fixed molecular anchor frame is degenerate")
        basis.append(v/norm)
    return origin, torch.stack(basis, -1)


@dataclass(frozen=True)
class Node:
    atoms: tuple[int, ...]
    children: tuple[int, ...]
    kind: str
    depth: int


@dataclass
class Hierarchy:
    nodes: list[Node]
    root: int
    anchors: tuple | None
    shift: float
    biological: bool

    @property
    def signature(self):
        s = repr([(n.atoms, n.children, n.kind) for n in self.nodes])
        return hashlib.sha256(s.encode()).hexdigest()[:16]

    def pair_coverage(self, blocks):
        n = max(self.nodes[self.root].atoms)+1
        counts = np.zeros((n,n), dtype=int)
        for ia, ib, *_ in blocks:
            aa, bb = self.nodes[ia].atoms, self.nodes[ib].atoms
            if ia == ib:
                for j, a in enumerate(aa):
                    for b in aa[j+1:]: counts[min(a,b),max(a,b)]+=1
            else:
                for a in aa:
                    for b in bb: counts[min(a,b),max(a,b)]+=1
        return counts


@lru_cache(maxsize=128)
def chemical_nodes(groups,residues,biological):
    """Immutable topology cache. Positions/centers/moments are NEVER cached."""
    nodes=[]
    def add(atoms,ch,kind):
        idx=len(nodes);nodes.append(Node(tuple(sorted(atoms)),tuple(ch),kind,0));return idx
    if not biological:
        units=[add([i],[],'atom') for i in range(len(groups))]
        return tuple(nodes),tuple(units)
    gg=[add([i for i,gid in enumerate(groups) if gid==g],[],'group') for g in range(len(residues))]
    units=[]
    for r in sorted(set(residues)):
        ch=[gg[g] for g,rid in enumerate(residues) if rid==r]
        units.append(add([a for c in ch for a in nodes[c].atoms],ch,'residue'))
    return tuple(nodes),tuple(units)


def build_hierarchy(x, atom_to_group, group_to_residue, *, biological=True,
                    leaf_size=2, shift=0.0, anchors=None, max_depth=10,
                    origin=None,root_width=None):
    """Discrete topology builder; all differentiable centers are recomputed later.

    Sorting/partition decisions use detached coordinates. Body-frame anchors are
    fixed identities, not reselected at every frame. This is a HARD-tree baseline.
    """
    if anchors is not None:
        o, frame = body_frame(x, anchors)
        coords = ((x-o)@frame).detach().cpu().numpy()
    else:
        coords = x.detach().cpu().numpy()
    groups = np.asarray(atom_to_group, dtype=int)
    residues = np.asarray(group_to_residue, dtype=int)
    if len(groups) != len(x) or set(groups) != set(range(len(residues))):
        raise ValueError("Group mapping must be contiguous, nonempty, and complete")
    cached,units=chemical_nodes(tuple(groups.tolist()),tuple(residues.tolist()),biological)
    nodes=list(cached);units=list(units)
    def add(atoms, children, kind, depth=0):
        idx = len(nodes)
        nodes.append(Node(tuple(sorted(atoms)), tuple(children), kind, depth))
        return idx
    centers={u:coords[list(nodes[u].atoms)].mean(0) for u in units}
    points=np.stack([centers[u] for u in units])
    if origin is not None or root_width is not None:
        if origin is None or root_width is None or root_width<=0:raise ValueError('A fixed root needs origin and positive width')
        lo=np.asarray(origin,dtype=float)+float(shift);side=float(root_width)
        if np.any(points<lo) or np.any(points>=lo+side):raise ValueError('Fixed hard hierarchy root domain exceeded')
    else:
        span=float(np.ptp(points,axis=0).max())+4
        side=2.0**np.ceil(np.log2(max(span,4.0)))
        lo=points.min(0)-2+float(shift)
        while np.any(points.max(0) >= lo+side): side*=2
    def split(us, low, width, depth):
        atoms=[a for u in us for a in nodes[u].atoms]
        if len(us)<=leaf_size or depth>=max_depth:
            return add(atoms, us, 'spatial_leaf',depth)
        mid=low+width/2
        buckets={}
        for u in us:
            bits=(centers[u]>=mid).astype(int)
            code=int(bits[0]+2*bits[1]+4*bits[2])
            buckets.setdefault(code,[]).append(u)
        ch=[]
        for code in sorted(buckets):
            bits=np.array([code&1,(code>>1)&1,(code>>2)&1])
            ch.append(split(buckets[code],low+bits*width/2,width/2,depth+1))
        return add(atoms,ch,'spatial',depth)
    root=split(units,lo,side,0)
    return Hierarchy(nodes,root,anchors,shift,biological)
