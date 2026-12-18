"""Differentiable P2M-M2M-M2L-L2L-L2P on fixed topology.

Dual-tree traversal assigns every unordered atomic pair once. The smooth MAC
mode is C2 on a fixed graph; graph-rebuild discontinuities are a separate issue.
"""
from __future__ import annotations
import itertools
import math
import numpy as np
import torch
from dataclasses import dataclass,field
from .taylor import Taylor,monomials
from .reference import smoothstep5, COULOMB


class WeightedBlocks:
    """Compact pair metadata and one differentiable vector of block weights."""
    def __init__(self,pairs,weights):self.pairs=pairs;self.weights=weights
    def __len__(self):return len(self.pairs)
    def __iter__(self):
        return ((a,b,w) for (a,b),w in zip(self.pairs,self.weights.unbind()))
    def __add__(self,other):return list(self)+list(other)


@dataclass
class PreparedGeometry:
    centers: object
    radii: object
    far: object
    near: object
    near_pairs: object = None
    translations: dict = field(default_factory=dict)
    down_matrices: dict = field(default_factory=dict)
    node_atom_data: object = None
    near_strategy: str = 'expanded_near'
    m2l_grouping: object = None
    exact_leaf_far: bool = False
    original_far_blocks: int = 0
    exact_leaf_far_blocks: int = 0
    exact_max_level: object = None
    def __iter__(self):return iter((self.centers,self.radii,self.far,self.near))


class FMM:
    def __init__(self,p=3,theta=.4,smooth_mac=False,band=(.35,.5),
                 all_near_fastpath=True,cpu_decisions=True,kernel_power=1,
                 kernel_scale=COULOMB,pair_switch=None,separation_width=.5,
                 batched_translations=True,diagnostics=False,packed_derivatives=True,
                 vectorized_decisions=True,shared_geometry=True,use_flat_weights=True,dense_complement_threshold=0,use_template_geometry=True,use_unique_m2l=True,m2l_chunk_size=0,checkpoint_m2l_chunks=False,use_lattice_m2l=False,exact_leaf_far=False,exact_max_level=None,singleton_bivariate=False):
        self.taylor=Taylor(p,kernel_power,packed_derivatives)
        self.kernel_power=kernel_power;self.kernel_scale=kernel_scale
        self.pair_switch=pair_switch;self.separation_width=separation_width
        self.batched_translations=batched_translations
        self.diagnostics=diagnostics
        if pair_switch is not None and not pair_switch[0]<pair_switch[1]:raise ValueError('Invalid switch interval')
        if separation_width<=0:raise ValueError('Positive far-handoff width required')
        self.theta=theta
        self.smooth_mac=smooth_mac
        self.band=band
        self.all_near_fastpath=all_near_fastpath
        self.cpu_decisions=cpu_decisions
        self.vectorized_decisions=vectorized_decisions
        self.shared_geometry=shared_geometry
        self.use_flat_weights=use_flat_weights
        self.dense_complement_threshold=dense_complement_threshold
        self.use_template_geometry=use_template_geometry
        self.use_unique_m2l=use_unique_m2l
        self.use_lattice_m2l=use_lattice_m2l
        self.exact_leaf_far=bool(exact_leaf_far)
        if exact_max_level is not None and (not isinstance(exact_max_level,int) or exact_max_level<0):raise ValueError('Nonnegative exact template level required')
        if exact_leaf_far and exact_max_level not in (None,0):raise ValueError('Conflicting exact level policies')
        self.exact_max_level=exact_max_level
        self.singleton_bivariate=bool(singleton_bivariate);self.singleton_chunk_size=4096;self.singleton_checkpoint=True
        if (self.exact_leaf_far or exact_max_level is not None) and not shared_geometry:raise ValueError('Exact leaf far requires shared geometry')
        self.m2l_chunk_size=m2l_chunk_size
        self.checkpoint_m2l_chunks=checkpoint_m2l_chunks
        self.far_energy_recompute=False
        self.body_frame_energy=False
        self.body_translation_cache=None
        self.fast_grouping=False
        self.grid_grouping_cache=None
        self.near_strategy="reference";self.near_pair_columns=32;self.near_checkpoint=True;self.near_matrix_bytes_limit=768*2**20
        if m2l_chunk_size<0:raise ValueError('M2L chunk size must be nonnegative')

    def _translation_components(self,tree,centers,aa,bb,shared=None):
        """Evaluate derivatives once per certified grid displacement and chart.

        Membership is discrete metadata. The representative displacement still
        carries the full molecular-frame coordinate chain; nothing is detached.
        Distinct graphs use distinct chart IDs even when body offsets match.
        """
        body=getattr(tree,'template_centers',None) if self.use_unique_m2l else None
        if body is None:return self.taylor.m2l_matrix(centers[bb]-centers[aa]),None,len(aa)
        lattice=getattr(tree,'template_lattice_centers',None) if self.use_lattice_m2l else None
        import hashlib
        request=hashlib.sha256(np.asarray([aa,bb],dtype=np.int64).tobytes()).digest()
        strategy=('lattice' if lattice is not None else 'float',request)
        cache=shared.m2l_grouping if shared is not None else None
        grouping=cache.get(strategy) if isinstance(cache,dict) else None
        if grouping is None:
            if self.fast_grouping and lattice is not None:
                from .body_grouping import BodyGrouping
                if self.grid_grouping_cache is None:self.grid_grouping_cache=BodyGrouping()
                grouping=self.grid_grouping_cache.get(tree,centers,aa,bb,request)
            else:
                a=np.asarray(aa);b=np.asarray(bb);graphs=getattr(tree,'template_graphs',np.zeros(len(centers),dtype=np.int64))
                if np.any(graphs[a]!=graphs[b]):raise AssertionError('Cross-chart M2L pair')
                grid=lattice if lattice is not None else body
                keys=np.column_stack([graphs[a],grid[b]-grid[a]])
                _,indices,inverse=np.unique(keys,axis=0,return_index=True,return_inverse=True)
                grouping=(torch.as_tensor(a[indices],device=centers.device),torch.as_tensor(b[indices],device=centers.device),torch.as_tensor(inverse,device=centers.device))
            if shared is not None:
                if shared.m2l_grouping is None:shared.m2l_grouping={}
                shared.m2l_grouping[strategy]=grouping
        a,b,inverse=grouping
        if getattr(tree,'body_coordinate_execution',False):
            delta=tree.template_lattice_centers[b.detach().cpu().numpy()]-tree.template_lattice_centers[a.detach().cpu().numpy()]
            matrix=self._body_constants('m2l',delta,tree,centers)
        else:matrix=self.taylor.m2l_matrix(centers[b]-centers[a])
        return matrix,inverse,len(a)

    def _body_constants(self,kind,offsets,tree,like):
        from .body_translations import ConstantTranslations
        if self.body_translation_cache is None:self.body_translation_cache=ConstantTranslations()
        return self.body_translation_cache.get(self.taylor,kind,offsets,tree.template_spacing,like)

    def _translation_matrix(self,tree,centers,aa,bb,shared=None):
        matrix,inverse,count=self._translation_components(tree,centers,aa,bb,shared)
        return matrix if inverse is None else matrix[inverse],count

    def _stream_translations(self,tree,centers,aa,bb,ww,mm,shared,gate,transport):
        """Tile matrix application with optional per-tile recomputation.

        Explicit workspace is tiled; saved higher-order graphs and global
        geometry still have separate memory costs that must be measured.
        """
        body=getattr(tree,'template_centers',None) if self.use_unique_m2l else None
        if body is not None:matrix,inverse,count=self._translation_components(tree,centers,aa,bb,shared)
        else:matrix=None;inverse=None;count=len(aa)
        a=torch.as_tensor(aa,device=centers.device);b=torch.as_tensor(bb,device=centers.device);local=torch.zeros_like(mm)
        if self.checkpoint_m2l_chunks and (gate is not None or transport is not None):raise NotImplementedError('Chunk checkpoint pilot supports passive analytic kernels')
        def contraction(base,moments,sources,mapping,weights,delta):
            km=base[mapping] if base is not None else self.taylor.m2l_matrix(delta)
            values=torch.einsum('kab,kad->kbd',km,moments[sources])
            if gate is not None:values=values*gate(delta.square().sum(-1).sqrt())[:,None,:]
            if transport is not None:values=transport(values,delta)
            return values*weights[:,None,None]
        for start in range(0,len(aa),self.m2l_chunk_size):
            stop=start+self.m2l_chunk_size;i=a[start:stop];j=b[start:stop]
            delta=centers[j]-centers[i] if matrix is None or gate is not None or transport is not None else None
            mapping=inverse[start:stop] if inverse is not None else None
            args=(matrix,mm,i,mapping,ww[start:stop],delta)
            if self.checkpoint_m2l_chunks:
                from torch.utils.checkpoint import checkpoint,set_checkpoint_early_stop
                with set_checkpoint_early_stop(True):ll=checkpoint(contraction,*args,use_reentrant=False,preserve_rng_state=False)
            else:ll=contraction(*args)
            local=local.index_add(0,j,ll)
        return local,count

    def _distance(self,tree,centers,a,b):
        body=getattr(tree,'template_centers',None) if self.use_template_geometry else None
        if body is not None:
            # Centers differ by a fixed body-grid vector transformed by an
            # orthonormal molecular frame. Its norm is coordinate-independent.
            delta=body[np.asarray(b)]-body[np.asarray(a)]
            return centers.new_tensor(np.sqrt((delta*delta).sum(-1)+1e-24))
        aa=torch.as_tensor(a,device=centers.device,dtype=torch.long);bb=torch.as_tensor(b,device=centers.device,dtype=torch.long)
        return ((centers[bb]-centers[aa]).square().sum(-1)+1e-24).sqrt()

    def pair_kernel(self,r):
        value=r.pow(-self.kernel_power)
        if self.pair_switch is not None:
            lo,hi=self.pair_switch;value=value*smoothstep5((r-lo)/(hi-lo))
        return value

    def _far_envelope(self,centers,radii,a,b,dist=None):
        if self.pair_switch is None:return centers.sum()*0+1
        if dist is None:dist=((centers[b]-centers[a]).square().sum()+1e-24).sqrt()
        gap=dist-radii[a]-radii[b]
        return smoothstep5((gap-self.pair_switch[1])/self.separation_width)

    def geometry(self,x,tree):
        if hasattr(tree,'leaf_weights'):
            return tree.centers,tree.radii
        centers=[]; radii=[]
        for node in tree.nodes:
            xx=x[list(node.atoms)]
            c=xx.mean(0)
            dist=((xx-c).square().sum(-1)+1e-18).sqrt()
            # Smooth conservative bound, including singleton nodes.
            radius=torch.logsumexp(8*dist,0)/8
            centers.append(c);radii.append(radius)
        return torch.stack(centers),torch.stack(radii)

    def _interactions_reference(self,tree,centers,radii):
        far=[];near=[]
        def visit(a,b,weight):
            na,nb=tree.nodes[a],tree.nodes[b]
            if a==b:
                if not na.children:
                    if len(na.atoms)>1:near.append((a,b,weight))
                else:
                    for c in na.children:visit(c,c,weight)
                    for c,d in itertools.combinations(na.children,2):visit(c,d,weight)
                return
            delta=centers[b]-centers[a]
            dist=(delta.square().sum()+1e-24).sqrt()
            eta=(radii[a]+radii[b])/dist
            if self.smooth_mac:
                accept=1-smoothstep5((eta-self.band[0])/(self.band[1]-self.band[0]))
                av=float(accept.detach())
            else:
                av=float(eta.detach())<self.theta
                accept=eta*0+float(av)
            accept=accept*self._far_envelope(centers,radii,a,b,dist)
            av=float(accept.detach())
            if av>0:far.append((a,b,weight*accept))
            if av>=1:return
            remaining=weight*(1-accept)
            if not na.children and not nb.children:
                near.append((a,b,remaining));return
            split_a=bool(na.children) and (not nb.children or
                       float(radii[a].detach())>=float(radii[b].detach()))
            if split_a:
                for c in na.children:visit(c,b,remaining)
            else:
                for c in nb.children:visit(a,c,remaining)
        visit(tree.root,tree.root,centers.sum()*0+1)
        return far,near

    def interactions(self,tree,centers,radii):
        if not self.cpu_decisions:
            return self._interactions_reference(tree,centers,radii)
        if self.vectorized_decisions:return self._interactions_vectorized(tree,centers,radii)
        # Copy detached metadata once, rather than synchronizing CUDA at every
        # visit. Only discrete decisions use these values. Transition weights
        # still use the original differentiable centers and radii.
        template=getattr(tree,'template_centers',None) if self.use_template_geometry else None
        cc=template.tolist() if template is not None else centers.detach().cpu().tolist();rr=radii.detach().cpu().tolist()
        pairs=[];parents=[];classes=[];layers={};far_pairs=[];far_ids=[];near_pairs=[];near_ids=[]
        def visit(a,b,parent=-1,depth=0):
            na,nb=tree.nodes[a],tree.nodes[b]
            if a==b:
                if not na.children:
                    if len(na.atoms)>1:near_pairs.append((a,b));near_ids.append(parent)
                else:
                    for c in na.children:visit(c,c,parent,depth)
                    for c,d in itertools.combinations(na.children,2):visit(c,d,parent,depth)
                return
            dist=math.sqrt(sum((v-u)**2 for u,v in zip(cc[a],cc[b]))+1e-24)
            eta_value=(rr[a]+rr[b])/dist
            if self.smooth_mac:
                if eta_value<=self.band[0]:accepted=1
                elif eta_value>=self.band[1]:accepted=0
                else:accepted=.5  # identifies a transition; never used as its weight
            else:accepted=int(eta_value<self.theta)
            gap=dist-rr[a]-rr[b]
            if self.pair_switch is not None:
                if gap<=self.pair_switch[1]:accepted=0
                elif gap<self.pair_switch[1]+self.separation_width and accepted:accepted=.5
            k=len(pairs);pairs.append((a,b));parents.append(parent);classes.append(accepted)
            layers.setdefault(depth,[]).append(k)
            if accepted:
                far_pairs.append((a,b));far_ids.append(k)
                if accepted==1:return
            if not na.children and not nb.children:
                near_pairs.append((a,b));near_ids.append(k);return
            split_a=bool(na.children) and (not nb.children or rr[a]>=rr[b])
            if split_a:
                for c in na.children:visit(c,b,k,depth+1)
            else:
                for c in nb.children:visit(a,c,k,depth+1)
        visit(tree.root,tree.root)
        tensor=lambda value:torch.as_tensor(value,device=centers.device,dtype=torch.long)
        parent_tensor=tensor(parents);accept=centers.new_tensor(classes)
        transition=[k for k,v in enumerate(classes) if v==.5]
        if transition:
            ids=tensor(transition);ab=tensor([pairs[k] for k in transition]);aa,bb=ab.unbind(-1)
            dist=self._distance(tree,centers,[pairs[k][0] for k in transition],[pairs[k][1] for k in transition])
            eta=(radii[aa]+radii[bb])/dist
            value=1-smoothstep5((eta-self.band[0])/(self.band[1]-self.band[0])) if self.smooth_mac else torch.ones_like(dist)
            if self.pair_switch is not None:
                gap=dist-radii[aa]-radii[bb]
                value=value*smoothstep5((gap-self.pair_switch[1])/self.separation_width)
            accept=accept.index_copy(0,ids,value)
        remaining=centers.new_zeros(len(pairs));one=centers.new_ones(1) if self.use_template_geometry else (centers.sum()*0+1).reshape(1)
        for depth,items in sorted(layers.items()):
            ids=tensor(items);incoming=torch.cat([one,remaining])[parent_tensor[ids]+1]
            remaining=remaining.index_copy(0,ids,incoming*(1-accept[ids]))
        padded=torch.cat([one,remaining]);fi=tensor(far_ids)
        fw=padded[parent_tensor[fi]+1]*accept[fi]
        nw=padded[tensor(near_ids)+1]
        return WeightedBlocks(far_pairs,fw),WeightedBlocks(near_pairs,nw)

    def _interactions_vectorized(self,tree,centers,radii):
        """Sparse breadth-first dual-tree decisions; differentiable weights stay on device."""
        template=getattr(tree,'template_centers',None) if self.use_template_geometry else None
        cc=template if template is not None else centers.detach().cpu().numpy();rr=radii.detach().cpu().numpy();nodes=tree.nodes
        lengths=np.asarray([len(n.children) for n in nodes],dtype=np.int64)
        offsets=np.concatenate(([0],np.cumsum(lengths)))
        children=np.asarray([c for n in nodes for c in n.children],dtype=np.int64)
        diagonal=[tree.root];initial=[];diagonal_near=[]
        while diagonal:
            k=diagonal.pop();node=nodes[k]
            if node.children:
                diagonal.extend(node.children);initial.extend(itertools.combinations(node.children,2))
            elif len(node.atoms)>1:diagonal_near.append((k,k))
        aa=np.asarray([p[0] for p in initial],dtype=np.int64);bb=np.asarray([p[1] for p in initial],dtype=np.int64)
        parent=np.full(len(aa),-1,dtype=np.int64);fronts=[];all_a=[];all_b=[];all_parent=[];all_class=[];count=0
        far_ids=[];near_ids=[]
        while len(aa):
            n=len(aa);ids=np.arange(count,count+n,dtype=np.int64);count+=n
            delta=cc[bb]-cc[aa];dist=np.sqrt((delta*delta).sum(-1)+1e-24);eta=(rr[aa]+rr[bb])/dist
            if self.smooth_mac:accepted=np.where(eta<=self.band[0],1.,np.where(eta>=self.band[1],0.,.5))
            else:accepted=(eta<self.theta).astype(float)
            if self.pair_switch is not None:
                gap=dist-rr[aa]-rr[bb]
                accepted=np.where(gap<=self.pair_switch[1],0.,np.where((gap<self.pair_switch[1]+self.separation_width)&(accepted>0),.5,accepted))
            all_a.append(aa);all_b.append(bb);all_parent.append(parent);all_class.append(accepted);fronts.append(ids)
            far_ids.extend(ids[accepted>0].tolist())
            leaf=(lengths[aa]==0)&(lengths[bb]==0)
            near_ids.extend(ids[(accepted<1)&leaf].tolist())
            keep=(accepted<1)&(~leaf);pa=aa[keep];pb=bb[keep];pid=ids[keep]
            split_a=(lengths[pa]>0)&((lengths[pb]==0)|(rr[pa]>=rr[pb]));split=np.where(split_a,pa,pb)
            sizes=lengths[split];ends=np.cumsum(sizes);starts=ends-sizes
            repeat=np.repeat(np.arange(len(split)),sizes)
            local=np.arange(int(ends[-1]) if len(ends) else 0)-np.repeat(starts,sizes)
            child=children[offsets[split[repeat]]+local]
            aa=np.where(split_a[repeat],child,pa[repeat]);bb=np.where(split_a[repeat],pb[repeat],child);parent=pid[repeat]
        a=np.concatenate(all_a) if all_a else np.empty(0,dtype=np.int64)
        b=np.concatenate(all_b) if all_b else np.empty(0,dtype=np.int64)
        pp=np.concatenate(all_parent) if all_parent else np.empty(0,dtype=np.int64)
        classes=np.concatenate(all_class) if all_class else np.empty(0)
        tensor=lambda v:torch.as_tensor(v,device=centers.device,dtype=torch.long)
        parent_tensor=tensor(pp);accept=centers.new_tensor(classes)
        transition=np.flatnonzero(classes==.5)
        if len(transition):
            ids=tensor(transition);ia=tensor(a[transition]);ib=tensor(b[transition])
            dist=self._distance(tree,centers,a[transition],b[transition]);eta=(radii[ia]+radii[ib])/dist
            value=1-smoothstep5((eta-self.band[0])/(self.band[1]-self.band[0])) if self.smooth_mac else torch.ones_like(dist)
            if self.pair_switch is not None:value=value*smoothstep5((dist-radii[ia]-radii[ib]-self.pair_switch[1])/self.separation_width)
            accept=accept.index_copy(0,ids,value)
        remaining=centers.new_zeros(len(a));one=centers.new_ones(1) if self.use_template_geometry else (centers.sum()*0+1).reshape(1)
        for layer in fronts:
            ids=tensor(layer);incoming=torch.cat([one,remaining])[parent_tensor[ids]+1]
            remaining=remaining.index_copy(0,ids,incoming*(1-accept[ids]))
        padded=torch.cat([one,remaining]);fi=tensor(far_ids);ni=tensor(near_ids)
        fw=padded[parent_tensor[fi]+1]*accept[fi]
        nw=torch.cat([one.expand(len(diagonal_near)),padded[ni+1]])
        far_pairs=list(zip(a[far_ids].tolist(),b[far_ids].tolist()))
        near_pairs=diagonal_near+list(zip(a[near_ids].tolist(),b[near_ids].tolist()))
        return WeightedBlocks(far_pairs,fw),WeightedBlocks(near_pairs,nw)

    def _exact_policy(self):
        return self.exact_max_level if self.exact_max_level is not None else (0 if self.exact_leaf_far else None)

    def prepare(self,x,tree):
        centers,radii=self.geometry(x,tree)
        far,near=self.interactions(tree,centers,radii)
        original=len(far);micro=0
        policy=self._exact_policy()
        if policy is not None:
            from .micro_far import exact_leaf_partition
            far,near,micro=exact_leaf_partition(tree,far,near,x,policy)
        return PreparedGeometry(centers,radii,far,near,exact_leaf_far=policy is not None,exact_max_level=policy,
                   original_far_blocks=original,exact_leaf_far_blocks=micro) if self.shared_geometry else (centers,radii,far,near)

    def energy_bilinears(self,x,q,tree,prepared=None):
        """Passive 0/1/2 source energy directly from mutual block moments.

        This is the same rectangular Taylor energy as q dot field /2.
        The target moment is multiplied by beta! because M2L's target
        coefficient already contains 1/beta!. No L2L or local field is needed.
        """
        if self._exact_policy() not in (None,0) and self.near_strategy not in ('sparse_leaf','complement_chunked'):
            raise NotImplementedError('Internal exact levels require sparse_leaf or complement_chunked energy execution')
        if q.shape!=(len(x),9):raise ValueError('Energy-only path requires passive0/1/2 sources')
        from .taylor import multi_factorial
        data=self.prepare(x,tree) if prepared is None else prepared
        centers,radii,far,near=data;shared=data if isinstance(data,PreparedGeometry) else None
        if getattr(data,'exact_max_level',None)!=self._exact_policy():
            raise ValueError('Prepared geometry has a different exact-leaf policy')
        near_far=far
        energy=q.sum()*0+q.new_zeros(3);unique=0
        def groups(v):return torch.stack([v[...,0],v[...,1:4].sum(-1),v[...,4:9].sum(-1)],-1)
        singleton_meta={}
        if self.singleton_bivariate and far:
            from .bivariate_far import singleton_energy
            value,far,singleton_meta=singleton_energy(self,x,q,tree,centers,far,shared)
            energy=energy+value
        if far:
            if not self.batched_translations:raise NotImplementedError('Energy-only path uses batched upward translations')
            xx,view,inner=x,tree,shared
            if self.body_frame_energy:
                from .body_translations import body_geometry
                xx,view,inner=body_geometry(x,tree,shared)
            cc=view.centers if self.body_frame_energy else centers
            mm,_,_=self._upward_batched(xx,q,view,cc,inner)
            aa=[a for a,b in far.pairs];bb=[b for a,b in far.pairs];ww=far.weights
            matrix,inverse,unique=self._translation_components(view,cc,aa,bb,inner)
            a=torch.tensor(aa,device=x.device);b=torch.tensor(bb,device=x.device)
            factorial=x.new_tensor([multi_factorial(alpha) for alpha in self.taylor.aa])
            def contraction(base,moments,source,target,mapping,weight,fac):
                km=base[mapping] if mapping is not None else base
                per_channel=torch.einsum('kad,kab,kbd->kd',moments[source],km,moments[target]*fac[None,:,None])
                return (groups(per_channel)*weight[:,None]).sum(0)
            step=self.m2l_chunk_size or max(1,len(aa))
            if self.far_energy_recompute:
                from .far_energy import mutual_energy
                energy=energy+mutual_energy(mm,mm*factorial[None,:,None],matrix,ww,a,b,inverse,step)
            for start in (range(0,len(aa),step) if not self.far_energy_recompute else []):
                end=start+step;mapping=inverse[start:end] if inverse is not None else None
                base=matrix if inverse is not None else matrix[start:end]
                args=(base,mm,a[start:end],b[start:end],mapping,ww[start:end],factorial)
                if self.checkpoint_m2l_chunks:
                    from torch.utils.checkpoint import checkpoint,set_checkpoint_early_stop
                    with set_checkpoint_early_stop(True):value=checkpoint(contraction,*args,use_reentrant=False,preserve_rng_state=False)
                else:value=contraction(*args)
                energy=energy+value
        if self.near_strategy!='reference' and (near_far or self.near_strategy=='sparse_leaf'):
            from .near_field import near_energy
            near_value,meta=near_energy(self,x,q,tree,near_far,near,shared)
            meta.update(body_frame_energy=self.body_frame_energy)
            meta.update(exact_leaf_far=self._exact_policy() is not None,exact_max_level=self._exact_policy(),original_far_blocks=getattr(data,'original_far_blocks',len(near_far)),
                        exact_leaf_far_blocks=getattr(data,'exact_leaf_far_blocks',0),**singleton_meta)
            if self.body_translation_cache is not None:meta.update(self.body_translation_cache.statistics())
            if self.grid_grouping_cache is not None:meta.update(self.grid_grouping_cache.statistics())
            stats={'nodes':len(tree.nodes),'far_blocks':len(far),'near_blocks':len(near),'tree_id':tree.signature,
                   'all_near_fastpath':False,'energy_only':True,'far_energy_recompute':self.far_energy_recompute,'mutual_M2L_blocks':len(far),'unique_m2l_displacements':unique,
                   'm2l_chunk_size':self.m2l_chunk_size,'checkpoint_m2l_chunks':self.checkpoint_m2l_chunks,**meta}
            return (energy+near_value)*self.kernel_scale,stats
        if not near_far and self.all_near_fastpath:
            i,j=torch.triu_indices(len(x),len(x),1,device=x.device);weights=x.new_ones(len(i));expanded=0;strategy='all_near_identity'
        elif shared is not None and shared.near_pairs is not None:
            i,j,weights,expanded=shared.near_pairs;strategy=shared.near_strategy
        else:
            if near_far and self.dense_complement_threshold and len(x)<=self.dense_complement_threshold:
                i,j,weights,expanded=self._near_complement(x,tree,near_far,shared);strategy='one_minus_far_cover'
            else:i,j,weights,expanded=self._near_pairs(x,tree,near);strategy='expanded_near'
            if shared is not None:shared.near_pairs=(i,j,weights,expanded);shared.near_strategy=strategy
        if len(i):energy=energy+(groups(q[i]*q[j])*(weights*self.pair_kernel((x[i]-x[j]).norm(dim=-1)))[:,None]).sum(0)
        stats={'nodes':len(tree.nodes),'far_blocks':len(far),'near_blocks':len(near),'direct_pairs':len(i),'expanded_near_pairs':expanded,'tree_id':tree.signature,
               'all_near_fastpath':not far and self.all_near_fastpath,'energy_only':True,'far_energy_recompute':self.far_energy_recompute,'mutual_M2L_blocks':len(far),'unique_m2l_displacements':unique,
               'm2l_chunk_size':self.m2l_chunk_size,'checkpoint_m2l_chunks':self.checkpoint_m2l_chunks,'near_weight_construction':strategy}
        return energy*self.kernel_scale,stats

    def prepare_forest(self,x,trees,ptr):
        """Independent traversals, pooled translations and point kernels without cross-graph pairs."""
        if self._exact_policy() is not None or self.singleton_bivariate:raise NotImplementedError('Specialized energy pilot supports a single soft chart')
        from types import SimpleNamespace
        from .hierarchy import Node
        nodes=[];centers=[];radii=[];fp=[];npairs=[];fw=[];nw=[];leaf_weights={};flat=[]
        soft=all(hasattr(t,'leaf_weights') for t in trees)
        if not soft and any(hasattr(t,'leaf_weights') for t in trees):raise ValueError('Mixed tree types in one forest')
        for k,tree in enumerate(trees):
            offset=len(nodes);atom_offset=ptr[k];cc,rr,far,near=self.prepare(x[ptr[k]:ptr[k+1]],tree)
            centers.append(cc);radii.append(rr)
            for node in tree.nodes:nodes.append(Node(tuple(i+atom_offset for i in node.atoms),tuple(c+offset for c in node.children),node.kind,node.depth))
            for pairs,weights,blocks in [(fp,fw,far),(npairs,nw,near)]:
                pairs.extend((a+offset,b+offset) for a,b in blocks.pairs);weights.append(blocks.weights)
            if soft:
                for node,w in tree.leaf_weights.items():leaf_weights[node+offset]=w
                weights=getattr(tree,'flat_leaf_weights',None)
                flat.append(weights if weights is not None else torch.cat(list(tree.leaf_weights.values())))
        forest=SimpleNamespace(nodes=nodes,root=-1,signature='forest_'+str(tuple(t.signature for t in trees)),ptr=ptr)
        if soft:forest.leaf_weights=leaf_weights;forest.flat_leaf_weights=torch.cat(flat)
        if soft and all(getattr(t,'template_centers',None) is not None for t in trees):
            forest.template_centers=np.concatenate([t.template_centers for t in trees])
            forest.template_graphs=np.concatenate([np.full(len(t.nodes),k,dtype=np.int64) for k,t in enumerate(trees)])
            if all(getattr(t,'template_lattice_centers',None) is not None for t in trees):
                forest.template_lattice_centers=np.concatenate([t.template_lattice_centers for t in trees])
        prepared=PreparedGeometry(torch.cat(centers),torch.cat(radii),WeightedBlocks(fp,torch.cat(fw)),WeightedBlocks(npairs,torch.cat(nw)))
        return forest,prepared

    def evaluate(self,x,q,tree,gate=None,return_stats=False,return_field=False,transport=None,prepared=None):
        if self._exact_policy() not in (None,0) or getattr(prepared,'exact_max_level',None) not in (None,0):
            raise NotImplementedError('Internal exact levels support energy_bilinears, not field execution')
        if q.ndim==1:q=q[:,None]
        interaction_data=self.prepare(x,tree) if prepared is None else prepared
        centers,radii,far,near=interaction_data
        if not self.all_near_fastpath or far:
            return self._evaluate_general(x,q,tree,gate,return_stats,return_field,transport,
                                          interaction_data)
        # No far block: the complete unordered pair cover has unit weight.
        # In an overlap hierarchy sum_s w_is = 1, so summing all source/target
        # copies gives one interaction per physical pair. This is an exact
        # identity on the declared hierarchy domain, including two derivatives.
        ii,jj=torch.triu_indices(len(x),len(x),1,device=x.device)
        field=torch.zeros_like(q)
        if len(ii):
            delta=x[ii]-x[jj];distance=delta.square().sum(-1).sqrt()
            gg=gate(distance) if gate is not None else torch.ones_like(q[ii])
            source_j=gg*q[jj];source_i=gg*q[ii]
            if transport is not None:
                source_j=transport(source_j[:,None,:],delta)[:,0,:]
                source_i=transport(source_i[:,None,:],-delta)[:,0,:]
            kernel=self.pair_kernel(distance)
            field=field.index_add(0,ii,source_j*kernel[:,None]).index_add(0,jj,source_i*kernel[:,None])
        result=self.kernel_scale*field if return_field else .5*self.kernel_scale*(q*field).sum()
        if return_stats:
            return result,{'nodes':len(tree.nodes),'far_blocks':0,'near_blocks':len(near),
                           'direct_pairs':len(ii),'tree_id':tree.signature,'all_near_fastpath':True}
        return result

    def _evaluate_general(self,x,q,tree,gate=None,return_stats=False,return_field=False,transport=None,
                          interaction_data=None):
        if self._exact_policy() not in (None,0) or getattr(interaction_data,'exact_max_level',None) not in (None,0):
            raise NotImplementedError('Internal exact levels support energy_bilinears, not field execution')
        if q.ndim==1:q=q[:,None]
        t=self.taylor;nodes=tree.nodes
        if interaction_data is None:
            centers,radii=self.geometry(x,tree)
            far,near=self.interactions(tree,centers,radii)
        else:centers,radii,far,near=interaction_data
        shared=interaction_data if isinstance(interaction_data,PreparedGeometry) else None
        if self.batched_translations:
            mm,leaf_edges,levels=self._upward_batched(x,q,tree,centers,shared)
        else:
            mm=self._upward_reference(x,q,tree,centers)
        local=torch.zeros_like(mm)
        unique_m2l=0
        if far:
            if isinstance(far,WeightedBlocks):
                aa=[a for a,b in far.pairs]+[b for a,b in far.pairs]
                bb=[b for a,b in far.pairs]+[a for a,b in far.pairs]
                ww=torch.cat([far.weights,far.weights])
            else:
                aa=[a for a,b,w in far]+[b for a,b,w in far]
                bb=[b for a,b,w in far]+[a for a,b,w in far]
                ww=torch.stack([w for a,b,w in far]*2)
            if self.m2l_chunk_size:
                local,unique_m2l=self._stream_translations(tree,centers,aa,bb,ww,mm,shared,gate,transport)
            else:
                delta=centers[bb]-centers[aa] if gate is not None or transport is not None else None
                km,unique_m2l=self._translation_matrix(tree,centers,aa,bb,shared)
                ll=torch.einsum('kab,kad->kbd',km,mm[aa])
                if gate is not None:ll=ll*gate(delta.square().sum(-1).sqrt())[:,None,:]
                if transport is not None:ll=transport(ll,delta)
                local=local.index_add(0,torch.tensor(bb,device=x.device),ll*ww[:,None,None])
        if self.batched_translations:
            for level,(parents,children) in enumerate(reversed(levels)):
                delta=centers[children]-centers[parents]
                key=(t.p,level)
                matrix=shared.down_matrices.get(key) if shared is not None else None
                if matrix is None:
                    matrix=t.l2l_matrix(delta)
                    if shared is not None:shared.down_matrices[key]=matrix
                addition=torch.bmm(matrix,local[parents])
                local=local.index_add(0,children,addition)
            leaves,atoms,weights=leaf_edges
            basis=monomials(x[atoms]-centers[leaves],t.p)
            values=torch.einsum('ea,ead->ed',basis,local[leaves])*weights[:,None]
            field=torch.zeros_like(q).index_add(0,atoms,values)
        else:
            field=self._downward_reference(x,q,tree,centers,local)
        far_field=field
        if shared is not None and shared.near_pairs is not None:near_data=shared.near_pairs
        else:
            sizes=np.diff(getattr(tree,'ptr',[0,len(x)]))
            if far and self.dense_complement_threshold and max(sizes)<=self.dense_complement_threshold:
                near_data=self._near_complement(x,tree,far,shared)
                if shared is not None:shared.near_strategy='one_minus_far_cover'
            else:near_data=self._near_pairs(x,tree,near)
            if shared is not None:shared.near_pairs=near_data
        ii,jj,pair_weights,expanded_pairs=near_data
        if len(ii):
            rr=(x[ii]-x[jj]).square().sum(-1).sqrt()
            scale=pair_weights*self.pair_kernel(rr)
            gg=gate(rr) if gate is not None else torch.ones_like(q[ii])
            source_j=gg*q[jj];source_i=gg*q[ii]
            if transport is not None:
                source_j=transport(source_j[:,None,:],x[ii]-x[jj])[:,0,:]
                source_i=transport(source_i[:,None,:],x[jj]-x[ii])[:,0,:]
            field=field.index_add(0,ii,scale[:,None]*source_j).index_add(0,jj,scale[:,None]*source_i)
        result=self.kernel_scale*field if return_field else .5*self.kernel_scale*(q*field).sum()
        if return_stats:
            stats={'nodes':len(nodes),'far_blocks':len(far),'near_blocks':len(near),
                           'direct_pairs':len(ii),'expanded_near_pairs':expanded_pairs,
                           'tree_id':tree.signature,'all_near_fastpath':False,
                           'directed_m2l_blocks':2*len(far),'unique_m2l_displacements':unique_m2l,'m2l_chunk_size':self.m2l_chunk_size,'checkpoint_m2l_chunks':self.checkpoint_m2l_chunks}
            if shared is not None and shared.near_strategy=='one_minus_far_cover':
                stats.update(near_weight_construction=shared.near_strategy,expanded_far_pairs=expanded_pairs,expanded_near_pairs=0)
            if self.diagnostics:
                stats.update(far_field_l2=float(far_field.detach().norm()*abs(self.kernel_scale)),
                             near_field_l2=float((field-far_field).detach().norm()*abs(self.kernel_scale)),
                             total_field_l2=float(field.detach().norm()*abs(self.kernel_scale)))
            return result,stats
        return result

    def _upward_reference(self,x,q,tree,centers):
        t=self.taylor;nodes=tree.nodes;moments=[]
        for k,node in enumerate(nodes):
            if (not hasattr(tree,'leaf_weights')) and len(node.children)==1 and nodes[node.children[0]].atoms==node.atoms:
                m=moments[node.children[0]]
            elif node.children:
                m=sum(t.m2m(moments[c],centers[c]-centers[k]) for c in node.children)
            else:
                qq=q[list(node.atoms)]
                if hasattr(tree,'leaf_weights'):qq=qq*tree.leaf_weights[k][:,None]
                m=t.p2m(x[list(node.atoms)],qq,centers[k])
            moments.append(m)
        return torch.stack(moments)

    def _downward_reference(self,x,q,tree,centers,local):
        t=self.taylor;nodes=tree.nodes
        locals_list=list(local.unbind(0))
        # Parents appear after children; downward order is reverse construction.
        for k in range(len(nodes)-1,-1,-1):
            for c in nodes[k].children:
                addition=locals_list[k] if (not hasattr(tree,'leaf_weights')) and nodes[c].atoms==nodes[k].atoms else t.l2l(locals_list[k],centers[c]-centers[k])
                locals_list[c]=locals_list[c]+addition
        field=torch.zeros_like(q)
        for k,node in enumerate(nodes):
            if not node.children:
                ids=torch.tensor(node.atoms,device=x.device)
                values=t.l2p(locals_list[k],x[ids],centers[k])
                if hasattr(tree,'leaf_weights'):values=values*tree.leaf_weights[k][:,None]
                field=field.index_add(0,ids,values)
        return field

    def _upward_batched(self,x,q,tree,centers,shared=None):
        key=(self.taylor.p,self.use_flat_weights)
        if shared is not None and key in shared.translations:
            leaf,atom,weight,basis,transforms=shared.translations[key]
        else:
            leaf,atom,weight,basis,transforms=self._upward_geometry(x,tree,centers)
            if shared is not None:shared.translations[key]=(leaf,atom,weight,basis,transforms)
        t=self.taylor
        moments=x.new_zeros((len(tree.nodes),len(t.aa),q.shape[1])).index_add(0,leaf,basis[:,:,None]*(weight[:,None]*q[atom])[:,None,:])
        levels=[]
        for parents,children,matrix in transforms:
            moments=moments.index_add(0,parents,torch.bmm(matrix,moments[children]));levels.append((parents,children))
        return moments,(leaf,atom,weight),levels

    def _upward_geometry(self,x,tree,centers):
        t=self.taylor;nodes=tree.nodes
        leaves=[];atoms=[];weights=[];depth=[0]*len(nodes);edges={}
        for k,node in enumerate(nodes):
            if not node.children:
                leaves.extend([k]*len(node.atoms));atoms.extend(node.atoms)
                weights.append(tree.leaf_weights[k] if hasattr(tree,'leaf_weights') else x.new_ones(len(node.atoms)))
            else:
                depth[k]=1+max(depth[c] for c in node.children)
                edge=edges.setdefault(depth[k],([],[]))
                for c in node.children:edge[0].append(k);edge[1].append(c)
        leaf=torch.tensor(leaves,device=x.device);atom=torch.tensor(atoms,device=x.device)
        weight=tree.flat_leaf_weights if self.use_flat_weights and getattr(tree,'flat_leaf_weights',None) is not None else torch.cat(weights)
        basis=monomials(x[atom]-centers[leaf],t.p,divided=True)
        levels=[]
        for height,(pp,cc) in sorted(edges.items()):
            parents=torch.tensor(pp,device=x.device);children=torch.tensor(cc,device=x.device)
            matrix=(self._body_constants('m2m',tree.template_lattice_centers[cc]-tree.template_lattice_centers[pp],tree,centers)
                    if getattr(tree,'body_coordinate_execution',False) else t.m2m_matrix(centers[children]-centers[parents]))
            levels.append((parents,children,matrix))
        return leaf,atom,weight,basis,levels

    def _near_pairs(self,x,tree,near):
        # Build discrete indices on the CPU, then gather all differentiable
        # overlap/traversal weights together. Coalesce duplicate physical pairs
        # before applying the source network or analytical point kernel.
        blocks=near.pairs if isinstance(near,WeightedBlocks) else [(a,b) for a,b,w in near]
        empty=torch.empty(0,device=x.device,dtype=torch.long)
        if not blocks:return empty,empty,x.new_empty(0),0
        nodes=tree.nodes;soft=hasattr(tree,'leaf_weights')
        offsets=np.zeros(len(nodes),dtype=np.int64);sizes=np.zeros_like(offsets);atoms=[];weight_list=[]
        count=0
        for k,node in enumerate(nodes):
            if node.children:continue
            offsets[k]=count;sizes[k]=len(node.atoms);count+=len(node.atoms);atoms.extend(node.atoms)
            if soft:weight_list.append(tree.leaf_weights[k])
        ab=np.asarray(blocks,dtype=np.int64);aa,bb=ab.T
        counts=sizes[aa]*sizes[bb];ends=np.cumsum(counts);starts=ends-counts
        ids=np.repeat(np.arange(len(blocks)),counts)
        local=np.arange(int(ends[-1]))-np.repeat(starts,counts)
        ai=offsets[aa[ids]]+local//sizes[bb[ids]];bi=offsets[bb[ids]]+local%sizes[bb[ids]]
        flat=np.asarray(atoms);ii=flat[ai];jj=flat[bi]
        valid=(ii!=jj)&((aa[ids]!=bb[ids])|(ai<bi))
        ii=ii[valid];jj=jj[valid];ids=ids[valid];ai=ai[valid];bi=bi[valid]
        codes=np.minimum(ii,jj)*len(x)+np.maximum(ii,jj);unique,inverse=np.unique(codes,return_inverse=True)
        tensor=lambda value:torch.as_tensor(value,device=x.device,dtype=torch.long)
        block_weights=near.weights if isinstance(near,WeightedBlocks) else torch.stack([w for a,b,w in near])
        weights=block_weights[tensor(ids)]
        if soft:
            leaf_weights=tree.flat_leaf_weights if self.use_flat_weights and getattr(tree,'flat_leaf_weights',None) is not None else torch.cat(weight_list)
            weights=weights*leaf_weights[tensor(ai)]*leaf_weights[tensor(bi)]
        coalesced=x.new_zeros(len(unique)).index_add(0,tensor(inverse),weights)
        return tensor(unique//len(x)),tensor(unique%len(x)),coalesced,len(codes)

    def _near_complement(self,x,tree,far,shared):
        """Small-graph exact identity Omega_near=1-Omega_far; not an O(N) path."""
        nodes=tree.nodes;soft=hasattr(tree,'leaf_weights');sizes=np.asarray([len(n.atoms) for n in nodes],dtype=np.int64)
        offsets=np.concatenate(([0],np.cumsum(sizes)));atoms=np.asarray([a for n in nodes for a in n.atoms],dtype=np.int64)
        tensor=lambda v:torch.as_tensor(v,device=x.device,dtype=torch.long)
        if shared is not None and shared.node_atom_data is not None:weights=shared.node_atom_data
        else:
            leaves=[k for k,n in enumerate(nodes) if not n.children]
            destinations=np.concatenate([offsets[k]+np.arange(sizes[k]) for k in leaves])
            values=(tree.flat_leaf_weights if self.use_flat_weights and getattr(tree,'flat_leaf_weights',None) is not None
                    else torch.cat([tree.leaf_weights[k] for k in leaves])) if soft else x.new_ones(len(destinations))
            weights=x.new_zeros(int(offsets[-1])).index_copy(0,tensor(destinations),values)
            heights=[0]*len(nodes);edges={}
            for k,n in enumerate(nodes):
                if not n.children:continue
                heights[k]=1+max(heights[c] for c in n.children)
                source,target=edges.setdefault(heights[k],([],[]));parent_atoms=np.asarray(n.atoms)
                for child in n.children:
                    source.extend((offsets[child]+np.arange(sizes[child])).tolist())
                    target.extend((offsets[k]+np.searchsorted(parent_atoms,np.asarray(nodes[child].atoms))).tolist())
            for _,(source,target) in sorted(edges.items()):weights=weights.index_add(0,tensor(target),weights[tensor(source)])
            if shared is not None:shared.node_atom_data=weights
        blocks=far.pairs;ab=np.asarray(blocks,dtype=np.int64);aa,bb=ab.T
        counts=sizes[aa]*sizes[bb];ends=np.cumsum(counts);starts=ends-counts;ids=np.repeat(np.arange(len(blocks)),counts)
        local=np.arange(int(ends[-1]))-np.repeat(starts,counts)
        ai=offsets[aa[ids]]+local//sizes[bb[ids]];bi=offsets[bb[ids]]+local%sizes[bb[ids]]
        ii=atoms[ai];jj=atoms[bi];keep=ii!=jj;ii=ii[keep];jj=jj[keep];ai=ai[keep];bi=bi[keep];ids=ids[keep]
        lower=np.minimum(ii,jj);upper=np.maximum(ii,jj);ptr=np.asarray(getattr(tree,'ptr',[0,len(x)]),dtype=np.int64)
        graph=np.searchsorted(ptr[1:],lower,side='right')
        if np.any(graph!=np.searchsorted(ptr[1:],upper,side='right')):raise AssertionError('Cross-graph far pair')
        ns=np.diff(ptr);prefix=np.concatenate(([0],np.cumsum(ns*(ns-1)//2)));i=lower-ptr[graph];j=upper-ptr[graph]
        pair_index=prefix[graph]+i*(2*ns[graph]-i-1)//2+(j-i-1)
        cover=far.weights[tensor(ids)]*weights[tensor(ai)]*weights[tensor(bi)]
        omega=x.new_ones(int(prefix[-1])).index_add(0,tensor(pair_index),-cover)
        pairs=[torch.triu_indices(int(n),int(n),1,device=x.device)+int(lo) for lo,n in zip(ptr[:-1],ns)]
        i,j=torch.cat(pairs,-1)
        return i,j,omega,len(ids)
