"""Streaming CPU-only dual-tree diagnostics; never stores a full interaction graph.

Pair-set storage is an audit output, not a scalable numerical execution backend.
All numeric decisions match the certified-template smooth MAC.
"""
from dataclasses import dataclass
import itertools,math,time
import numpy as np


class CountLimit(RuntimeError):pass


def smoothstep_np(u):
    t=np.clip(u,0.,1.)
    def poly(v):return v**3*(10+v*(-15+6*v))
    return np.where(t<=.5,poly(t),1-poly(1-t))


def node_weight_data(tree,n):
    weights=[];mass=[];geometry_slack=[]
    for k,node in enumerate(tree.nodes):
        if not node.children:ww=tree.leaf_weights[k].detach().cpu().numpy().copy()
        else:
            ww=np.zeros(len(node.atoms));pa=np.asarray(node.atoms)
            for child in node.children:np.add.at(ww,np.searchsorted(pa,tree.nodes[child].atoms),weights[child])
        weights.append(ww);mass.append(float(ww.sum()))
    return weights,np.asarray(mass)


@dataclass
class CountBudget:
    seconds:float=120.
    max_frontier:int=2_000_000
    max_visits:int=16_000_000
    block_chunk:int=100_000
    pair_chunk:int=300_000


def count_tree(x,tree,*,band=(.35,.5),switch_on=7.,width=.5,budget=None,collect_pair_weights=False):
    budget=budget or CountBudget();start=time.perf_counter();nodes=tree.nodes;n=len(x)
    weights,mass=node_weight_data(tree,n)
    cc=np.asarray(tree.template_centers);rr=tree.radii.detach().cpu().numpy();world=tree.centers.detach().cpu().numpy();xx=x.detach().cpu().numpy()
    slack=min(float(np.min(rr[k]-np.linalg.norm(xx[list(node.atoms)]-world[k],axis=-1))) for k,node in enumerate(nodes))
    if slack< -2e-10:raise AssertionError('A node does not enclose its atoms')
    lens=np.asarray([len(node.children) for node in nodes]);size=np.asarray([len(node.atoms) for node in nodes]);offset=np.r_[0,np.cumsum(lens)];children=np.asarray([c for node in nodes for c in node.children],dtype=np.int64)
    diagonal=[tree.root];initial=[];diagonal_near=[]
    while diagonal:
        k=diagonal.pop();node=nodes[k]
        if node.children:diagonal.extend(node.children);initial.extend(itertools.combinations(node.children,2))
        elif len(node.atoms)>1:diagonal_near.append((k,k))
    leaves=[k for k,node in enumerate(nodes) if not node.children];leaf_atoms=np.asarray([a for k in leaves for a in nodes[k].atoms]);leaf_w=np.concatenate([weights[k] for k in leaves]);leaf_offset=np.zeros(len(nodes),dtype=np.int64)
    cursor=0
    for k in leaves:leaf_offset[k]=cursor;cursor+=size[k]
    totals={'far_blocks':0,'near_blocks':0,'directed_M2L':0,'expanded_far_upper_bound':0,'expanded_near_upper_bound':0,'expanded_near_valid_pairs':0,'far_pair_weight_sum':0.,'near_pair_weight_sum':0.,'visits':0,'peak_frontier':len(initial)}
    near_unique=np.empty(0,dtype=np.int64);shift_unique=np.empty(0,dtype=np.int64)
    float_dtype=np.dtype([('x','<f8'),('y','<f8'),('z','<f8')]);float_unique=np.empty(0,dtype=float_dtype)
    hist_edges=np.asarray([0,.1,.2,.3,.35,.4,.5,.75,1,2,4,8,np.inf]);hist=np.zeros(len(hist_edges)-1,dtype=np.int64)
    full_cover={} if collect_pair_weights else None
    def check():
        if time.perf_counter()-start>budget.seconds:raise CountLimit('Per-case CPU time limit')
    def consume_near(a,b,w):
        nonlocal near_unique
        if not len(a):return
        totals['near_blocks']+=len(a);counts=size[a]*size[b];totals['expanded_near_upper_bound']+=int(counts.sum());prefix=np.r_[0,np.cumsum(counts)]
        i0=0
        while i0<len(a):
            check();i1=max(i0+1,int(np.searchsorted(prefix,prefix[i0]+budget.pair_chunk,side='right')-1));i1=min(i1,len(a))
            sub=counts[i0:i1];ends=np.cumsum(sub);starts=ends-sub;ids=np.repeat(np.arange(i0,i1),sub);loc=np.arange(int(ends[-1]))-np.repeat(starts,sub)
            ai=leaf_offset[a[ids]]+loc//size[b[ids]];bi=leaf_offset[b[ids]]+loc%size[b[ids]]
            ii=leaf_atoms[ai];jj=leaf_atoms[bi];valid=(ii!=jj)&((a[ids]!=b[ids])|(ai<bi))
            ii=ii[valid];jj=jj[valid];ii0=np.minimum(ii,jj);jj0=np.maximum(ii,jj);codes=ii0*n+jj0
            contribution=w[ids[valid]]*leaf_w[ai[valid]]*leaf_w[bi[valid]]
            totals['expanded_near_valid_pairs']+=len(codes);totals['near_pair_weight_sum']+=float(contribution.sum())
            near_unique=np.union1d(near_unique,np.unique(codes))
            if full_cover is not None:
                unique,inv=np.unique(codes,return_inverse=True);vv=np.bincount(inv,weights=contribution)
                for code,value in zip(unique,vv):full_cover[int(code)]=full_cover.get(int(code),0.)+float(value)
            i0=i1
    if diagonal_near:
        ab=np.asarray(diagonal_near,dtype=np.int64);consume_near(ab[:,0],ab[:,1],np.ones(len(ab)))
    ab=np.asarray(initial,dtype=np.int64).reshape(-1,2);aa=ab[:,0];bb=ab[:,1];incoming=np.ones(len(aa));level=0;fronts=[]
    # All body centers are half-integer grid coordinates; encode signed shifts.
    L=max(node.depth for node in nodes);origin_shift=2**(L+1);key_width=2*origin_shift+1
    base_h=getattr(tree,'template_spacing',None)
    if base_h is None:raise ValueError('Explicit template spacing required for displacement diagnostics')
    while len(aa):
        check()
        if len(aa)>budget.max_frontier:raise CountLimit('Frontier size limit')
        totals['visits']+=len(aa);totals['peak_frontier']=max(totals['peak_frontier'],len(aa))
        if totals['visits']>budget.max_visits:raise CountLimit('Traversal visit limit')
        fronts.append({'level':level,'visits':len(aa)});next_a=[];next_b=[];next_w=[]
        for begin in range(0,len(aa),budget.block_chunk):
            check();a=aa[begin:begin+budget.block_chunk];b=bb[begin:begin+budget.block_chunk];inc=incoming[begin:begin+budget.block_chunk]
            dist=np.sqrt(np.square(cc[b]-cc[a]).sum(-1)+1e-24);eta=(rr[a]+rr[b])/dist;hist+=np.histogram(eta,bins=hist_edges)[0]
            decision=np.where(eta<=band[0],1.,np.where(eta>=band[1],0.,.5))
            gap=dist-rr[a]-rr[b]
            decision=np.where(gap<=switch_on,0.,np.where((gap<switch_on+width)&(decision>0),.5,decision))
            accept=(1-smoothstep_np((eta-band[0])/(band[1]-band[0])))*smoothstep_np((dist-rr[a]-rr[b]-switch_on)/width)
            far=decision>0;fa=a[far];fb=b[far];fw=inc[far]*accept[far]
            totals['far_blocks']+=len(fa);totals['expanded_far_upper_bound']+=int((size[fa]*size[fb]).sum())
            totals['far_pair_weight_sum']+=float((fw*mass[fa]*mass[fb]).sum())
            if len(fa):
                delta=cc[fb]-cc[fa];shift=np.rint(2*delta/base_h).astype(np.int64)
                for sign in [1,-1]:
                    v=sign*shift+origin_shift;codes=(v[:,0]*key_width+v[:,1])*key_width+v[:,2];shift_unique=np.union1d(shift_unique,np.unique(codes))
                    actual=np.ascontiguousarray(sign*delta).view(float_dtype).reshape(-1);float_unique=np.union1d(float_unique,np.unique(actual))
                if full_cover is not None:
                    for ia,ib,ww in zip(fa,fb,fw):
                        for atom,wa in zip(nodes[ia].atoms,weights[ia]):
                            for atom2,wb in zip(nodes[ib].atoms,weights[ib]):
                                assert atom!=atom2
                                code=min(atom,atom2)*n+max(atom,atom2);full_cover[code]=full_cover.get(code,0.)+float(ww*wa*wb)
            leaf=(lens[a]==0)&(lens[b]==0);remaining=inc*(1-accept);near=(decision<1)&leaf
            consume_near(a[near],b[near],remaining[near])
            keep=(decision<1)&(~leaf);pa=a[keep];pb=b[keep];pw=remaining[keep]
            split_a=(lens[pa]>0)&((lens[pb]==0)|(rr[pa]>=rr[pb]));split=np.where(split_a,pa,pb);sizes=lens[split];ends=np.cumsum(sizes);starts=ends-sizes
            repeat=np.repeat(np.arange(len(split)),sizes);loc=np.arange(int(ends[-1]) if len(ends) else 0)-np.repeat(starts,sizes)
            child=children[offset[split[repeat]]+loc]
            next_a.append(np.where(split_a[repeat],child,pa[repeat]));next_b.append(np.where(split_a[repeat],pb[repeat],child));next_w.append(pw[repeat])
        aa=np.concatenate(next_a);bb=np.concatenate(next_b);incoming=np.concatenate(next_w);level+=1
    pairs=n*(n-1)//2;totals.update(directed_M2L=2*totals['far_blocks'],unique_M2L_displacements=len(float_unique),unique_lattice_displacements=len(shift_unique),unique_near_physical_pairs=len(near_unique),
        far_coverage_fraction=totals['far_pair_weight_sum']/pairs,near_coverage_fraction=totals['near_pair_weight_sum']/pairs,
        total_coverage_mass_error=abs(totals['far_pair_weight_sum']+totals['near_pair_weight_sum']-pairs)/pairs,
        nodes=len(nodes),leaves=len(leaves),P2M_support_edges=len(leaf_atoms),minimum_enclosure_slack_A=slack,all_near=totals['far_blocks']==0,
        radius_by_depth=[{'depth':int(depth),'nodes':sum(node.depth==depth for node in nodes),'radius_min_A':float(rr[[node.depth==depth for node in nodes]].min()),'radius_max_A':float(rr[[node.depth==depth for node in nodes]].max())} for depth in sorted(set(node.depth for node in nodes))],
        eta_histogram={'edges':[float(v) if np.isfinite(v) else 'inf' for v in hist_edges],'counts':hist.tolist()},frontiers=fronts,seconds=time.perf_counter()-start)
    if full_cover is not None:
        expected={i*n+j for i in range(n) for j in range(i+1,n)}
        totals['per_pair_coverage_max_error']=max(abs(full_cover.get(code,0)-1) for code in expected)
        totals['per_pair_coverage_missing']=len(expected-set(full_cover));totals['pair_weights']=full_cover
    return totals
