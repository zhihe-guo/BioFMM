"""Same rectangular Taylor polynomial for singleton-supported node pairs."""
import numpy as np
import torch
from torch.utils.checkpoint import checkpoint,set_checkpoint_early_stop


def rectangular_radial(u,v,D,p,power):
    r2=(D*D).sum(-1);nu=-power/2
    q={(1,0):-2*(D*u).sum(-1),(0,1):2*(D*v).sum(-1),
       (2,0):(u*u).sum(-1),(0,2):(v*v).sum(-1),(1,1):-2*(u*v).sum(-1)}
    c={(0,0):r2.pow(nu)}
    for degree in range(1,2*p+1):
        for a in range(max(0,degree-p),min(p,degree)+1):
            b=degree-a;value=torch.zeros_like(r2)
            if a==0:
                for n in (1,2):
                    if b>=n:value=value+((nu+1)*n-b)*q[(0,n)]*c[(0,b-n)]
                c[(a,b)]=value/(b*r2)
            else:
                for (m,n),coefficient in q.items():
                    if a>=m and b>=n:value=value+((nu+1)*m-a)*coefficient*c[(a-m,b-n)]
                c[(a,b)]=value/(a*r2)
    return sum(c.values())


def singleton_energy(op,x,q,tree,centers,far,shared):
    from .fmm import WeightedBlocks
    from .node_support import node_support
    sizes=np.asarray([len(n.atoms) for n in tree.nodes]);ab=np.asarray(far.pairs,dtype=np.int64)
    mask=(sizes[ab[:,0]]==1)&(sizes[ab[:,1]]==1);selected=np.flatnonzero(mask);remaining=np.flatnonzero(~mask)
    idx=lambda a:torch.as_tensor(a,device=x.device,dtype=torch.long)
    regular=WeightedBlocks([far.pairs[k] for k in remaining],far.weights[idx(remaining)])
    energy=q.sum()*0+x.sum()*0+x.new_zeros(3)
    if not len(selected):return energy,regular,{'singleton_bivariate_blocks':0}
    data=node_support(tree,x,None,shared);a,b=ab[selected].T
    ai=data['offsets'][a];bi=data['offsets'][b];i=data['atoms'][ai];j=data['atoms'][bi]
    weights=far.weights[idx(selected)]*data['values'][idx(ai)]*data['values'][idx(bi)]
    xx,cc=x,centers
    if op.body_frame_energy:
        from .body_translations import body_geometry
        xx,view,_=body_geometry(x,tree,shared);cc=view.centers
    for start in range(0,len(selected),op.singleton_chunk_size):
        stop=start+op.singleton_chunk_size;aa=idx(a[start:stop]);bb=idx(b[start:stop]);ii=idx(i[start:stop]);jj=idx(j[start:stop])
        args=(xx[ii]-cc[aa],xx[jj]-cc[bb],cc[bb]-cc[aa],q[ii],q[jj],weights[start:stop])
        def tile(u,v,D,qi,qj,w):
            kernel=rectangular_radial(u,v,D,op.taylor.p,op.kernel_power);prod=qi*qj
            group=torch.stack([prod[:,0],prod[:,1:4].sum(-1),prod[:,4:9].sum(-1)],-1)
            return (group*(w*kernel)[:,None]).sum(0)
        if op.singleton_checkpoint and torch.is_grad_enabled():
            with set_checkpoint_early_stop(True):value=checkpoint(tile,*args,use_reentrant=False,preserve_rng_state=False)
        else:value=tile(*args)
        energy=energy+value
    return energy,regular,{'singleton_bivariate_blocks':len(selected),'singleton_chunk_size':op.singleton_chunk_size,'singleton_support_incidences':data['incidences']}
