"""Nonzero operator-only timing; fixed position-independent 9-channel sources."""
import time
import numpy as np
import torch
from biofmm.energy_residual import DirectPairOperator
from biofmm.fmm import FMM
from biofmm.hierarchy import choose_anchors
from biofmm.soft_hierarchy import build_soft_hierarchy


def probe(positions,groups,residues,max_seconds=150):
    from scripts.stage3_scaling import cloud
    started=time.perf_counter();rows=[]
    cases=[('bucky148',positions,groups,residues,True),('fixed_density128',cloud(128,1729),np.arange(128),np.arange(128),False),
           ('fixed_density512',cloud(512,1729),np.arange(512),np.arange(512),False)]
    for name,points,g,r,real in cases:
        generator=torch.Generator().manual_seed(1729);q0=torch.randn(len(points),9,generator=generator,dtype=torch.float64).to('cuda')/3
        anchors=choose_anchors(torch.tensor(points));reference=None
        for backend in ['direct','direct_chunked','soft']:
            if time.perf_counter()-started>max_seconds:return {'completed':False,'reason':'Operator-only time cap','rows':rows}
            operators=[DirectPairOperator(m,1.,(5,7)) if backend.startswith('direct') else
                FMM(p=3,kernel_power=m,kernel_scale=1.,pair_switch=(5,7),smooth_mac=True,dense_complement_threshold=256) for m in [1,6]]
            if backend=='direct_chunked':
                for op in operators:op.chunk_size=65536
            def evaluate(training):
                x=torch.tensor(points,device='cuda',requires_grad=True);amplitude=torch.tensor(.07,device='cuda',requires_grad=True);q=amplitude*q0
                tree=None if backend.startswith('direct') else build_soft_hierarchy(x,g,r,anchors=anchors,**({} if real else {'origin':(-96.,)*3,'levels':7}))
                energy=x.new_zeros(());prepared=None;stats=[]
                for m,op in zip([1,6],operators):
                    kwargs={}
                    if tree is not None:
                        if prepared is None:prepared=op.prepare(x,tree)
                        kwargs['prepared']=prepared
                    field,stat=op.evaluate(x,q,tree,return_field=True,return_stats=True,**kwargs);energy+=.0005*6**m*(q*field).sum();stats.append(stat)
                force,=torch.autograd.grad(-energy,x,create_graph=training,retain_graph=training)
                if training:torch.autograd.grad(.01*energy.square()+force.square().mean(),amplitude)
                return force.detach(),stats
            try:
                evaluate(True);torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();times={};prediction=None
                for training in [False,True]:
                    measured=[]
                    for _ in range(3):
                        torch.cuda.synchronize();tick=time.perf_counter();prediction,stats=evaluate(training);torch.cuda.synchronize();measured.append(time.perf_counter()-tick)
                    times['force_loss_backward_s' if training else 'energy_force_s']=measured
                prediction=prediction.cpu().numpy()
                if reference is None:reference=prediction
                rows.append({'case':name,'N':len(points),'backend':backend,'completed':True,'timings':times,'numerical_force_rmse_meV_A':float(np.sqrt(np.square(prediction-reference).mean())*1000),
                    'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'stats':stats})
            except torch.cuda.OutOfMemoryError:rows.append({'case':name,'N':len(points),'backend':backend,'completed':False,'OOM':True})
            torch.cuda.empty_cache()
    return {'completed':True,'scope':'Operator only; fixed nonzero position-independent 9-channel random sources, trainable amplitude .07; includes tree/geometry construction; excludes MACE and source-coordinate chain; no QM labels','repeats':3,'rows':rows,'wall_seconds':time.perf_counter()-started}
