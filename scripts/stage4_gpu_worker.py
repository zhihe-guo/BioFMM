"""Guarded same-weight GPU audits and costs; never trains on QM labels."""
from pathlib import Path
import argparse,gc,hashlib,json,math,sys,time,traceback
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from torch.utils.checkpoint import checkpoint,set_checkpoint_early_stop
from scripts.train_stage2 import reconstruct
from scripts.stage3_scaling import cloud
from scripts.stage3_metrics import components
from scripts.run_utils import Run
from biofmm.hierarchy import choose_anchors
from biofmm.soft_hierarchy import build_soft_hierarchy
from biofmm.fmm import FMM
from biofmm.mace_adapter import graph_from_arrays
BASE=Path(__file__).resolve().parents[1]

def cleanup():gc.collect();torch.cuda.empty_cache()

def describe(data,system,N,seed,slot=0,singleton=False):
    if system=='cloud':
        x=cloud(N,seed);z=np.full(N,6);groups=np.arange(N);residues=np.arange(N);anchor=choose_anchors(torch.tensor(x));origin=(-96.,)*3;span=190.5
    else:
        x=data['positions'][data['train_indices'][slot]];z=data['atomic_numbers'];groups=data['atom_to_group'];residues=data['group_to_residue'];anchor=choose_anchors(torch.tensor(data['positions'][data['train_indices'][0]]));origin=(-32.,)*3;span=94.5
        if singleton:groups=np.arange(len(x));residues=np.arange(len(x))
    return dict(positions=x,numbers=z,groups=groups,residues=residues,anchors=anchor,origin=origin,span=span,system=system,N=len(x),seed=seed,slot=slot)

def specification(name,desc,protocol,p_override=None):
    if name.startswith('direct'):return {'id':name,'backend':'direct','p':3,'stream':False,'chunk':name=='direct_chunked'}
    if name=='legacy_v17':
        spec={'id':name,'levels':7 if desc['system']=='cloud' else 6,'radius_policy':'legacy','support_prune':None,'use_lattice_m2l':False,'p':3,'band':[.35,.5],'m2l_chunk_size':8192}
    else:spec=dict(next(c for c in protocol['candidates'] if c['id']==name))
    spec['backend']='soft_support'
    if desc['system']=='bucky':spec['levels']=5 if name=='capacity' else 6
    else:spec['levels']+=max(0,math.ceil(math.log(max(desc['N']/512,1),8)))
    counts=np.bincount(np.asarray(desc['residues'])[np.asarray(desc['groups'])])
    if name!='legacy_v17':spec['radius_policy']='singleton_exact' if np.all(counts==1) else 'legacy'
    baseL=(6 if name=='capacity' else 7) if desc['system']=='cloud' else spec['levels']
    spacing=desc['span']/(2**baseL-1);span=spacing*(2**spec['levels']-1);center=np.asarray(desc['origin'])+desc['span']/2
    spec.update(spacing=spacing,origin=(center-span/2).tolist(),usable_span=span,stream=True,m2l_chunk_size=spec.get('m2l_chunk_size',512))
    if p_override is not None:spec['p']=p_override
    return spec

def load_model(state,spec):
    cfg=dict(state['config'],backend=spec['backend'],p=spec['p']);model,_=reconstruct(dict(state,config=cfg),'cuda')
    if spec['backend']=='direct':
        for op in model.operators:op.chunk_size=65536 if spec['chunk'] else None
    else:
        for op in model.operators:
            op.band=tuple(spec['band']);op.use_lattice_m2l=spec['use_lattice_m2l'];op.m2l_chunk_size=spec['m2l_chunk_size'] if spec.get('stream') else 0;op.checkpoint_m2l_chunks=spec.get('stream',False)
            if spec.get('reference'):
                op.vectorized_decisions=False;op.use_template_geometry=False;op.use_unique_m2l=False;op.shared_geometry=False
    return model

def _validate_force_checkpoint(spec,training):
    if training and spec.get('stream') and spec.get('outer_force_checkpoint',False):
        raise ValueError('Whole force-output checkpoint is disabled after a reproducible derivative failure; use scalar-energy or compact analytic adjoints')

def invoke(model,state,desc,spec,training):
    _validate_force_checkpoint(spec,training)
    x=torch.tensor(desc['positions'],device='cuda',requires_grad=True);z=torch.tensor(desc['numbers'],device='cuda');holder={}
    def fn(xx):
        tree=None
        if spec['backend']!='direct':
            tree=build_soft_hierarchy(xx,desc['groups'],desc['residues'],anchors=desc['anchors'],spacing=spec['spacing'],levels=spec['levels'],origin=spec['origin'],radius_policy=spec['radius_policy'],support_prune=spec['support_prune'],certified_geometry=not spec.get('reference',False))
        out=model(graph_from_arrays(xx,z,state['elements'],neighbor_backend='cells'),tree,training=training);holder['stats']=out['biofmm_stats'];return out['energy'],out['forces']
    # Never checkpoint a wrapper returning autodifferentiated forces.
    # Inner analytic/scalar checkpoints and recursive far adjoints remain live.
    e,f=fn(x)
    return e,f,x,holder.get('stats')

def derivatives(state,desc,spec):
    model=load_model(state,spec);params=list(model.parameters());e,f,x,stats=invoke(model,state,desc,spec,True)
    directions=[torch.cos(torch.arange(x.numel(),device='cuda',dtype=x.dtype)+k).reshape_as(x) for k in [0.,.71,1.93]];directions=[v/v.norm() for v in directions]
    hv=[torch.autograd.grad((f*v).sum(),x,retain_graph=True)[0] for v in directions]
    grads=torch.autograd.grad(.001*(e/len(x)).square().sum()+.1*f.square().mean(),params,allow_unused=True)
    values=[v.detach().cpu() if v is not None else None for v in [e,f,*hv,*grads]]
    del model,e,f,x,hv,grads;cleanup();return values,stats

def reference(state,desc):
    spec=specification('direct_chunked',desc,{})
    model=load_model(state,spec)
    for p in model.parameters():p.requires_grad_(False)
    e,f,x,stats=invoke(model,state,desc,spec,False);result=(float(e.detach().sum()),f.detach().cpu().numpy());del model,e,f,x;cleanup();return result

def loss(e,f,N):return .001*(e/N).square().sum()+.1*f.square().mean()

def audit(run,state,data,protocol):
    rows=[]
    for singleton,stream in [(False,False),(True,False),(False,True),(True,True)]:
        desc=describe(data,'bucky',148,1729,0,singleton);spec=specification('coverage',desc,protocol,p_override=2);spec.update(stream=stream)
        if not stream:
            reference_spec=dict(spec,reference=True,use_lattice_m2l=False)
            a,_=derivatives(state,desc,reference_spec)
        else:a,_=derivatives(state,desc,dict(spec,stream=False))
        b,stats=derivatives(state,desc,spec);diff=[]
        for v,w in zip(a,b):
            if v is None:assert w is None;diff.append(None)
            else:torch.testing.assert_close(v,w,atol=2e-9,rtol=2e-9);diff.append(float((v-w).abs().max()))
        rows.append({'singleton_units':singleton,'stream_checkpoint':stream,'max_absolute_difference':max(v for v in diff if v is not None),'all_tensor_differences':diff,'statistics':stats})
        run.save('rows.json',rows);run.say('Derivative parity '+str((singleton,stream))+' passed')
    desc=describe(data,'bucky',148,1729,0);direct,_=derivatives(state,desc,specification('direct_chunked',desc,protocol));approx=[]
    for name in ['coverage','capacity','accuracy']:
        spec=specification(name,desc,protocol);spec['stream']=False;values,stats=derivatives(state,desc,spec)
        hv_errors=[float((v-r).norm()/max(float(r.norm()),1e-12)) for v,r in zip(values[2:5],direct[2:5])]
        graderrors=[(v-r).square().sum() for v,r in zip(values[5:],direct[5:]) if v is not None];gradnorm=[r.square().sum() for r in direct[5:] if r is not None]
        approx.append({'candidate':name,'HVP_relative_errors':hv_errors,'all_parameter_gradient_relative_error':float(sum(graderrors).sqrt()/max(float(sum(gradnorm).sqrt()),1e-12)),'statistics':stats})
        run.save('approximation_audit.json',approx)
    run.finish({'completed':True,'scope':'Real148; native and singleton numerical groupings; C2 support compression, integer keys, reference traversal and nested checkpoint; E/F/3HVP/all model parameter gradients','rows':rows,'approximation_vs_direct':approx})

def calibrate(run,state,data,protocol):
    slots=np.unique(np.linspace(0,len(data['train_indices'])-1,32,dtype=int));cal=slots[::2].tolist();hold=slots[1::2][:8].tolist();assert not set(cal)&set(hold)
    run.save('split_frozen.json',{'calibration_train_slots':cal,'numeric_holdout_train_slots':hold,'no_QM_test_evaluation':True,'cloud_numeric_holdout_seeds':[2741,2742,2743]})
    references={slot:reference(state,describe(data,'bucky',148,1729,slot)) for slot in cal+hold};rows=[]
    for name in ['coverage','capacity','accuracy']:
        for split,slots0 in [('calibration',cal),('numeric_holdout',hold)]:
            errs=[];energies=[];stats=[]
            first=describe(data,'bucky',148,1729,slots0[0]);spec=specification(name,first,protocol);spec['stream']=False
            model=load_model(state,spec)
            for p in model.parameters():p.requires_grad_(False)
            for slot in slots0:
                if time.perf_counter()-run.start>run.config['max_seconds']-15:raise TimeoutError('Calibration time budget')
                desc=describe(data,'bucky',148,1729,slot);e,f,x,st=invoke(model,state,desc,spec,False);e0,f0=references[slot]
                errs.append(f.detach().cpu().numpy()-f0);energies.append((float(e.detach().sum())-e0)*1000/len(x));stats.append(st)
                del e,f,x
            errors=np.asarray(errs);indices=data['train_indices'][slots0];metric=components(data,indices,errors,'bucky')
            force=float(np.sqrt(np.square(errors).mean())*1000);energy=float(np.max(np.abs(energies)));qr=metric['relative_translation_force_component_rmse_meV_A']
            row={'candidate':name,'split':split,'frames':len(slots0),'force_rmse_meV_A':force,'max_energy_abs_error_meV_atom':energy,'collective_QR_rmse_meV_A':qr,
                'strict_pass':force<=.001 and energy<=.001 and qr<=.1,'relaxed_pass':force<=.01 and energy<=.001 and qr<=.1,'specification':spec,'all_near_frames':sum(all(s['far_blocks']==0 for s in st) for st in stats),'statistics':stats}
            rows.append(row);run.save('rows.json',rows);run.say(name+' '+split+' force='+str(force));del model;cleanup()
    run.finish({'completed':True,'scope':'Same frozen model on training structures only; sixteen calibration and eight separately frozen numeric holdout frames; no QM test labels used','rows':rows})

def benchmark(run,state,data,protocol,a):
    desc=describe(data,a.system,a.N,a.seed,a.slot);spec=specification(a.candidate,desc,protocol)
    if a.no_stream:spec['stream']=False
    if a.chunk and spec['backend']!='direct':spec['m2l_chunk_size']=a.chunk
    if a.repeats<1:raise ValueError('Positive repetition count required')
    e0,f0=reference(state,desc);model=load_model(state,spec);training=a.mode=='training';model.train(training)
    for p in model.parameters():p.requires_grad_(training)
    opt=torch.optim.Adam(model.parameters(),lr=0.) if training else None
    measurements=[];stats=None;peak=0;warmups=getattr(a,"warmups",1);warmup_measurements=[]
    assert warmups>=1
    for it in range(a.repeats+warmups):
        if time.perf_counter()-run.start>a.max_seconds-20:raise TimeoutError('Benchmark cap')
        model.zero_grad(set_to_none=True);torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();tick=time.perf_counter()
        e,f,x,stats=invoke(model,state,desc,spec,training)
        if training:loss(e,f,len(x)).backward();opt.step()
        torch.cuda.synchronize();elapsed=time.perf_counter()-tick;allocated=torch.cuda.max_memory_allocated();reserved=torch.cuda.max_memory_reserved()
        force=f.detach().cpu().numpy();energy=float(e.detach().sum());assert np.isfinite(force).all()
        gradnorm=None
        if training:
            grads=[p.grad for p in model.parameters() if p.grad is not None];assert all(torch.isfinite(g).all() for g in grads);gradnorm=float(sum(g.square().sum() for g in grads).sqrt())
        row={'iteration':it,'warmup':it<warmups,'seconds':elapsed,'peak_allocated_bytes':allocated,'peak_reserved_bytes':reserved,'all_parameter_gradient_l2':gradnorm}
        if it>=warmups:measurements.append(row);peak=max(peak,allocated)
        else:warmup_measurements.append(row)
        run.save('progress.json',{'last':row,'timed':measurements,'warmups':warmup_measurements});run.say(('warmup' if it<warmups else 'timed')+' '+str(elapsed)+'s, '+str(allocated/2**30)+'GiB')
        del e,f,x;gc.collect()
    force_error=float(np.sqrt(np.square(force-f0).mean())*1000);energy_error=abs(energy-e0)*1000/desc['N']
    np.savez_compressed(run.path/'predictions.npz',positions_A=desc['positions'],exact_forces_eV_A=f0,prediction_forces_eV_A=force)
    run.finish({'completed':True,'system':a.system,'N':desc['N'],'seed':a.seed,'candidate':a.candidate,'mode':a.mode,'specification':spec,'timed_repetitions':a.repeats,'warmup_repetitions':warmups,'warmup_measurements':warmup_measurements,'peak_including_warmup_bytes':max([peak]+[v['peak_allocated_bytes'] for v in warmup_measurements]),'timing_protocol':'fixed8_warmups_5_timed_v3' if warmups==8 and a.repeats==5 else 'other_explicit_warmup_v3',
        'median_seconds':float(np.median([r['seconds'] for r in measurements])),'measurements':measurements,'peak_allocated_bytes':peak,'allocator_policy':'warm_cache_after_warmup_v2',
        'numerical_force_rmse_meV_A':force_error,'numerical_energy_abs_error_meV_atom':energy_error,'strict_numeric_pass':force_error<=.001 and energy_error<=.001,
        'relaxed_numeric_pass':force_error<=.01 and energy_error<=.001,'statistics':stats,'scope':'One warmup then synchronized full pipeline; training includes full force-loss backward and Adam lr0 update; synthetic geometry has no QM labels'})

def capacity_derivative_audit(run,state,data,protocol):
    desc=describe(data,'cloud',512,1729);base=specification('capacity',desc,protocol);rows=[];reference_values=None
    for name,stream,chunk in [('stream512',True,512),('stream8192',True,8192),('dense',False,0)]:
        spec=dict(base,stream=stream,m2l_chunk_size=chunk);torch.cuda.reset_peak_memory_stats();values,stats=derivatives(state,desc,spec);peak=torch.cuda.max_memory_allocated()
        difference=0.
        if reference_values is None:reference_values=values
        else:
            for a,b in zip(reference_values,values):
                if a is None:assert b is None
                else:torch.testing.assert_close(a,b,atol=2e-9,rtol=2e-9);difference=max(difference,float((a-b).abs().max()))
        rows.append({'path':name,'max_absolute_difference':difference,'peak_allocated_bytes':peak,'statistics':stats});run.save('rows.json',rows);run.say(name+' derivatives checked')
    exact,_=derivatives(state,desc,specification('direct_chunked',desc,protocol))
    hv=[float((a-b).norm()/max(float(b.norm()),1e-12)) for a,b in zip(reference_values[2:5],exact[2:5])]
    gradnum=sum((a-b).square().sum() for a,b in zip(reference_values[5:],exact[5:]) if a is not None);gradden=sum(b.square().sum() for b in exact[5:] if b is not None)
    run.finish({'completed':True,'scope':'Actual512 full learned model; same geometry/operator with chunk512,8192,dense; E/F/3HVP/every parameter gradient parity; numerical derivatives also compared to exact pairs','rows':rows,'approximation_HVP_relative_errors':hv,'approximation_all_parameter_gradient_relative_error':float(gradnum.sqrt()/max(float(gradden.sqrt()),1e-12))})

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--task',choices=['audit','calibrate','benchmark','capacity_audit'],required=True);ap.add_argument('--candidate',default='coverage');ap.add_argument('--system',default='cloud',choices=['cloud','bucky']);ap.add_argument('--N',type=int,default=512);ap.add_argument('--seed',type=int,default=1729);ap.add_argument('--slot',type=int,default=0);ap.add_argument('--mode',choices=['inference','training'],default='inference');ap.add_argument('--repeats',type=int,default=3);ap.add_argument('--no-stream',action='store_true');ap.add_argument('--chunk',type=int);ap.add_argument('--max-seconds',type=int,default=600);ap.add_argument('--output',required=True);a=ap.parse_args()
    torch.set_default_dtype(torch.float64);torch.set_num_threads(1);torch.manual_seed(1729);run=Run(a.output,'stage4_'+a.task,dict(vars(a),allocator_policy='warm_cache_after_warmup_v2'))
    try:
        state=torch.load(BASE/'inputs/energy7000.pt',map_location='cpu',weights_only=True)
        with np.load(BASE/'handoff/handoff_20261112/data/md22_bucky_quick.npz',allow_pickle=False) as f:data={k:f[k] for k in f.files}
        protocol=json.loads((ROOT/'configs/stage4_gpu_candidates.json').read_text())
        if a.task=='audit':audit(run,state,data,protocol)
        elif a.task=='calibrate':calibrate(run,state,data,protocol)
        elif a.task=='capacity_audit':capacity_derivative_audit(run,state,data,protocol)
        else:benchmark(run,state,data,protocol,a)
    except torch.cuda.OutOfMemoryError:
        run.finish({'completed':False,'OOM':True,'task':a.task,'candidate':a.candidate,'N':a.N,'mode':a.mode,'traceback':traceback.format_exc(),'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'scope':'Observed allocator OOM, not a capacity prediction'})
    except BaseException:run.fail();raise

if __name__=='__main__':main()
