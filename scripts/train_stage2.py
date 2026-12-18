"""Warm-start controls and energy residual training with complete validation.

--steps counts additional updates after the parent. Saved global update counts
include the shared local prefix. Frozen local weights keep coordinate gradients.
"""
from pathlib import Path
import argparse,copy,hashlib,json,sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from biofmm.energy_residual import build_warm_model,EnergyResidualMACE
from biofmm.mace_adapter import graph_from_arrays
from biofmm.hierarchy import choose_anchors,build_hierarchy
from biofmm.soft_hierarchy import build_soft_hierarchy
from scripts.train_md22 import make_model
from scripts.run_utils import Run
from scripts.evaluate_md22 import error_metrics


def atomic_checkpoint(path,value):
    temp=path.with_suffix('.tmp');torch.save(value,temp);temp.replace(path)


def make_optimizer(model,local,parent,local_lr,head_lr):
    local_params=list(local.values());ids={id(p) for p in local_params}
    heads=[p for p in model.parameters() if id(p) not in ids]
    groups=[{'params':local_params,'lr':local_lr,'name':'local'}]
    if heads:groups.append({'params':heads,'lr':head_lr,'name':'residual'})
    opt=torch.optim.Adam(groups)
    if 'optimizer_state_dict' in parent:
        old=torch.optim.Adam(local_params,lr=local_lr)
        old.load_state_dict(parent['optimizer_state_dict'])
        for parameter,state in old.state.items():opt.state[parameter]=copy.deepcopy(state)
    return opt


def configure_backend(model,args):
    if not isinstance(model,EnergyResidualMACE) or args.backend=='direct':return
    from biofmm.fmm import FMM
    from biofmm.reference import COULOMB
    model.operators=[FMM(p=args.p,kernel_power=power,kernel_scale=1. if args.analytic else COULOMB,
                        pair_switch=args.switch,smooth_mac=args.backend!='hard',dense_complement_threshold=256) for power in args.powers]


def reconstruct(checkpoint,device='cpu'):
    """Construct without retaining a parent-file dependency for inference."""
    cfg=checkpoint['config'];torch.set_default_dtype(torch.float64)
    base=make_model(checkpoint['elements'],cfg['channels'],cfg['p'],'local')
    init={'config':{'variant':'local','channels':cfg['channels'],'p':cfg['p']},'elements':checkpoint['elements'],
          'model_state_dict':base.state_dict()}
    model,local=build_warm_model(init,cfg['arm'],cfg['seed'],cfg['powers'],not cfg['analytic'],cfg['switch'])
    configure_backend(model,argparse.Namespace(**cfg))
    model.load_state_dict(checkpoint['model_state_dict'],strict=True)
    return model.to(device),local


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data',default='artifacts/data/md22_ala3_pilot.npz')
    ap.add_argument('--parent',type=Path);ap.add_argument('--resume',type=Path)
    ap.add_argument('--fork',action='store_true',help='Continue a trained energy model with its optimizer and fixed scales; backend may change')
    ap.add_argument('--arm',choices=['local','feature','energy','local_quadratic','local_mlp'],default='energy')
    ap.add_argument('--backend',choices=['direct','hard','smooth_mac','soft_support'],default='direct')
    ap.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    ap.add_argument('--steps',type=int,default=2000);ap.add_argument('--freeze',type=int,default=500)
    ap.add_argument('--local-lr',type=float,default=3e-4);ap.add_argument('--head-lr',type=float,default=1e-3)
    ap.add_argument('--relative-force-weight',type=float,default=0.,help='Additional mass-weighted intercomponent force MSE coefficient')
    ap.add_argument('--seed',type=int,default=1729);ap.add_argument('--channels',type=int,default=16)
    ap.add_argument('--p',type=int,default=3);ap.add_argument('--powers',type=int,nargs='+',default=[1])
    ap.add_argument('--analytic',action='store_true');ap.add_argument('--switch',type=float,nargs=2)
    ap.add_argument('--spacing',type=float,default=1.5);ap.add_argument('--levels',type=int,default=6)
    ap.add_argument('--fixed-root',action='store_true',help='Use the soft template root domain for hard/smooth trees')
    ap.add_argument('--validation-frames',type=int,default=64);ap.add_argument('--calibration-frames',type=int,default=32)
    ap.add_argument('--eval-at',type=int,nargs='+',default=[0,200,500,1000,2000])
    ap.add_argument('--order',choices=['repeat','epoch'],default='repeat')
    ap.add_argument('--max-seconds',type=int,default=1800);ap.add_argument('--output',default='artifacts/stage2')
    args=ap.parse_args();torch.set_num_threads(1);torch.set_default_dtype(torch.float64);torch.manual_seed(args.seed)
    if args.steps<1 or args.freeze<0:raise ValueError('Invalid update counts')
    if not args.analytic and args.powers!=[1]:raise ValueError('Learned modulation control uses the original r^-1 point kernel')
    if args.arm!='energy' and args.backend!='direct':raise ValueError('Only energy arm supports FMM backends')
    data_path=ROOT/args.data;data_sha=hashlib.sha256(data_path.read_bytes()).hexdigest()
    with np.load(data_path,allow_pickle=False) as data:dd={k:data[k] for k in data.files}
    train=dd['train_indices'];valid=dd['valid_indices'][:args.validation_frames]
    if set(train)&set(valid):raise ValueError('Overlapping splits')
    elements=sorted(set(dd['atomic_numbers'].tolist()))
    if args.parent:
        parent=torch.load(ROOT/args.parent,map_location='cpu',weights_only=True)
        if parent['dataset_sha256']!=data_sha:raise ValueError('Parent/data mismatch')
        if parent['elements']!=elements:raise ValueError('Element mapping mismatch')
        for key in ['channels','p']:
            if parent['config'][key]!=getattr(args,key):raise ValueError('Parent model configuration mismatch')
        prefix=parent.get('total_updates',parent['step']+1)
        parent_sha=hashlib.sha256((ROOT/args.parent).read_bytes()).hexdigest()
    else:
        if args.arm!='local':raise ValueError('New residual arms need a local parent checkpoint')
        base=make_model(elements,args.channels,args.p,'local')
        parent={'config':{'variant':'local','channels':args.channels,'p':args.p},'elements':elements,'model_state_dict':base.state_dict()}
        prefix=0;parent_sha=None
    energy_fork=args.fork and parent.get('stage2') and parent['config']['arm'] in ['energy','local_quadratic','local_mlp']
    if args.fork and not energy_fork:raise ValueError('--fork requires a trained residual parent')
    if energy_fork:
        for key in ['arm','powers','analytic','switch','seed','order']:
            if parent['config'][key]!=getattr(args,key):raise ValueError('Fork architecture/order mismatch: '+key)
        model,local=reconstruct(parent)
    else:model,local=build_warm_model(parent,args.arm,args.seed,args.powers,not args.analytic,args.switch)
    configure_backend(model,args)
    device=torch.device(args.device);model=model.to(device)
    opt=make_optimizer(model,local,{} if energy_fork else parent,args.local_lr,args.head_lr)
    if energy_fork:
        opt.load_state_dict(parent['optimizer_state_dict'])
        opt.param_groups[0]['lr']=args.local_lr;opt.param_groups[1]['lr']=args.head_lr
        torch.set_rng_state(parent['torch_rng_state'].cpu())
        if device.type=='cuda' and parent['cuda_rng_states']:torch.cuda.set_rng_state_all([v.cpu() for v in parent['cuda_rng_states']])
    z=torch.tensor(dd['atomic_numbers'],device=device)
    relative_weights=None
    if args.relative_force_weight<0:raise ValueError('Nonnegative relative-force loss weight required')
    if args.relative_force_weight:
        from ase.data import atomic_masses
        labels=dd.get('component_ids')
        if labels is None or set(labels.tolist())!={0,1}:raise ValueError('Relative-force loss requires two fixed components')
        mass=atomic_masses[dd['atomic_numbers']];m0=mass[labels==0].sum();m1=mass[labels==1].sum()
        relative_weights=torch.tensor(np.where(labels==1,m0,-m1)/(m0+m1),device=device)
    anchors=choose_anchors(torch.tensor(dd['positions'][0]));groups=dd['atom_to_group'];residues=dd['group_to_residue']
    config={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}
    config.update(parent_sha256=parent_sha,parent_updates=prefix,anchors=list(map(int,anchors)),
                  dataset_sha256=data_sha,origin=[-32.,-32.,-32.],source_initialization_seed=args.seed+10000)
    run=Run(ROOT/args.output,'stage2_'+args.arm,config)
    records=[];history=[];best=float('inf');start_step=0
    def tree_for(x):
        if args.backend=='direct':return None
        if args.backend=='soft_support':
            return build_soft_hierarchy(x,groups,residues,anchors=anchors,spacing=args.spacing,levels=args.levels)
        extra={'origin':config['origin'],'root_width':args.spacing*2**args.levels,'max_depth':args.levels} if args.fixed_root else {}
        return build_hierarchy(x,groups,residues,anchors=anchors,leaf_size=1,**extra)
    def forward(index,training):
        x=torch.tensor(dd['positions'][index],device=device,requires_grad=True)
        graph=graph_from_arrays(x,z,elements)
        if args.arm=='local':out=model(graph,training=training,compute_force=True)
        else:out=model(graph,tree_for(x),training=training,compute_force=True)
        er=x.new_tensor(dd['energy_eV'][index]);fr=x.new_tensor(dd['forces_eV_A'][index])
        loss=((out['energy'].sum()-er)/len(z)).square()+.1*(out['forces']-fr).square().mean()
        if relative_weights is not None:
            collective_error=((out['forces']-fr)*relative_weights[:,None]).sum(0)
            loss=loss+args.relative_force_weight*collective_error.square().mean()
        return loss,out,er,fr
    def save_checkpoint(name,completed):
        value={'stage2':True,'config':config,'model_state_dict':model.state_dict(),'optimizer_state_dict':opt.state_dict(),
               'step':prefix+completed-1,'total_updates':prefix+completed,'additional_updates_completed':completed,
               'elements':elements,'energy_offset_eV':float(dd['energy_offset_eV']),'dataset_sha256':data_sha,
               'torch_rng_state':torch.get_rng_state(),'cuda_rng_states':torch.cuda.get_rng_state_all() if device.type=='cuda' else [],
               'best_force_rmse_meV_A':best,'validation_history':history,'training_records':records,
               'source_hashes':json.loads((run.path/'source_hashes.json').read_text())}
        atomic_checkpoint(run.path/name,value)
    def validate(completed):
        nonlocal best
        energies=[];forces=[];frame_records=[]
        model.eval()
        for index in valid:
            _,out,er,fr=forward(int(index),False)
            energies.append(float(out['energy'].detach().sum()-er))
            delta=(out['forces'].detach()-fr).cpu().numpy();forces.append(delta)
            frame_records.append({'original_frame':int(dd['original_frame_indices'][index]),
                                  'energy_error_eV':energies[-1],'force_rmse_eV_A':float(np.sqrt(np.square(delta).mean()))})
        metrics=error_metrics(energies,np.stack(forces),len(z))
        if 'component_ids' in dd:
            from ase.data import atomic_masses
            labels=dd['component_ids'];mass=atomic_masses[dd['atomic_numbers']]
            if set(labels.tolist())!={0,1}:raise ValueError('Relative-force metric needs two components')
            m0=float(mass[labels==0].sum());m1=float(mass[labels==1].sum())
            errors=np.stack(forces);f0=errors[:,labels==0].sum(1);f1=errors[:,labels==1].sum(1)
            relative=(m0*f1-m1*f0)/(m0+m1)
            metrics['relative_translation_force_rmse_meV_A']=float(np.sqrt(np.square(relative).mean())*1000)
            metrics['relative_translation_force_vector_rmse_meV_A']=float(np.sqrt(np.square(relative).sum(-1).mean())*1000)
        row={'additional_updates':completed,'total_updates':prefix+completed,'frames':len(valid),'metrics':metrics}
        history.append(row);run.save('validation_history.json',history)
        run.save(f'validation_{completed}.json',frame_records)
        score=metrics['force_component_rmse_meV_A']
        if score<best:
            best=score;save_checkpoint('best.pt',completed)
            np.savez_compressed(run.path/'best_errors.npz',energy_errors_eV=np.asarray(energies),force_errors_eV_A=np.stack(forces),original_frame_indices=dd['original_frame_indices'][valid])
        run.say(f'Validation at {completed}: F RMSE {score:.3f} meV/A')
        model.train();return row
    try:
        if args.resume:
            state=torch.load(ROOT/args.resume,map_location=device,weights_only=True)
            for key in ['arm','backend','powers','analytic','switch','seed','freeze','order','relative_force_weight']:
                if state['config'][key]!=config[key]:raise ValueError('Resume config mismatch: '+key)
            if state['dataset_sha256']!=data_sha:raise ValueError('Resume data mismatch')
            old_sources={k.replace('\\','/'):v for k,v in state['source_hashes'].items()}
            current_sources={k.replace('\\','/'):v for k,v in json.loads((run.path/'source_hashes.json').read_text()).items()}
            for key in ['biofmm/energy_residual.py','scripts/train_stage2.py']:
                if old_sources[key]!=current_sources[key]:raise ValueError('Resume scientific source changed: '+key)
            model.load_state_dict(state['model_state_dict']);opt.load_state_dict(state['optimizer_state_dict'])
            start_step=state['additional_updates_completed'];best=state['best_force_rmse_meV_A']
            records=state['training_records'];history=state['validation_history']
            torch.set_rng_state(state['torch_rng_state'].cpu())
            if device.type=='cuda' and state['cuda_rng_states']:torch.cuda.set_rng_state_all([v.cpu() for v in state['cuda_rng_states']])
            # Retain a valid baseline best in the new independent run directory.
            best_path=(ROOT/args.resume).with_name('best.pt')
            if best_path.exists():
                import shutil
                shutil.copy2(best_path,run.path/'best.pt')
                errors=best_path.with_name('best_errors.npz')
                if errors.exists():shutil.copy2(errors,run.path/'best_errors.npz')
        elif args.arm in ['energy','local_quadratic','local_mlp'] and not energy_fork:
            values=[]
            with torch.no_grad():
                for index in train[:args.calibration_frames]:
                    x=torch.tensor(dd['positions'][index],device=device)
                    graph=graph_from_arrays(x,z,elements)
                    _,_,norms=model.components(graph,tree_for(x),False);values.append(norms)
                scale=torch.stack(values).square().mean(0).sqrt()
                floor=scale.max()*1e-6+1e-30;model.scales.copy_(scale.clamp_min(floor))
            run.save('calibration.json',{'training_frames':min(args.calibration_frames,len(train)),'scales':model.scales.cpu().tolist()})
        if not args.resume:validate(0);save_checkpoint('last.pt',0)
        cached_epoch=None;order=None
        for step in range(start_step,args.steps):
            if time.perf_counter()-run.start>args.max_seconds:
                run.say('Training wall cap reached');break
            frozen=args.arm!='local' and step<args.freeze
            for parameter in local.values():parameter.requires_grad_(not frozen)
            global_step=prefix+step;epoch=global_step//len(train) if args.order=='epoch' else 0
            if epoch!=cached_epoch:
                order=torch.randperm(len(train),generator=torch.Generator().manual_seed(args.seed+100003*epoch)).tolist();cached_epoch=epoch
            index=int(train[order[global_step%len(train)]])
            opt.zero_grad(set_to_none=True);tick=time.perf_counter()
            loss,out,er,fr=forward(index,True);loss.backward()
            gradients=[p.grad for p in model.parameters() if p.grad is not None]
            finite=torch.stack([torch.isfinite(g).all() for g in gradients]).all()
            if not bool(finite):raise FloatingPointError('Nonfinite gradients')
            torch.nn.utils.clip_grad_norm_(model.parameters(),10);opt.step()
            if device.type=='cuda':torch.cuda.synchronize()
            records.append({'additional_step':step,'global_step':global_step,'original_frame':int(dd['original_frame_indices'][index]),
                            'loss':float(loss.detach()),'force_rmse_eV_A':float((out['forces'].detach()-fr).square().mean().sqrt()),
                            'energy_error_eV':float(abs(out['energy'].detach().sum()-er)),'local_frozen':frozen,'step_s':time.perf_counter()-tick})
            completed=step+1
            if completed%50==0:run.say(f'{completed}/{args.steps}: loss={records[-1]["loss"]:.6g}, {records[-1]["step_s"]:.3f} s')
            if completed%100==0:save_checkpoint('last.pt',completed);run.save('training.json',records)
            if completed in args.eval_at:validate(completed);save_checkpoint('last.pt',completed)
        completed=records[-1]['additional_step']+1 if records else start_step
        if not history or history[-1]['additional_updates']!=completed:validate(completed)
        save_checkpoint('last.pt',completed);run.save('training.json',records)
        run.finish({'scope':'Matched warm-start stage2; held-out test not evaluated','arm':args.arm,'backend':args.backend,
                    'completed':completed==args.steps,'additional_updates':completed,'requested_additional_updates':args.steps,
                    'total_updates':prefix+completed,'validation_history':history,'best_force_rmse_meV_A':best,
                    'test_set_evaluated':False,'parameters':sum(p.numel() for p in model.parameters()),
                    'peak_allocated_bytes':torch.cuda.max_memory_allocated() if device.type=='cuda' else None,
                    'readout_coefficients':model.coefficients.detach().cpu().tolist() if hasattr(model,'coefficients') else None})
    except BaseException:run.fail();raise


if __name__=='__main__':main()
