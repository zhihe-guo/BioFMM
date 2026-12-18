"""Short, bounded NVE diagnostics for a frozen MD22 checkpoint (not QM validation).

Use the same validation slot and velocity seed across variants. Energies retain
the training-only centering constant, which does not affect dynamics or drift.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import time


class ExactPairOperator:
    """Independent directed-pair evaluation of the same learned radial/CG kernel."""
    def evaluate(self,x,q,tree=None,gate=None,return_stats=False,return_field=False,transport=None):
        import torch
        from biofmm.reference import COULOMB
        if q.ndim==1:q=q[:,None]
        ii=torch.arange(len(x),device=x.device).repeat_interleave(len(x))
        jj=torch.arange(len(x),device=x.device).repeat(len(x))
        valid=ii!=jj;ii=ii[valid];jj=jj[valid]
        delta=x[ii]-x[jj];distance=delta.square().sum(-1).sqrt()
        scale=gate(distance) if gate is not None else torch.ones_like(q[jj])
        source=scale*q[jj]
        if transport is not None:source=transport(source[:,None,:],delta)[:,0,:]
        field=torch.zeros_like(q).index_add(0,ii,source/distance[:,None])
        result=COULOMB*field if return_field else .5*COULOMB*(q*field).sum()
        stats={'nodes':0,'far_blocks':0,'near_blocks':1,'direct_pairs':len(ii)//2,
               'directed_pairs':len(ii),'tree_id':'exact_pairs','all_near_fastpath':False}
        return (result,stats) if return_stats else result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project',type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--data',default='artifacts/data/md22_ala3_pilot.npz')
    parser.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    parser.add_argument('--evaluator',choices=['native','exact_pairs'],default='native')
    parser.add_argument('--backend',choices=['direct','hard','smooth_mac','soft_support'])
    parser.add_argument('--expansion-order',type=int)
    parser.add_argument('--spacing',type=float);parser.add_argument('--levels',type=int)
    parser.add_argument('--fixed-root',action='store_true')
    parser.add_argument('--initial-slot',type=int,choices=[0,1,2],default=0)
    parser.add_argument('--initial-split',choices=['train','valid'],default='valid')
    parser.add_argument('--velocity-seed',type=int,default=1729)
    parser.add_argument('--temperature-K',type=float,default=300.)
    parser.add_argument('--dt-fs',type=float,default=.5)
    parser.add_argument('--steps',type=int,default=200)
    parser.add_argument('--max-seconds',type=int,default=300)
    parser.add_argument('--output',default='artifacts/server/nve_pilot')
    args=parser.parse_args()
    if args.steps<1 or args.dt_fs<=0 or args.temperature_K<=0 or args.max_seconds<=0:
        raise ValueError('Positive integration parameters required')
    root=args.project.resolve();sys.path.insert(0,str(root))
    import numpy as np
    import torch
    from ase import Atoms,units
    from ase.calculators.calculator import Calculator,all_changes
    from ase.md.verlet import VelocityVerlet
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution,Stationary
    from scripts.train_md22 import make_model
    from scripts.run_utils import Run
    from biofmm.hierarchy import choose_anchors,build_hierarchy
    from biofmm.soft_hierarchy import build_soft_hierarchy
    from biofmm.mace_adapter import graph_from_arrays
    torch.set_default_dtype(torch.float64);torch.set_num_threads(1)
    device=torch.device(args.device)
    checkpoint_path=root/args.checkpoint
    checkpoint=torch.load(checkpoint_path,map_location='cpu',weights_only=True)
    cfg=dict(checkpoint['config']);stage2=checkpoint.get('stage2',False)
    variant=cfg['arm'] if stage2 else cfg['variant']
    backend=args.backend or (cfg['backend'] if stage2 else variant)
    if stage2:
        if variant not in ['local','energy']:raise ValueError('Stage2 NVE supports local and energy arms')
        cfg['backend']=backend
        cfg['fixed_root']=args.fixed_root or cfg.get('fixed_root',False)
        for arg,key in [('expansion_order','p'),('spacing','spacing'),('levels','levels')]:
            value=getattr(args,arg)
            if value is not None:cfg[key]=value
        if args.evaluator=='exact_pairs':cfg['backend']=backend='direct'
    elif args.backend or args.expansion_order or args.spacing or args.levels:
        raise ValueError('Numerical overrides require a stage2 checkpoint')
    torch.manual_seed(cfg['seed'])
    data_path=root/args.data;data_sha=hashlib.sha256(data_path.read_bytes()).hexdigest()
    if data_sha!=checkpoint['dataset_sha256']:raise ValueError('Checkpoint/data mismatch')
    with np.load(data_path,allow_pickle=False) as data:dd={key:data[key] for key in data.files}
    elements=sorted(set(dd['atomic_numbers'].tolist()))
    if elements!=checkpoint['elements']:raise ValueError('Element mapping mismatch')
    anchors=choose_anchors(torch.tensor(dd['positions'][0]))
    if stage2:
        from scripts.train_stage2 import reconstruct
        model,_=reconstruct(dict(checkpoint,config=cfg),device)
    else:
        model=make_model(elements,cfg['channels'],cfg['p'],variant).to(device)
        model.load_state_dict(checkpoint['model_state_dict'],strict=True)
    model.eval()
    for parameter in model.parameters():parameter.requires_grad_(False)
    if args.evaluator=='exact_pairs' and not stage2:
        if variant=='local':raise ValueError('A local checkpoint has no learned pair branch')
        model.backbone.products[0].fmm=ExactPairOperator()
    indices=dd[args.initial_split+'_indices'];index=int(indices[[0,len(indices)//2,len(indices)-1][args.initial_slot]])
    atoms=Atoms(numbers=dd['atomic_numbers'],positions=dd['positions'][index],pbc=False)
    MaxwellBoltzmannDistribution(atoms,temperature_K=args.temperature_K,rng=np.random.RandomState(args.velocity_seed))
    Stationary(atoms,preserve_temperature=True)
    initial_payload=np.concatenate([atoms.positions.ravel(),atoms.get_velocities().ravel(),atoms.get_masses()])
    config={key:str(value) if isinstance(value,Path) else value for key,value in vars(args).items()}
    config.update(variant=variant,backend=backend,model_config=cfg,checkpoint_step_zero_based=checkpoint['step'],dataset_sha256=data_sha,
                  checkpoint_sha256=hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
                  driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  initial_original_frame=int(dd['original_frame_indices'][index]),
                  initial_state_array_sha256=hashlib.sha256(initial_payload.astype('<f8').tobytes()).hexdigest(),
                  anchors=list(map(int,anchors)),energy_offset_training_eV=checkpoint['energy_offset_eV'],
                  potential_energy_convention='training-centered eV',thermostat=False,constraints=False)
    run=Run(root/args.output,'nve_'+variant+('_exact_pairs' if args.evaluator=='exact_pairs' else ''),config)
    calls=[]
    class PilotCalculator(Calculator):
        implemented_properties=['energy','forces']
        def calculate(self,atoms=None,properties=('energy','forces'),system_changes=all_changes):
            super().calculate(atoms,properties,system_changes)
            if np.any(self.atoms.pbc) or not np.array_equal(self.atoms.numbers,dd['atomic_numbers']):
                raise ValueError('Pilot requires nonperiodic fixed atom ordering')
            if device.type=='cuda':torch.cuda.synchronize()
            start=time.perf_counter()
            with torch.enable_grad():
                x=torch.tensor(self.atoms.positions,device=device,requires_grad=True)
                z=torch.tensor(self.atoms.numbers,device=device)
                graph=graph_from_arrays(x,z,elements)
                if variant=='local':out=model(graph,training=False,compute_force=True)
                else:
                    hard_extra=({'origin':cfg['origin'],'root_width':cfg['spacing']*2**cfg['levels'],'max_depth':cfg['levels']}
                                if stage2 and cfg.get('fixed_root',False) else {})
                    tree=(None if args.evaluator=='exact_pairs' or (stage2 and backend=='direct') else
                          build_soft_hierarchy(x,dd['atom_to_group'],dd['group_to_residue'],anchors=anchors,
                              spacing=cfg.get('spacing',1.5),levels=cfg.get('levels',6))
                          if backend=='soft_support' else build_hierarchy(x,dd['atom_to_group'],dd['group_to_residue'],anchors=anchors,leaf_size=1,**hard_extra))
                    out=model(graph,tree,training=False,compute_force=True)
                energy=float(out['energy'].detach().sum());forces=out['forces'].detach().cpu().numpy()
            if device.type=='cuda':torch.cuda.synchronize()
            if not np.isfinite(energy) or not np.isfinite(forces).all():raise FloatingPointError('Nonfinite MD prediction')
            self.results={'energy':energy,'forces':forces}
            edges=graph['edge_index'].detach().cpu().numpy()
            stat=out.get('biofmm_stats',{})
            if isinstance(stat,list):
                stat={'tree_id':stat[0]['tree_id'],'far_blocks':sum(s['far_blocks'] for s in stat),'near_blocks':sum(s['near_blocks'] for s in stat)}
            schedule=([getattr(fmm,'md_schedule_id',None) for fmm in model.operators] if stage2 and variant=='energy' else
                      getattr(model.backbone.products[0].fmm,'md_schedule_id',None) if variant!='local' else None)
            if isinstance(schedule,list):schedule=hashlib.sha256(json.dumps(schedule).encode()).hexdigest()[:16]
            calls.append({'inference_s':time.perf_counter()-start,'tree_id':stat.get('tree_id'),
                          'far_blocks':stat.get('far_blocks',0),'near_blocks':stat.get('near_blocks',0),
                          'schedule_id':schedule,'local_edge_id':hashlib.sha256(edges.astype('<i8').tobytes()).hexdigest()[:16]})
    if variant!='local' and args.evaluator=='native' and backend!='direct':
        fmms=model.operators if stage2 else [model.backbone.products[0].fmm]
        for fmm in fmms:
          interaction_fn=fmm.interactions
          def record_interactions(tree,centers,radii,fn=interaction_fn,owner=fmm):
            far,near=fn(tree,centers,radii)
            schedule=(far.pairs if hasattr(far,'pairs') else [list(v[:2]) for v in far],
                      near.pairs if hasattr(near,'pairs') else [list(v[:2]) for v in near])
            owner.md_schedule_id=hashlib.sha256(json.dumps(schedule,separators=(',',':')).encode()).hexdigest()[:16]
            return far,near
          fmm.interactions=record_interactions
    atoms.calc=PilotCalculator()
    np.savez_compressed(run.path/'initial_state.npz',positions_A=atoms.positions,velocities_ase=atoms.get_velocities(),
                        atomic_numbers=atoms.numbers,masses_amu=atoms.get_masses())
    dynamics=VelocityVerlet(atoms,args.dt_fs*units.fs,logfile=None)
    rows=[];trajectory_positions=[];trajectory_velocities=[];complete=False;stop_reason=None
    stream=(run.path/'trace.csv').open('w',newline='',encoding='utf-8')
    writer=None
    def observe():
        nonlocal writer
        energy=atoms.get_potential_energy();kinetic=atoms.get_kinetic_energy()
        positions=atoms.positions
        distances=np.linalg.norm(positions[:,None,:]-positions[None,:,:],axis=-1)
        distances[np.diag_indices(len(atoms))]=np.inf
        stat=calls[-1]
        row={'step':dynamics.nsteps,'time_ps':dynamics.nsteps*args.dt_fs/1000,
             'potential_centered_eV':energy,'kinetic_eV':kinetic,'total_centered_eV':energy+kinetic,
             'temperature_K_3Nminus3':2*kinetic/((3*len(atoms)-3)*units.kB),
             'minimum_distance_A':float(distances.min()),'inference_s':stat['inference_s'],
             'tree_id':stat['tree_id'],'schedule_id':stat['schedule_id'],'local_edge_id':stat['local_edge_id'],
             'far_blocks':stat['far_blocks'],'near_blocks':stat['near_blocks']}
        if writer is None:writer=csv.DictWriter(stream,fieldnames=list(row));writer.writeheader()
        writer.writerow(row);stream.flush();rows.append(row)
        trajectory_positions.append(atoms.positions.copy());trajectory_velocities.append(atoms.get_velocities().copy())
        if not np.isfinite(row['total_centered_eV']):raise FloatingPointError('Nonfinite total energy')
        if row['minimum_distance_A']<.5:raise RuntimeError('Minimum-distance guard reached')
        if row['temperature_K_3Nminus3']>3000:raise RuntimeError('Temperature guard reached')
    def save_state():
        np.savez_compressed(run.path/'last_state.npz',positions_A=atoms.positions,velocities_ase=atoms.get_velocities(),
                            completed_steps=dynamics.nsteps,dt_fs=args.dt_fs,checkpoint_sha256=config['checkpoint_sha256'])
    try:
        observe()
        for step in range(args.steps):
            if time.perf_counter()-run.start>args.max_seconds:
                stop_reason='wall_time_cap';break
            dynamics.run(1);observe()
            if dynamics.nsteps%100==0:save_state();run.say(f'Step {dynamics.nsteps}/{args.steps}')
        complete=dynamics.nsteps==args.steps
        times=np.asarray([r['time_ps'] for r in rows]);energies=np.asarray([r['total_centered_eV'] for r in rows])
        slope,intercept=np.polyfit(times,energies,1)
        residual=energies-(slope*times+intercept)
        events={key:sum(a[key]!=b[key] for a,b in zip(rows,rows[1:])) for key in ('tree_id','schedule_id','local_edge_id')}
        run.save('force_calls.json',calls)
        run.finish({'scope':'Short dynamics diagnostic of a fixed-step pilot model; not QM accuracy or convergence evidence',
                    'variant':variant,'evaluator':args.evaluator,'completed':complete,'completed_steps':dynamics.nsteps,'requested_steps':args.steps,
                    'physical_time_ps':dynamics.nsteps*args.dt_fs/1000,'stop_reason':stop_reason,
                    'drift_microeV_atom_ps':float(slope*1e6/len(atoms)),
                    'detrended_rms_meV_atom':float(np.sqrt(np.mean(residual**2))*1000/len(atoms)),
                    'energy_range_meV_atom':float(np.ptp(energies)*1000/len(atoms)),
                    'total_energy_change_meV_atom':float((energies[-1]-energies[0])*1000/len(atoms)),
                    'events':events,'force_calls':len(calls),'initial_state_array_sha256':config['initial_state_array_sha256'],
                    'median_inference_s_after_first_10':float(np.median([c['inference_s'] for c in calls[10:] or calls]))})
    except BaseException:
        run.fail();raise
    finally:
        save_state();stream.close()
        if rows:
            np.savez_compressed(run.path/'trajectory.npz',positions_A=np.stack(trajectory_positions),
                velocities_ase=np.stack(trajectory_velocities),time_ps=np.asarray([r['time_ps'] for r in rows]),
                atomic_numbers=atoms.numbers,masses_amu=atoms.get_masses(),checkpoint_sha256=config['checkpoint_sha256'])


if __name__=='__main__':main()
