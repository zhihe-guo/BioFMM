"""Same learned weights, exact pairs versus three numerical tree backends."""
from pathlib import Path
import argparse,hashlib,json,sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from ase.data import atomic_masses
from scripts.train_stage2 import reconstruct
from scripts.evaluate_md22 import error_metrics
from scripts.run_utils import Run
from biofmm.mace_adapter import graph_from_arrays
from biofmm.hierarchy import choose_anchors,build_hierarchy
from biofmm.soft_hierarchy import build_soft_hierarchy


def relative_force_error(errors,dd):
    labels=dd['component_ids'];mass=atomic_masses[dd['atomic_numbers']]
    m0=mass[labels==0].sum();m1=mass[labels==1].sum()
    return (m0*errors[:,labels==1].sum(1)-m1*errors[:,labels==0].sum(1))/(m0+m1)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data',required=True);ap.add_argument('--checkpoint',required=True)
    ap.add_argument('--device',default='cuda');ap.add_argument('--frames',type=int,default=128)
    ap.add_argument('--split',choices=['train','valid'],default='valid');ap.add_argument('--p',type=int,default=3)
    ap.add_argument('--fixed-root',action='store_true')
    ap.add_argument('--backend-orders',type=int,nargs=4,metavar=('DIRECT','HARD','SMOOTH','SOFT'))
    ap.add_argument('--backends',nargs='+',default=['direct','hard','smooth_mac','soft_support'])
    ap.add_argument('--max-seconds',type=int,default=1800);ap.add_argument('--output',default='artifacts/frozen_compare')
    args=ap.parse_args();torch.set_default_dtype(torch.float64);torch.set_num_threads(1)
    checkpoint=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    data_sha=hashlib.sha256(Path(args.data).read_bytes()).hexdigest()
    if checkpoint['dataset_sha256']!=data_sha:raise ValueError('Data/checkpoint mismatch')
    arm=checkpoint['config']['arm']
    if arm not in ['local','energy']:raise ValueError('Local or energy checkpoint required')
    if arm=='local' and args.backends!=['direct']:raise ValueError('A local model has no FMM backend')
    if not args.backends or args.backends[0]!='direct':raise ValueError('Compute direct reference first')
    with np.load(args.data,allow_pickle=False) as archive:dd={k:archive[k] for k in archive.files}
    indices=dd[args.split+'_indices'][:args.frames]
    anchors=choose_anchors(torch.tensor(dd['positions'][0]));z=torch.tensor(dd['atomic_numbers'],device=args.device)
    config=dict(vars(args),checkpoint_sha256=hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest(),dataset_sha256=data_sha)
    run=Run(ROOT/args.output,'frozen_compare',config);rows=[];summary={};reference=None
    try:
        for backend in args.backends:
            order=args.p if args.backend_orders is None else dict(zip(['direct','hard','smooth_mac','soft_support'],args.backend_orders))[backend]
            cfg=dict(checkpoint['config'],backend=backend,p=order,fixed_root=args.fixed_root)
            model,_=reconstruct(dict(checkpoint,config=cfg),args.device);model.eval()
            for parameter in model.parameters():parameter.requires_grad_(False)
            for operator in getattr(model,'operators',[]):
                if hasattr(operator,'diagnostics'):operator.diagnostics=True
            predictions=[];energies=[];times=[];backend_rows=[]
            for number,index in enumerate(indices):
                if time.perf_counter()-run.start>args.max_seconds:raise TimeoutError('Frozen evaluation wall cap')
                if args.device=='cuda':torch.cuda.synchronize()
                start=time.perf_counter();x=torch.tensor(dd['positions'][index],device=args.device,requires_grad=True)
                if backend=='direct':tree=None
                elif backend=='soft_support':tree=build_soft_hierarchy(x,dd['atom_to_group'],dd['group_to_residue'],anchors=anchors,spacing=cfg['spacing'],levels=cfg['levels'])
                else:
                    extra={'origin':cfg['origin'],'root_width':cfg['spacing']*2**cfg['levels'],'max_depth':cfg['levels']} if args.fixed_root else {}
                    tree=build_hierarchy(x,dd['atom_to_group'],dd['group_to_residue'],anchors=anchors,leaf_size=1,**extra)
                graph=graph_from_arrays(x,z,checkpoint['elements'])
                out=model(graph,training=False,compute_force=True) if arm=='local' else model(graph,tree,training=False,compute_force=True)
                prediction=out['forces'].detach().cpu().numpy();energy=float(out['energy'].detach().sum())
                if args.device=='cuda':torch.cuda.synchronize()
                elapsed=time.perf_counter()-start
                if not np.isfinite(prediction).all() or not np.isfinite(energy):raise FloatingPointError('Nonfinite field')
                predictions.append(prediction);energies.append(energy);times.append(elapsed)
                row={'backend':backend,'original_frame':int(dd['original_frame_indices'][index]),'seconds':elapsed,
                    'residual_energy_eV':float(out.get('residual_energy',x.new_zeros(())).detach()),'stats':out.get('biofmm_stats',[])}
                rows.append(row);backend_rows.append(row)
                if (number+1)%8==0:run.say(f'{backend}: {number+1}/{len(indices)}, {elapsed:.3f}s/frame');run.save('rows.json',rows)
            predictions=np.stack(predictions);energies=np.asarray(energies)
            errors=predictions-dd['forces_eV_A'][indices];ee=energies-dd['energy_eV'][indices]
            metrics=error_metrics(ee,errors,len(z));relative=relative_force_error(errors,dd)
            metrics['relative_translation_force_rmse_meV_A']=float(np.sqrt(np.square(relative).mean())*1000)
            if reference is None:reference=(energies,predictions,metrics)
            numerical=predictions-reference[1];numerical_rmse=float(np.sqrt(np.square(numerical).mean())*1000)
            metrics.update(numerical_force_rmse_meV_A=numerical_rmse,numerical_energy_rmse_meV=float(np.sqrt(np.square(energies-reference[0]).mean())*1000),
                numerical_to_QM_force_error=numerical_rmse/reference[2]['force_component_rmse_meV_A'],
                whole_QM_force_error_relative_to_direct=metrics['force_component_rmse_meV_A']/reference[2]['force_component_rmse_meV_A'])
            summary[backend]={'metrics':metrics,'expansion_order':order,'frames':len(indices),'median_seconds_after_first_2':float(np.median(times[2:] or times)),
                'far_blocks_range':[min(sum(s['far_blocks'] for s in r['stats']) for r in backend_rows),max(sum(s['far_blocks'] for s in r['stats']) for r in backend_rows)],
                'numerical_gate_passed':numerical_rmse<=.1*reference[2]['force_component_rmse_meV_A'] and metrics['whole_QM_force_error_relative_to_direct']<=1.02}
            np.savez_compressed(run.path/(backend+'_errors.npz'),energy_errors_eV=ee,force_errors_eV_A=errors,
                numerical_force_errors_eV_A=numerical,relative_force_errors_eV_A=relative,original_frame_indices=dd['original_frame_indices'][indices])
            run.save('partial_summary.json',summary);del model
        run.save('rows.json',rows);run.finish({'scope':'Frozen learned-model numerical and QM validation; no test set used',
            'completed':True,'split':args.split,'results':summary,'readout_coefficients':checkpoint['model_state_dict']['coefficients'].tolist() if arm=='energy' else None,'test_set_evaluated':False})
    except BaseException:run.fail();raise


if __name__=='__main__':main()
