"""Evaluate a trusted pilot checkpoint on a named frozen split, with raw predictions.

--project permits running this evaluator outside a frozen experiment source tree.
No test split is used by default; force metrics pool all Cartesian components.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time


def error_metrics(energy_error, force_error, atoms):
    import numpy as np
    energy_error=np.asarray(energy_error,dtype=float)
    force_error=np.asarray(force_error,dtype=float)
    if not np.isfinite(energy_error).all() or not np.isfinite(force_error).all():
        raise FloatingPointError('Nonfinite predictions or labels')
    return {'energy_mae_meV_atom':float(np.abs(energy_error).mean()*1000/atoms),
            'energy_rmse_meV_atom':float(np.sqrt(np.square(energy_error).mean())*1000/atoms),
            'force_component_mae_meV_A':float(np.abs(force_error).mean()*1000),
            'force_component_rmse_meV_A':float(np.sqrt(np.square(force_error).mean())*1000),
            'force_vector_error_p95_meV_A':float(np.quantile(np.linalg.norm(force_error,axis=-1),.95)*1000)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project',type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--data',default='artifacts/data/md22_ala3_pilot.npz')
    parser.add_argument('--split',choices=['train','valid','test'],default='valid')
    parser.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    parser.add_argument('--operator',choices=['native','exact_pairs','zero_gain'],default='native')
    parser.add_argument('--max-seconds',type=int,default=600)
    parser.add_argument('--output',default='artifacts/server/evaluation')
    args=parser.parse_args()
    root=args.project.resolve();sys.path.insert(0,str(root))
    import numpy as np
    import torch
    from scripts.run_utils import Run
    from scripts.train_md22 import make_model
    from biofmm.hierarchy import choose_anchors,build_hierarchy
    from biofmm.soft_hierarchy import build_soft_hierarchy
    from biofmm.mace_adapter import graph_from_arrays
    torch.set_default_dtype(torch.float64);torch.set_num_threads(1)
    device=torch.device(args.device)
    checkpoint_path=root/args.checkpoint
    checkpoint=torch.load(checkpoint_path,map_location='cpu',weights_only=True)
    cfg=checkpoint['config']
    torch.manual_seed(cfg['seed'])
    data_path=root/args.data;data_sha=hashlib.sha256(data_path.read_bytes()).hexdigest()
    if data_sha!=checkpoint['dataset_sha256']:raise ValueError('Checkpoint/data hash mismatch')
    with np.load(data_path,allow_pickle=False) as data:dd={key:data[key] for key in data.files}
    elements=sorted(set(dd['atomic_numbers'].tolist()))
    if elements!=checkpoint['elements']:raise ValueError('Element mapping mismatch')
    anchors=choose_anchors(torch.tensor(dd['positions'][0]))
    model=make_model(elements,cfg['channels'],cfg['p'],cfg['variant']).to(device)
    model.load_state_dict(checkpoint['model_state_dict'],strict=True);model.eval()
    operator_script_sha=None
    if args.operator!='native':
        if cfg['variant']=='local':raise ValueError('A local checkpoint has no pair branch to ablate')
        if args.operator=='zero_gain':
            with torch.no_grad():model.backbone.products[0].gain.zero_()
        else:
            import trained_nve
            model.backbone.products[0].fmm=trained_nve.ExactPairOperator()
            operator_script_sha=hashlib.sha256(Path(trained_nve.__file__).read_bytes()).hexdigest()
    z=torch.tensor(dd['atomic_numbers'],device=device)
    config={key:str(value) if isinstance(value,Path) else value for key,value in vars(args).items()}
    config.update(checkpoint_sha256=hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),dataset_sha256=data_sha,
                  variant=cfg['variant'],checkpoint_step_zero_based=checkpoint['step'],
                  evaluator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  operator_script_sha256=operator_script_sha,
                  anchors=list(map(int,anchors)),energy_offset_eV=checkpoint['energy_offset_eV'])
    run=Run(root/args.output,'evaluate_'+cfg['variant']+('_'+args.operator if args.operator!='native' else ''),config)
    try:
        energies=[];forces=[];records=[]
        indices=dd[args.split+'_indices']
        for index in indices:
            if time.perf_counter()-run.start>args.max_seconds:raise TimeoutError('Evaluation incomplete; do not compare partial metrics')
            if device.type=='cuda':torch.cuda.synchronize()
            start=time.perf_counter()
            x=torch.tensor(dd['positions'][index],device=device,requires_grad=True)
            graph=graph_from_arrays(x,z,elements)
            if cfg['variant']=='local':out=model(graph,training=False,compute_force=True)
            else:
                tree=(None if args.operator=='exact_pairs' else build_soft_hierarchy(x,dd['atom_to_group'],dd['group_to_residue'],anchors=anchors)
                      if cfg['variant']=='soft_support' else build_hierarchy(x,dd['atom_to_group'],dd['group_to_residue'],anchors=anchors,leaf_size=1))
                out=model(graph,tree,training=False,compute_force=True)
            if device.type=='cuda':torch.cuda.synchronize()
            inference_s=time.perf_counter()-start
            energy=float(out['energy'].detach().sum());force=out['forces'].detach().cpu().numpy()
            energies.append(energy);forces.append(force)
            records.append({'original_frame':int(dd['original_frame_indices'][index]),'inference_s':inference_s,
                            'biofmm_stats':out.get('biofmm_stats')})
            if len(records)%16==0:run.say(f'Evaluated {len(records)}/{len(indices)}')
        e=np.asarray(energies);f=np.stack(forces)
        metrics=error_metrics(e-dd['energy_eV'][indices],f-dd['forces_eV_A'][indices],len(z))
        np.savez_compressed(run.path/'predictions.npz',original_frame_indices=dd['original_frame_indices'][indices],
                            predicted_centered_energy_eV=e,reference_centered_energy_eV=dd['energy_eV'][indices],
                            predicted_forces_eV_A=f,reference_forces_eV_A=dd['forces_eV_A'][indices])
        run.save('frames.json',records)
        run.finish({'scope':'Fixed-step pilot checkpoint; validation is for development, not an independent test result',
                    'variant':cfg['variant'],'operator':args.operator,'split':args.split,'frames':len(indices),'atoms':len(z),
                    'metrics':metrics,'test_set_evaluated':args.split=='test',
                    'median_energy_force_inference_s_after_first_10':float(np.median([r['inference_s'] for r in records[10:] or records])),
                    'far_blocks_range':([min(r['biofmm_stats']['far_blocks'] for r in records),max(r['biofmm_stats']['far_blocks'] for r in records)]
                                         if cfg['variant']!='local' else None)})
    except BaseException:
        run.fail();raise


if __name__=='__main__':main()
