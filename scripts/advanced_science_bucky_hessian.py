"""CUDA replay of archived Bucky events, with Cartesian Hessian subblocks."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch


BACKENDS = ('direct', 'hard', 'smooth_mac', 'soft_support')
EPSILONS_A = (1e-3, 1e-4, 1e-5)


def digest(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def dump(path, value):
    temporary = path.with_suffix('.writing')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    temporary.replace(path)


def archived_protocol(event_dir, source, data, checkpoint):
    config = json.loads((event_dir/'config.json').read_text())
    events = json.loads((event_dir/'events.json').read_text())
    recorded = json.loads((event_dir/'source_hashes.json').read_text())
    assert digest(checkpoint) == config['checkpoint_sha256']
    assert config['fixed_root'] and config['backend_orders'] == [0,5,5,0]
    dependencies = {k:v for k,v in recorded.items() if k.startswith('biofmm/') or k in (
        'scripts/train_stage2.py','scripts/train_md22.py')}
    assert dependencies and all(digest(source/k)==v for k,v in dependencies.items()), 'Use the original frozen event implementation'
    archive = np.load(data, allow_pickle=False)
    dataset = {k:archive[k] for k in archive.files}
    archive.close()
    slot = config['training_slot']
    training = dataset['train_indices']
    frame = int(training[[0,len(training)//2,len(training)-1][slot]])
    assert int(dataset['original_frame_indices'][frame])==config['original_frame']
    event = next(row for row in events if row['kind']=='hard_tree' and row['found'])
    direction = np.asarray(config['path_direction_A_per_A'], dtype=np.float64)
    center = dataset['positions'][frame]+event['center_A']*direction
    return config, dependencies, dataset, center, direction


def select_interface_atoms(center, components, per_side):
    a,b = (np.flatnonzero(components==k) for k in (0,1))
    distance = np.linalg.norm(center[a,None,:]-center[None,b,:],axis=-1)
    # Choose by distance across the interface and break distance ties by atom ID.
    return np.concatenate([ids[np.lexsort((ids, score))[:per_side]] for ids,score in (
        (a,distance.min(axis=1)),(b,distance.min(axis=0)))])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('source','data','checkpoint','event-dir','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--pilot', action='store_true')
    parser.add_argument('--direction-only', action='store_true')
    parser.add_argument('--soft-order', type=int, choices=range(6), help='Override only Soft order for sensitivity analysis')
    parser.add_argument('--backend', choices=BACKENDS, help='Run a single backend for a targeted comparison')
    parser.add_argument('--max-seconds', type=int, default=7200)
    args = parser.parse_args()
    assert args.output.resolve().is_relative_to((Path(__file__).resolve().parents[1] / 'artifacts').resolve())
    assert torch.cuda.is_available()
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(min(.98, 20*2**30/torch.cuda.get_device_properties(0).total_memory))
    started = time.monotonic()

    def check_budget():
        if time.monotonic()-started > args.max_seconds:
            raise TimeoutError('Hessian replay reached its wall-clock budget')

    sys.path.insert(0,str(args.source.resolve()))
    from biofmm.hierarchy import choose_anchors, build_hierarchy
    from biofmm.mace_adapter import graph_from_arrays
    from biofmm.soft_hierarchy import build_soft_hierarchy
    from scripts.train_stage2 import reconstruct

    config, dependencies, data, center, path_direction = archived_protocol(args.event_dir,args.source,args.data,args.checkpoint)
    state = torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    assert state['dataset_sha256'] == digest(args.data)
    cfg = state['config']
    anchors = choose_anchors(torch.tensor(data['positions'][0]))
    z=torch.as_tensor(data['atomic_numbers'], dtype=torch.long, device='cuda')
    direction=torch.as_tensor(path_direction,device='cuda')
    chem=(data['atom_to_group'],data['group_to_residue'])
    atoms=select_interface_atoms(center,data['component_ids'],2 if args.pilot else 15)
    dofs=(3*atoms[:,None]+np.arange(3)).reshape(-1)
    columns=torch.as_tensor(dofs,device='cuda')
    epsilons=(1e-4,) if args.pilot else EPSILONS_A
    receipt={'completed':False,'protocol':config,'operator_source_sha256':dependencies,'arguments':vars(args)|{
             name:str(getattr(args,name)) for name in ('source','data','checkpoint','event_dir','output')},
             'data_sha256':digest(args.data),'chosen_atoms':atoms.tolist(),'checkpoint_sha256':digest(args.checkpoint),
             'selection':'Nearest inter-component distances at archived event center, 15 per group (2 per group in pilot)',
             'gpu':torch.cuda.get_device_name(),'torch':torch.__version__,'trials':[]}
    dump(output/'status.json',receipt)

    def build_tree(x, backend):
        if backend=='direct':
            return None
        if backend=='soft_support':
            return build_soft_hierarchy(x,*chem,anchors=anchors,spacing=cfg['spacing'],levels=cfg['levels'])
        return build_hierarchy(x,*chem,anchors=anchors,leaf_size=1,origin=cfg['origin'],
                               root_width=cfg['spacing']*2**cfg['levels'],max_depth=cfg['levels'])

    for backend,order in zip(BACKENDS,config['backend_orders'],strict=True):
        if args.backend and backend != args.backend:
            continue
        if backend == 'soft_support' and args.soft_order is not None:
            order = args.soft_order
        model,_=reconstruct(dict(state,config=dict(cfg,backend=backend,p=order)), 'cuda')
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)

        def force(position, create_graph):
            check_budget()
            x=position.detach().clone().requires_grad_(True)
            tree=build_tree(x,backend)
            graph=graph_from_arrays(x,z,state['elements'])
            out=model(graph,tree,training=create_graph,compute_force=True)
            record={'tree_id':out['biofmm_stats'][0]['tree_id'],
                    'local_edge_sha256':hashlib.sha256(graph['edge_index'].detach().cpu().numpy().tobytes()).hexdigest(),
                    'far_blocks':[v['far_blocks'] for v in out['biofmm_stats']],
                    'schedule_ids':[v.get('schedule_id') for v in out['biofmm_stats']]}
            return x,out['forces'],record

        for eps in epsilons:
            records=[]
            matrices=[]
            for sign in (-1,1):
                before=time.monotonic()
                position=torch.as_tensor(center+sign*eps*path_direction,device='cuda')
                x,f,record=force(position,True)
                curvature=-torch.autograd.grad((f*direction).sum(),x,retain_graph=not args.direction_only)[0]
                record['directional_E_curvature_eV_A2']=float((curvature*direction).sum())
                if not args.direction_only:
                    rows=[]
                    for j,index in enumerate(dofs):
                        check_budget()
                        grad=torch.autograd.grad(-f.flatten()[int(index)],x,retain_graph=j<len(dofs)-1)[0]
                        rows.append(grad.flatten().index_select(0,columns).detach().cpu().numpy())
                    h=np.asarray(rows)
                    assert np.isfinite(h).all()
                    matrices.append(h)
                    record['symmetry_max_eV_A2']=float(np.max(np.abs(h-h.T)))
                    record['symmetry_relative']=float(np.linalg.norm(h-h.T)/max(np.linalg.norm(h),1e-20))
                    del x,f,curvature
                    if args.pilot or eps==1e-4:
                        checks=[]
                        for step in (eps/20,eps/100):
                            shift=torch.zeros_like(position)
                            shift.flatten()[int(dofs[0])]=step
                            _,fp,rp=force(position+shift,False)
                            _,fm,rm=force(position-shift,False)
                            fd=(-(fp-fm)/(2*step)).flatten().index_select(0,columns).detach().cpu().numpy()
                            masks=('tree_id','schedule_ids','local_edge_sha256')
                            checks.append({'step_A':step,'same_signatures':all(rp[k]==record[k]==rm[k] for k in masks),
                                           'max_abs_eV_A2':float(np.max(np.abs(fd-h[:,0]))),
                                           'relative':float(np.linalg.norm(fd-h[:,0])/max(np.linalg.norm(h[:,0]),1e-20))})
                        record['force_fd_checks']=checks
                record.update(sign=sign,seconds=time.monotonic()-before)
                records.append(record)
            if backend in ('hard','smooth_mac'):
                assert records[0]['tree_id']!=records[1]['tree_id'], 'Archived tree event did not replay'
            trial={'backend':backend,'polynomial_order':order,'epsilon_A':eps,'sides':records}
            if matrices:
                delta=matrices[1]-matrices[0]
                blocks=np.linalg.norm(delta.reshape(len(atoms),3,len(atoms),3),axis=(1,3))
                path=output/f'{backend}_eps{eps:.0e}.npz'
                np.savez_compressed(path, atom_indices=atoms, hessian_minus_eV_A2=matrices[0],
                                    hessian_plus_eV_A2=matrices[1], delta_blocks_eV_A2=blocks)
                trial.update(matrix=path.name, matrix_sha256=digest(path), max_block_eV_A2=float(blocks.max()),
                             delta_frobenius_eV_A2=float(np.linalg.norm(delta)))
            receipt['trials'].append(trial)
            dump(output/'status.json',receipt)
            print(backend,eps,records[0]['seconds'],records[1]['seconds'],flush=True)
        del model
        torch.cuda.empty_cache()
    receipt.update(completed=True, elapsed_seconds=time.monotonic()-started)
    dump(output/'status.json',receipt)


if __name__=='__main__':
    main()
