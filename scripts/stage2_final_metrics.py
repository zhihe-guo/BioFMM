"""Fixed-last-checkpoint forces and training-only constant energy calibration."""
from pathlib import Path
import argparse,hashlib,json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from scripts.train_stage2 import reconstruct
from scripts.run_utils import Run
from scripts.evaluate_md22 import error_metrics
from scripts.stage2_component_metrics import compute
from biofmm.mace_adapter import graph_from_arrays


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--data',required=True);ap.add_argument('--run-root',required=True)
    ap.add_argument('--variants',nargs='+',default=['local_original','local_collective','energy_collective'])
    ap.add_argument('--updates',type=int,default=7000)
    ap.add_argument('--output',required=True);args=ap.parse_args();torch.set_default_dtype(torch.float64);torch.set_num_threads(1)
    with np.load(args.data,allow_pickle=False) as archive:dd={k:archive[k] for k in archive.files}
    run=Run(ROOT/args.output,'final_metrics',vars(args));result={};data_sha=hashlib.sha256(Path(args.data).read_bytes()).hexdigest()
    try:
        for variant in args.variants:
            paths=list(Path(args.run_root,variant).glob('*/last.pt'))
            if len(paths)!=1:raise ValueError('Expected a unique fixed last checkpoint')
            path=paths[0];state=torch.load(path,map_location='cpu',weights_only=True)
            if state['dataset_sha256']!=data_sha:raise ValueError('Data mismatch')
            if state['total_updates']!=args.updates:raise ValueError('Checkpoint differs from the fixed update budget')
            evaluation=dict(state,config=dict(state['config'],backend='direct'))
            model,_=reconstruct(evaluation);model.eval();z=torch.tensor(dd['atomic_numbers'])
            for parameter in model.parameters():parameter.requires_grad_(False)
            def forward(index,force):
                x=torch.tensor(dd['positions'][index],requires_grad=force);graph=graph_from_arrays(x,z,state['elements'])
                return model(graph,training=False,compute_force=force) if state['config']['arm']=='local' else model(graph,None,training=False,compute_force=force)
            train_errors=[]
            with torch.no_grad():
                for index in dd['train_indices']:
                    out=forward(int(index),False);train_errors.append(float(out['energy'].sum())-float(dd['energy_eV'][index]))
            offset=float(np.mean(train_errors));ee=[];ff=[]
            for index in dd['valid_indices']:
                out=forward(int(index),True);ee.append(float(out['energy'].detach().sum())-float(dd['energy_eV'][index]))
                ff.append(out['forces'].detach().numpy()-dd['forces_eV_A'][index])
            ee=np.asarray(ee);ff=np.stack(ff);error_path=run.path/(variant+'_errors.npz')
            np.savez_compressed(error_path,energy_errors_eV=ee,force_errors_eV_A=ff,original_frame_indices=dd['original_frame_indices'][dd['valid_indices']])
            result[variant]={'checkpoint_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'total_updates':state['total_updates'],
                'training_backend':state['config']['backend'],'evaluation_backend':'exact_pairs',
                'raw':error_metrics(ee,ff,len(z)),'training_constant_calibrated':error_metrics(ee-offset,ff,len(z)),
                'subtract_training_constant_eV':offset,'calibration_training_frames':len(train_errors),
                'components':compute(args.data,error_path),'parameters':sum(p.numel() for p in model.parameters())}
            run.save('partial_summary.json',result);run.say(variant+' completed')
        run.finish({'completed':True,'scope':'Fixed last checkpoints; train-only scalar energy calibration changes no forces; no test set used','results':result})
    except BaseException:run.fail();raise


if __name__=='__main__':main()
