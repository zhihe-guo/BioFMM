"""Same entry point for CPU interface smoke and bounded server pilot.

This is a single-graph eager reference trainer, NOT a fused/linear-runtime GPU
implementation. 'smooth_mac' means fixed-graph near/far smoothing, not a globally
smooth rebuilding hierarchy. The numerical two-chart experiment is separate.
"""
from pathlib import Path
import sys,argparse,json,time,hashlib
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from scripts.run_utils import Run
from biofmm.hierarchy import build_hierarchy,choose_anchors
from biofmm.soft_hierarchy import build_soft_hierarchy
from biofmm.mace_adapter import MACEBioFMM,graph_from_arrays


def make_model(elements,channels,p,variant):
    with torch.serialization.safe_globals([slice]):
        from e3nn import o3
        from mace.modules import MACE,RealAgnosticInteractionBlock,RealAgnosticResidualInteractionBlock
    irreps=o3.Irreps(f'{channels}x0e + {channels}x1o + {channels}x2e')
    base=MACE(r_max=5.,num_bessel=4,num_polynomial_cutoff=5,max_ell=2,
              interaction_cls=RealAgnosticResidualInteractionBlock,interaction_cls_first=RealAgnosticInteractionBlock,
              num_interactions=2,num_elements=len(elements),hidden_irreps=irreps,MLP_irreps=o3.Irreps(f'{channels}x0e'),
              atomic_energies=np.zeros(len(elements)),avg_num_neighbors=12.,atomic_numbers=elements,
              correlation=2,gate=torch.nn.functional.silu,radial_MLP=[16,16]).double()
    if variant=='local':return base
    result=MACEBioFMM(base,irreps,p=p).double()
    result.backbone.products[0].fmm.smooth_mac=variant in ['smooth_mac','soft_support']
    return result


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--data',default='artifacts/data/md22_ala3_pilot.npz')
    ap.add_argument('--variant',choices=['local','hard','smooth_mac','soft_support'],default='soft_support')
    ap.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    ap.add_argument('--steps',type=int,default=2);ap.add_argument('--channels',type=int,default=4)
    ap.add_argument('--p',type=int,default=2);ap.add_argument('--seed',type=int,default=1729)
    ap.add_argument('--max-seconds',type=int,default=600);ap.add_argument('--lr',type=float,default=.001)
    ap.add_argument('--validation-frames',type=int,default=4);ap.add_argument('--output',default='artifacts/local')
    args=ap.parse_args();torch.set_num_threads(1);torch.set_default_dtype(torch.float64);torch.manual_seed(args.seed)
    if args.steps<1 or args.validation_frames<1:raise ValueError('Positive steps and validation frame count required')
    if args.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA is unavailable')
    inp=ROOT/args.data
    if not inp.is_file():raise FileNotFoundError('Prepare and validate the MD22 pilot first')
    run=Run(ROOT/args.output,'md22_'+args.variant,vars(args))
    try:
        with np.load(inp,allow_pickle=False) as data:dd={k:data[k] for k in data.files}
        train=dd['train_indices'];valid=dd['valid_indices'][:args.validation_frames]
        if set(train)&set(valid):raise ValueError('Split overlap')
        device=torch.device(args.device);elements=sorted(set(dd['atomic_numbers'].tolist()))
        anchors=choose_anchors(torch.tensor(dd['positions'][0]))
        model=make_model(elements,args.channels,args.p,args.variant).to(device)
        opt=torch.optim.Adam(model.parameters(),lr=args.lr)
        z=torch.tensor(dd['atomic_numbers'],device=device)
        groups=dd['atom_to_group'];residues=dd['group_to_residue']
        records=[];run.say('Model ready; beginning supervised QM energy/force training')
        dataset_hash=hashlib.sha256(inp.read_bytes()).hexdigest()
        def checkpoint(step):
            torch.save({'model_state_dict':model.state_dict(),'optimizer_state_dict':opt.state_dict(),'config':vars(args),
                        'step':step,'elements':elements,'energy_offset_eV':float(dd['energy_offset_eV']),
                        'dataset_sha256':dataset_hash},run.path/'checkpoint.pt')
        def evaluate(idx,training):
            x=torch.tensor(dd['positions'][idx],device=device,requires_grad=True)
            batch=graph_from_arrays(x,z,elements)
            if args.variant=='local':out=model(batch,training=training,compute_force=True)
            else:
                tree=(build_soft_hierarchy(x,groups,residues,anchors=anchors) if args.variant=='soft_support'
                      else build_hierarchy(x,groups,residues,anchors=anchors,leaf_size=1))
                out=model(batch,tree,training=training,compute_force=True)
            er=torch.tensor(dd['energy_eV'][idx],device=device)
            fr=torch.tensor(dd['forces_eV_A'][idx],device=device)
            loss=((out['energy'].sum()-er)/len(z)).square()+.1*(out['forces']-fr).square().mean()
            return loss,out,er,fr
        order=torch.randperm(len(train),generator=torch.Generator().manual_seed(args.seed)).tolist()
        for step in range(args.steps):
            opt.zero_grad(set_to_none=True);idx=int(train[order[step%len(order)]])
            tick=time.perf_counter();loss,out,er,fr=evaluate(idx,True)
            loss.backward()
            grads=[p.grad for p in model.parameters() if p.grad is not None]
            if not grads or not all(torch.isfinite(g).all() for g in grads):raise FloatingPointError('Nonfinite gradients')
            torch.nn.utils.clip_grad_norm_(model.parameters(),10);opt.step()
            if device.type=='cuda':torch.cuda.synchronize()
            row={'step':step,'original_frame':int(dd['original_frame_indices'][idx]),'loss':float(loss.detach()),
                 'energy_error_eV':float(abs(out['energy'].detach().sum()-er)),
                 'force_rmse_eV_A':float((out['forces'].detach()-fr).square().mean().sqrt()),
                 'step_s':time.perf_counter()-tick}
            records.append(row)
            if step%10==0:run.say(f'step {step}/{args.steps}: loss={row["loss"]:.6g}, {row["step_s"]:.2f} s')
            if step%100==0:
                checkpoint(step);run.save('training.json',records)
            if time.perf_counter()-run.start>args.max_seconds:
                checkpoint(step);run.say('Time cap reached; preserving checkpoint and proceeding to bounded validation');break
        held=[]
        for idx in valid:
            loss,out,er,fr=evaluate(int(idx),False)
            held.append({'original_frame':int(dd['original_frame_indices'][idx]),
                         'energy_error_eV':float(abs(out['energy'].detach().sum()-er)),
                         'force_rmse_eV_A':float((out['forces'].detach()-fr).square().mean().sqrt())})
        checkpoint(records[-1]['step'])
        run.save('training.json',records);run.save('validation.json',held)
        run.finish({'scope':'Supervised pipeline smoke/pilot; steps too short for accuracy claims',
                    'variant':args.variant,'steps':len(records),'requested_steps':args.steps,'train_frames_available':len(train),'validation':held,
                    'training_seconds_median':float(np.median([r['step_s'] for r in records])),
                    'device':str(device),'peak_allocated_bytes':torch.cuda.max_memory_allocated() if device.type=='cuda' else None,
                    'test_set_evaluated':False,'model_parameters':sum(p.numel() for p in model.parameters())})
    except Exception:run.fail();raise

if __name__=='__main__':main()
