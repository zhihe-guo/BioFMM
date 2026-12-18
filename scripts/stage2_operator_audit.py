"""Train-frame-only analytical-kernel accuracy and runtime audit."""
from pathlib import Path
import argparse,hashlib,json,sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from biofmm.fmm import FMM
from biofmm.energy_residual import DirectPairOperator
from biofmm.hierarchy import choose_anchors,build_hierarchy
from biofmm.soft_hierarchy import build_soft_hierarchy
from scripts.run_utils import Run


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data',required=True);ap.add_argument('--device',default='cuda')
    ap.add_argument('--frames',type=int,default=1);ap.add_argument('--ps',type=int,nargs='+',default=[2])
    ap.add_argument('--backends',nargs='+',default=['soft_support'])
    ap.add_argument('--spacing',type=float,default=1.5);ap.add_argument('--levels',type=int,default=6)
    ap.add_argument('--output',default='artifacts/stage2_operator');ap.add_argument('--hessian',action='store_true')
    ap.add_argument('--mapping-metadata');ap.add_argument('--fragment-target',type=int)
    args=ap.parse_args();torch.set_default_dtype(torch.float64);torch.set_num_threads(1)
    with np.load(args.data,allow_pickle=False) as archive:dd={k:archive[k] for k in archive.files}
    if args.fragment_target is not None:
        if args.mapping_metadata is None:raise ValueError('Explicit mapping metadata required')
        mapping=json.loads(Path(args.mapping_metadata).read_text())['mappings'][str(args.fragment_target)]
        dd['atom_to_group']=np.asarray(mapping['atom_to_group']);dd['group_to_residue']=np.arange(mapping['fragments'])
    anchors=choose_anchors(torch.tensor(dd['positions'][0]));rows=[]
    config=dict(vars(args),dataset_sha256=hashlib.sha256(Path(args.data).read_bytes()).hexdigest())
    if args.mapping_metadata:config['mapping_metadata_sha256']=hashlib.sha256(Path(args.mapping_metadata).read_bytes()).hexdigest()
    run=Run(ROOT/args.output,'operator_audit',config)
    def evaluate(index,power,backend,p):
        if args.device=='cuda':torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize()
        tick=time.perf_counter();x=torch.tensor(dd['positions'][index],device=args.device,requires_grad=True)
        # Passive tensor-channel surrogate with coordinate-dependent sources.
        # No QM labels or held-out frames are used to select numerical settings.
        r=x-x.mean(0);q=torch.cat([torch.ones_like(r[:,:1])+.05*r.square().sum(-1,keepdim=True),r/10],-1)
        if backend=='direct':op=DirectPairOperator(power,1.,(5.,7.));tree=None
        else:
            if backend=='soft_support':tree=build_soft_hierarchy(x,dd['atom_to_group'],dd['group_to_residue'],anchors=anchors,spacing=args.spacing,levels=args.levels)
            else:tree=build_hierarchy(x,dd['atom_to_group'],dd['group_to_residue'],anchors=anchors,leaf_size=1)
            op=FMM(p=p,kernel_power=power,kernel_scale=1.,pair_switch=(5.,7.),smooth_mac=backend!='hard',diagnostics=True)
        e,stats=op.evaluate(x,q,tree,return_stats=True)
        f,=torch.autograd.grad(-e,x,create_graph=args.hessian)
        hv=None
        if args.hessian:
            direction=torch.cos(torch.arange(x.numel(),device=x.device)).reshape_as(x)
            hv,=torch.autograd.grad((f*direction).sum(),x)
        if args.device=='cuda':torch.cuda.synchronize()
        return e.detach().cpu().numpy(),f.detach().cpu().numpy(),None if hv is None else hv.detach().cpu().numpy(),{
            **stats,'seconds':time.perf_counter()-tick,'peak_bytes':torch.cuda.max_memory_allocated() if args.device=='cuda' else None}
    try:
        indices=dd['train_indices'][np.linspace(0,len(dd['train_indices'])-1,args.frames,dtype=int)]
        for index in indices:
            for power in [1,6]:
                er,fr,hr,sr=evaluate(int(index),power,'direct',0)
                for backend in args.backends:
                    for p in args.ps:
                        ee,ff,hh,stat=evaluate(int(index),power,backend,p)
                        row={'frame':int(index),'original_frame':int(dd['original_frame_indices'][index]),'power':power,'backend':backend,'p':p,
                            'energy_absolute_error':float(abs(ee-er)),'energy_relative_error':float(abs(ee-er)/(abs(er)+1e-30)),
                            'force_rmse':float(np.sqrt(np.square(ff-fr).mean())),
                            'force_relative_l2_error':float(np.linalg.norm(ff-fr)/(np.linalg.norm(fr)+1e-30)),
                            'hvp_relative_l2_error':None if hr is None else float(np.linalg.norm(hh-hr)/(np.linalg.norm(hr)+1e-30)),
                            'reference':sr,**stat}
                        rows.append(row);run.save('rows.json',rows);run.say(json.dumps(row))
        run.finish({'scope':'Train-only surrogate fields; not learned-model QM accuracy','rows':rows,'test_set_evaluated':False})
    except BaseException:run.fail();raise


if __name__=='__main__':main()
