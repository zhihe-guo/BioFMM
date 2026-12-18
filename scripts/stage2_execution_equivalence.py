"""Compare packed versus symbolic kernel execution on the same learned model."""
from pathlib import Path
import argparse,sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from scripts.train_stage2 import reconstruct
from scripts.run_utils import Run
from biofmm.soft_hierarchy import build_soft_hierarchy
from biofmm.hierarchy import choose_anchors
from biofmm.mace_adapter import graph_from_arrays


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--data',required=True);ap.add_argument('--checkpoint',required=True)
    ap.add_argument('--frames',type=int,default=3);ap.add_argument('--output',required=True)
    ap.add_argument('--device',default='cuda');ap.add_argument('--comparison',choices=['packed','topology'],default='packed');args=ap.parse_args()
    torch.set_default_dtype(torch.float64);torch.set_num_threads(1)
    state=torch.load(args.checkpoint,map_location='cpu',weights_only=True);cfg=dict(state['config'],backend='soft_support')
    model,_=reconstruct(dict(state,config=cfg),args.device)
    with np.load(args.data,allow_pickle=False) as archive:dd={k:archive[k] for k in archive.files}
    anchors=choose_anchors(torch.tensor(dd['positions'][0]));z=torch.tensor(dd['atomic_numbers'],device=args.device)
    ids=dd['train_indices'][np.linspace(0,len(dd['train_indices'])-1,args.frames,dtype=int)]
    run=Run(ROOT/args.output,'execution_equivalence',vars(args));rows=[]
    def evaluate(index,packed):
        for operator in model.operators:operator.taylor.packed_derivatives=packed if args.comparison=='packed' else True
        if args.device=='cuda':torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
        tick=time.perf_counter();x=torch.tensor(dd['positions'][index],device=args.device,requires_grad=True)
        tree=build_soft_hierarchy(x,dd['atom_to_group'],dd['group_to_residue'],anchors=anchors,spacing=cfg['spacing'],levels=cfg['levels'],
            cpu_topology=packed if args.comparison=='topology' else True)
        output=model(graph_from_arrays(x,z,state['elements']),tree,training=True,compute_force=True)
        energy=output['energy'].sum();force=output['forces'];direction=torch.sin(torch.arange(x.numel(),device=x.device)).reshape_as(x)
        hf,=torch.autograd.grad((force*direction).sum(),x,retain_graph=True)
        gradients=torch.autograd.grad(.001*energy.square()+.1*force.square().mean(),
            [model.coefficients,model.sources[0].to_source.weight,next(model.backbone.parameters())])
        if args.device=='cuda':torch.cuda.synchronize()
        return [v.detach().cpu() for v in [energy,force,hf,*gradients]],{
            'seconds':time.perf_counter()-tick,'peak_bytes':torch.cuda.max_memory_allocated() if args.device=='cuda' else None,
            'far_blocks':[s['far_blocks'] for s in output['biofmm_stats']],'tree_id':tree.signature}
    try:
        for index in ids:
            a,old=evaluate(int(index),False);b,new=evaluate(int(index),True)
            differences=[]
            for name,aa,bb in zip(['energy','force','force_hvp','readout_gradient','source_gradient','backbone_gradient'],a,b):
                torch.testing.assert_close(aa,bb,atol=2e-9,rtol=2e-9)
                differences.append({'quantity':name,'max_absolute_difference':float((aa-bb).abs().max()),
                    'relative_l2_difference':float((aa-bb).norm()/(aa.norm()+1e-30))})
            if old['tree_id']!=new['tree_id']:raise ValueError('Topology identity changed')
            row={'original_frame':int(dd['original_frame_indices'][index]),'reference':old,'optimized':new,'differences':differences}
            rows.append(row);run.save('rows.json',rows);run.say(str(row))
        run.finish({'scope':'Execution equivalence on same learned weights and active far blocks','completed':True,'rows':rows})
    except BaseException:run.fail();raise


if __name__=='__main__':main()
