"""Reference-v12 execution flags versus v13 on real learned E/F/HVP/gradients."""
from pathlib import Path
import argparse,json,sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from scripts.train_stage2 import reconstruct
from scripts.run_utils import Run
from biofmm.mace_adapter import graph_from_arrays
from biofmm.hierarchy import choose_anchors
from biofmm.soft_hierarchy import build_soft_hierarchy


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--data',required=True);ap.add_argument('--checkpoint',required=True);ap.add_argument('--output',required=True);ap.add_argument('--device',default='cuda');a=ap.parse_args()
    torch.set_default_dtype(torch.float64);torch.set_num_threads(1)
    state=torch.load(a.checkpoint,map_location='cpu',weights_only=True);cfg=dict(state['config'],backend='soft_support',p=3,fixed_root=True)
    model,_=reconstruct(dict(state,config=cfg),a.device)
    with np.load(a.data,allow_pickle=False) as f:dd={k:f[k] for k in f.files}
    anchors=choose_anchors(torch.tensor(dd['positions'][0]));z=torch.tensor(dd['atomic_numbers'],device=a.device)
    run=Run(ROOT/a.output,'engine_equivalence',vars(a));rows=[]
    def evaluate(index,optimized):
        for op in model.operators:
            op.vectorized_decisions=optimized;op.shared_geometry=optimized;op.use_flat_weights=optimized;op.dense_complement_threshold=256 if optimized else 0;op.use_template_geometry=optimized
        if a.device=='cuda':torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
        tick=time.perf_counter();x=torch.tensor(dd['positions'][index],device=a.device,requires_grad=True)
        tree=build_soft_hierarchy(x,dd['atom_to_group'],dd['group_to_residue'],anchors=anchors,spacing=cfg['spacing'],levels=cfg['levels'],certified_geometry=optimized)
        out=model(graph_from_arrays(x,z,state['elements']),tree,training=True)
        d=torch.sin(torch.arange(x.numel(),device=x.device,dtype=x.dtype)).reshape_as(x)
        hv,=torch.autograd.grad((out['forces']*d).sum(),x,retain_graph=True)
        grads=torch.autograd.grad(.001*out['energy'].square().sum()+.1*out['forces'].square().mean(),
            [model.coefficients,model.sources[0].to_source.weight,next(model.backbone.parameters())])
        values=[v.detach().cpu() for v in [out['energy'],out['forces'],hv,*grads]]
        if a.device=='cuda':torch.cuda.synchronize()
        return values,{'seconds':time.perf_counter()-tick,'far_blocks':[v['far_blocks'] for v in out['biofmm_stats']],
            'near_pairs':[v['direct_pairs'] for v in out['biofmm_stats']],'tree_id':tree.signature,
            'peak_bytes':torch.cuda.max_memory_allocated() if a.device=='cuda' else None}
    try:
        for index in dd['train_indices'][np.linspace(0,len(dd['train_indices'])-1,3,dtype=int)]:
            ref,rs=evaluate(int(index),False);opt,os=evaluate(int(index),True);diff=[]
            for name,x,y in zip(['energy','force','force_hvp','readout_gradient','source_gradient','backbone_gradient'],ref,opt):
                torch.testing.assert_close(x,y,atol=2e-9,rtol=2e-9)
                diff.append({'quantity':name,'max_absolute_difference':float((x-y).abs().max()),'relative_l2_difference':float((x-y).norm()/(x.norm()+1e-30))})
            assert rs['tree_id']==os['tree_id'] and rs['far_blocks']==os['far_blocks']
            rows.append({'original_frame':int(dd['original_frame_indices'][index]),'reference':rs,'optimized':os,'differences':diff});run.save('rows.json',rows)
        operator_probe=None
        if a.device=='cuda':
            from scripts.stage3_operator_probe import probe
            operator_probe=probe(dd['positions'][dd['train_indices'][0]],dd['atom_to_group'],dd['group_to_residue'])
            run.save('operator_only.json',operator_probe)
        run.finish({'completed':True,'scope':'Same mathematical operator and weights; row timings include HVP and parameter gradients and are not training throughput','rows':rows,'operator_only_probe':operator_probe})
    except BaseException:run.fail();raise


if __name__=='__main__':main()
