"""Predefined, label-free intercomponent translation across tree events."""
from pathlib import Path
import argparse,hashlib,json,sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from ase.data import atomic_masses
from scripts.train_stage2 import reconstruct
from scripts.run_utils import Run
from biofmm.mace_adapter import graph_from_arrays
from biofmm.hierarchy import choose_anchors,build_hierarchy
from biofmm.soft_hierarchy import build_soft_hierarchy
from biofmm.fmm import FMM


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--data',required=True);ap.add_argument('--checkpoint',required=True)
    ap.add_argument('--device',default='cpu');ap.add_argument('--max-seconds',type=int,default=600);ap.add_argument('--output',required=True)
    ap.add_argument('--fixed-root',action='store_true')
    ap.add_argument('--backend-orders',type=int,nargs=4)
    ap.add_argument('--event-kinds',nargs='+',choices=['hard_tree','hard_MAC','soft_support'],default=['hard_tree','hard_MAC','soft_support'])
    args=ap.parse_args();torch.set_default_dtype(torch.float64);torch.set_num_threads(1)
    checkpoint=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    with np.load(args.data,allow_pickle=False) as archive:dd={k:archive[k] for k in archive.files}
    if hashlib.sha256(Path(args.data).read_bytes()).hexdigest()!=checkpoint['dataset_sha256']:raise ValueError('Data mismatch')
    index=int(dd['train_indices'][0]);x0=dd['positions'][index];labels=dd['component_ids'];mass=atomic_masses[dd['atomic_numbers']]
    m=[mass[labels==i].sum() for i in range(2)];c=[(x0[labels==i]*mass[labels==i,None]).sum(0)/m[i] for i in range(2)]
    unit=(c[1]-c[0])/np.linalg.norm(c[1]-c[0]);direction=np.where((labels==1)[:,None],m[0],-m[1])*unit/sum(m)
    anchors=choose_anchors(torch.tensor(dd['positions'][0]));cfg=checkpoint['config'];rows=[];events=[]
    config=dict(vars(args),checkpoint_sha256=hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest(),
        original_frame=int(dd['original_frame_indices'][index]),path_direction_A_per_A=direction.tolist(),interval_A=[-.25,.25],samples=51,epsilons_A=[.01,.001,.0001,.00001])
    run=Run(ROOT/args.output,'event_scan',config)
    def tree(x,soft):
        extra={'origin':cfg['origin'],'root_width':cfg['spacing']*2**cfg['levels'],'max_depth':cfg['levels']} if args.fixed_root else {}
        return build_soft_hierarchy(x,dd['atom_to_group'],dd['group_to_residue'],anchors=anchors,spacing=cfg['spacing'],levels=cfg['levels']) if soft else build_hierarchy(x,dd['atom_to_group'],dd['group_to_residue'],anchors=anchors,leaf_size=1,**extra)
    def signature(t,kind):
        with torch.no_grad():
            x=torch.tensor(x0+t*direction);tt=tree(x,kind=='soft_support')
            if kind!='hard_MAC':return tt.signature
            op=FMM(p=cfg['p'],pair_switch=cfg['switch']);cc,rr=op.geometry(x,tt);far,near=op.interactions(tt,cc,rr)
            pair_ids=(far.pairs,near.pairs)
            return hashlib.sha256(repr(pair_ids).encode()).hexdigest()[:16]
    def guard():
        if time.perf_counter()-run.start>args.max_seconds:raise TimeoutError('Event scan wall budget')
    try:
        grid=np.linspace(-.25,.25,51)
        for kind in ['hard_tree','hard_MAC','soft_support']:
            signatures=[signature(float(t),kind) for t in grid];candidates=[]
            for i in range(len(grid)-1):
                if signatures[i]!=signatures[i+1]:candidates.append((abs((grid[i]+grid[i+1])/2),float(grid[i]),float(grid[i+1]),signatures[i]))
            if not candidates:events.append({'kind':kind,'found':False});continue
            _,lo,hi,left=min(candidates);bracket=[lo,hi]
            for _ in range(40):
                mid=(lo+hi)/2
                if signature(mid,kind)==left:lo=mid
                else:hi=mid
            event={'kind':kind,'found':True,'bracket_A':bracket,'center_A':(lo+hi)/2};events.append(event);guard()
        run.save('events.json',events)
        for backend in ['direct','hard','smooth_mac','soft_support']:
            order=cfg['p'] if args.backend_orders is None else dict(zip(['direct','hard','smooth_mac','soft_support'],args.backend_orders))[backend]
            model,_=reconstruct(dict(checkpoint,config=dict(cfg,backend=backend,p=order)),args.device);model.eval()
            for p in model.parameters():p.requires_grad_(False)
            d=torch.tensor(direction,device=args.device);z=torch.tensor(dd['atomic_numbers'],device=args.device)
            def evaluate(t):
                x=torch.tensor(x0+t*direction,device=args.device,requires_grad=True);tt=None if backend=='direct' else tree(x,backend=='soft_support')
                graph=graph_from_arrays(x,z,checkpoint['elements']);out=model(graph,tt,training=True,compute_force=True)
                e=out['energy'].sum();f=out['forces'];hf,=torch.autograd.grad((f*d).sum(),x)
                return {'energy_eV':float(e.detach()),'directional_force_eV_A':float((f*d).sum().detach()),
                    'curvature_eV_A2':float(-(hf*d).sum().detach()),'forces':f.detach().cpu().numpy(),
                    'far_blocks':sum(s['far_blocks'] for s in out['biofmm_stats']),
                    'tree_id':out['biofmm_stats'][0]['tree_id'],
                    'local_edge_id':hashlib.sha256(graph['edge_index'].cpu().numpy().tobytes()).hexdigest()[:16]}
            for event in events:
                if not event['found'] or event['kind'] not in args.event_kinds:continue
                for epsilon in config['epsilons_A']:
                    guard();a=evaluate(event['center_A']-epsilon);b=evaluate(event['center_A']+epsilon)
                    row={'backend':backend,'p':order,'event':event['kind'],'center_A':event['center_A'],'epsilon_A':epsilon,
                        'energy_difference_eV':b['energy_eV']-a['energy_eV'],
                        'energy_first_order_removed_eV':b['energy_eV']-a['energy_eV']+epsilon*(a['directional_force_eV_A']+b['directional_force_eV_A']),
                        'force_difference_RMS_eV_A':float(np.sqrt(np.square(b['forces']-a['forces']).mean())),
                        'curvature_difference_eV_A2':b['curvature_eV_A2']-a['curvature_eV_A2'],
                        'minus':{k:v for k,v in a.items() if k!='forces'},'plus':{k:v for k,v in b.items() if k!='forces'}}
                    rows.append(row);run.save('rows.json',rows)
                run.say(f'{backend} / {event["kind"]} complete')
            del model
        run.finish({'scope':'Predefined operator continuity stress scan; no additional QM labels','completed':True,'events':events,'rows':rows,'test_set_evaluated':False})
    except BaseException:run.fail();raise


if __name__=='__main__':main()
