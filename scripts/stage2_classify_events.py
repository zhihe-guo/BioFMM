"""Classify selected interaction-list events using geometric witnesses."""
from pathlib import Path
import argparse,hashlib,json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from biofmm.hierarchy import build_hierarchy,choose_anchors
from biofmm.fmm import FMM


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--data',required=True);ap.add_argument('--event-run',required=True);ap.add_argument('--output',required=True)
    args=ap.parse_args();torch.set_default_dtype(torch.float64);torch.set_num_threads(1)
    directory=Path(args.event_run);cfg=json.loads((directory/'config.json').read_text());events=json.loads((directory/'events.json').read_text())
    with np.load(args.data,allow_pickle=False) as archive:dd={k:archive[k] for k in archive.files}
    x0=dd['positions'][np.where(dd['original_frame_indices']==cfg['original_frame'])[0][0]];direction=np.asarray(cfg['path_direction_A_per_A'])
    anchors=choose_anchors(torch.tensor(dd['positions'][0]));rows=[]
    def geometry(t):
        x=torch.tensor(x0+t*direction);extra={'origin':[-32.,-32.,-32.],'root_width':96.,'max_depth':6} if cfg['fixed_root'] else {}
        tree=build_hierarchy(x,dd['atom_to_group'],dd['group_to_residue'],anchors=anchors,leaf_size=1,**extra)
        op=FMM(pair_switch=(5.,7.));cc,rr=op.geometry(x,tree);far,near=op.interactions(tree,cc,rr)
        return tree.signature,cc.numpy(),rr.numpy(),set(far.pairs),set(near.pairs)
    for event in events:
        if not event['found']:rows.append(dict(event,classification=['no_event']));continue
        a=geometry(event['center_A']-1e-7);b=geometry(event['center_A']+1e-7);classes=[];witnesses=[]
        if a[0]!=b[0]:classes.append('hard_tree_topology')
        else:
            for i,j in sorted(a[3]^b[3]):
                values=[]
                for _,cc,rr,_,_ in [a,b]:
                    distance=np.linalg.norm(cc[j]-cc[i]);values.append({'eta':float((rr[i]+rr[j])/distance),'gap_A':float(distance-rr[i]-rr[j])})
                kinds=[]
                if (values[0]['eta']<.4)!=(values[1]['eta']<.4):kinds.append('hard_MAC_threshold')
                if (values[0]['gap_A']>7)!=(values[1]['gap_A']>7):kinds.append('smooth_distance_handoff_support')
                for kind in kinds:
                    if kind not in classes:classes.append(kind)
                witnesses.append({'node_pair':[i,j],'minus_plus':values,'kind':kinds})
            if not classes and (a[3]!=b[3] or a[4]!=b[4]):classes.append('traversal_split_or_other_list_change')
        if event['kind']=='soft_support':classes.append('soft_support_topology_event')
        rows.append(dict(event,classification=classes,witnesses=witnesses))
    result={'source_event_run':str(directory),'classifier_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'rows':rows,'coincident_event_pairs':[[a['kind'],b['kind']] for i,a in enumerate(events) for b in events[i+1:] if a.get('found') and b.get('found') and abs(a['center_A']-b['center_A'])<1e-10]}
    Path(args.output).write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()
