"""Read-only far-layer accounting on the existing frozen lattice configurations."""
from pathlib import Path
import argparse,datetime,hashlib,json,sys,time,traceback
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,torch
from biofmm.fmm import FMM,WeightedBlocks
from scripts.stage8_structure_and_cost import geometry,tree_for


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',required=True);a=ap.parse_args();out=Path(a.output).resolve()
    if not out.is_relative_to((Path(__file__).resolve().parents[1] / 'artifacts').resolve()):raise RuntimeError('Output must be under artifacts/')
    out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(1);torch.set_default_dtype(torch.float64)
    state={'completed':False,'counts':[],'started':datetime.datetime.now(datetime.timezone.utc).isoformat(),'scope':'New layer accounting only; no energy or scientific training'}
    def save():(out/'status.json').write_text(json.dumps(state,indent=2))
    save();start=time.monotonic()
    try:
        for m,expected in ((4,24066),(6,162859),(8,505020),(10,1316302)):
            x,anchors,L=geometry(m,8.);tree=tree_for(x,anchors,L);op=FMM(p=3,smooth_mac=True,kernel_scale=1.,pair_switch=(5,7),use_lattice_m2l=True)
            prepared=op.prepare(x,tree);far,near=prepared.far,prepared.near;assert len(far)==expected
            levels=[L-node.depth for node in tree.nodes];size=np.asarray([len(node.atoms) for node in tree.nodes]);ab=np.asarray(far.pairs);heights=np.asarray(levels);micro=(heights[ab[:,0]]==0)&(heights[ab[:,1]]==0)
            grouped={}
            for (a0,b0),flag in zip(ab,micro):
                key=tuple(sorted((levels[a0],levels[b0])));r=grouped.setdefault(key,{'blocks':0,'support_products':0});r['blocks']+=1;r['support_products']+=int(size[a0]*size[b0])
            ids=np.flatnonzero(micro);index=torch.tensor(ids);combined=WeightedBlocks(near.pairs+[far.pairs[i] for i in ids],torch.cat([near.weights,far.weights[index]]))
            i,j,w,expanded=op._near_pairs(x,tree,combined)
            layers=[dict(levels=list(key),**v) for key,v in sorted(grouped.items())]
            row={'N':len(x),'original_far_blocks':len(far),'leaf_leaf_far_blocks':int(micro.sum()),'removed_M2L_fraction':float(micro.mean()),
                 'remaining_M2L_blocks':int((~micro).sum()),'micro_support_products':int((size[ab[micro,0]]*size[ab[micro,1]]).sum()),
                 'joint_exact_unique_pairs':len(i),'joint_exact_expanded_supports':expanded,'all_pairs':len(x)*(len(x)-1)//2,
                 'joint_weight_min':float(w.min()),'joint_weight_max':float(w.max()),'layers':layers,
                 'proxy_p3_removed_matrix_coefficients':int(micro.sum())*20**2*9,'proxy_p4_removed_matrix_coefficients':int(micro.sum())*35**2*9}
            assert row['joint_weight_min']>=-2e-12 and row['joint_weight_max']<=1+2e-12
            state['counts'].append(row);save();print('Counted',len(x),'micro',row['leaf_leaf_far_blocks'],'point pairs',len(i),flush=True)
        state['worth_prototyping']=all(r['removed_M2L_fraction']>=.25 and r['proxy_p3_removed_matrix_coefficients']>4*r['micro_support_products']*9 for r in state['counts'])
        state['completed']=True
    except Exception as exc:state['error']=repr(exc);(out/'failure.log').write_text(traceback.format_exc())
    finally:state['elapsed_seconds']=time.monotonic()-start;state['finished']=datetime.datetime.now(datetime.timezone.utc).isoformat();state['files_sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir() if p.is_file() and p.name!='status.json'};save()
    return 0 if state['completed'] else 1


if __name__=='__main__':raise SystemExit(main())
