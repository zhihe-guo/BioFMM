"""CPU-only fixed-template protein grouping counts; no speed extrapolation."""
from pathlib import Path
import argparse,hashlib,json,sys,time
ROOT=Path(__file__).resolve().parents[1];FROZEN=ROOT/'artifacts/stage6_server/20261114/v21_1_source'
sys.path.insert(0,str(FROZEN))
import numpy as np,torch
from biofmm.hierarchy import choose_anchors
from biofmm.soft_hierarchy import build_soft_hierarchy
from biofmm.fmm import FMM

def run():
    p=argparse.ArgumentParser();p.add_argument('--case',choices=['atom_singleton_exact','atom_legacy_radius_control','residue_legacy'],required=True);args=p.parse_args();start=time.perf_counter()
    torch.set_default_dtype(torch.float64);torch.set_num_threads(1)
    out=ROOT/'results/stage7_local';out.mkdir(parents=True,exist_ok=True)
    with np.load(ROOT/'artifacts/stage7_local/protein_1ubq/protein.npz') as data:x=torch.tensor(data['positions']);res=data['residue_ids'].copy()
    n=len(x);anchors=choose_anchors(x);residue=args.case=='residue_legacy';mapping=res if residue else np.arange(n);ng=int(mapping.max())+1
    radius='singleton_exact' if args.case=='atom_singleton_exact' else 'legacy'
    tree=build_soft_hierarchy(x,np.arange(n),mapping,anchors=anchors,spacing=1.5,levels=6,origin=(-32.,)*3,radius_policy=radius,support_prune=(.01,.04))
    op=FMM(p=3,smooth_mac=True,kernel_power=1,kernel_scale=1.,pair_switch=(5.,7.),use_lattice_m2l=True)
    centers,radii=op.geometry(x,tree);far,near=op.interactions(tree,centers,radii)
    leaves=[k for k,node in enumerate(tree.nodes) if not node.children];mass=np.zeros(len(tree.nodes));node_bits=[]
    for k,node in enumerate(tree.nodes):
        bits=0
        for atom in node.atoms:bits|=1<<atom
        node_bits.append(bits)
        mass[k]=sum(mass[c] for c in node.children) if node.children else float(tree.leaf_weights[k].sum())
    assert abs(mass[tree.root]-n)<1e-9
    shared_far=sum(bool(node_bits[a]&node_bits[b]) for a,b in far.pairs)
    assert shared_far==0,'Accepted blocks share an atom; mass formula requires explicit diagonal correction'
    fa=np.asarray(far.pairs,dtype=np.int64).reshape(-1,2);fw=far.weights.detach().numpy()
    physical=n*(n-1)//2;far_mass=float((mass[fa[:,0]]*mass[fa[:,1]]*fw).sum()) if len(fa) else 0.
    # Pair weights from sparse node memberships, independent of dense U^T F U.
    memberships=[{} for _ in tree.nodes]
    for k,node in enumerate(tree.nodes):
        if node.children:
            for c in node.children:
                for i,v in memberships[c].items():memberships[k][i]=memberships[k].get(i,0.)+v
        else:memberships[k]=dict(zip(node.atoms,tree.leaf_weights[k].detach().tolist()))
    ancestors=[[] for _ in range(n)]
    for k,entries in enumerate(memberships):
        for i,v in entries.items():ancestors[i].append((k,v))
    f_lookup={}
    for (a,b),v in zip(far.pairs,fw):f_lookup[(a,b)]=f_lookup.get((a,b),0.)+float(v);f_lookup[(b,a)]=f_lookup.get((b,a),0.)+float(v)
    rng=np.random.default_rng(18273);pairs=set()
    while len(pairs)<4096:
        i,j=sorted(rng.choice(n,2,replace=False).tolist());pairs.add((i,j))
    omega=[]
    for i,j in sorted(pairs):omega.append(1-sum(vi*vj*f_lookup.get((a,b),0.) for a,vi in ancestors[i] for b,vj in ancestors[j]))
    omega=np.asarray(omega);assert omega.min()>-1e-10 and omega.max()<1+1e-10
    inc=sum(len(tree.nodes[k].atoms) for k in leaves);leaf_r=[float(radii[k]) for k in leaves]
    result={'completed':True,'case':args.case,'device':'cpu','precision':'float64','structure':'1UBQ chainA H-added','atoms':n,'chemical_units':ng,'anchors':anchors,'template':{'levels':6,'spacing_A':1.5,'origin_A':[-32.]*3,'p':3,'band':[.35,.5],'support_prune':[.01,.04],'radius_policy':radius},'nodes':len(tree.nodes),'leaves':len(leaves),'atom_leaf_incidences':inc,'mean_atom_supports':inc/n,'far_blocks':len(far),'near_blocks':len(near),'physical_pairs_enumerated_current_near_executor':physical,'accepted_far_blocks_sharing_atoms':shared_far,'weighted_far_pair_mass':far_mass,'weighted_far_fraction':far_mass/physical,'weighted_near_fraction':1-far_mass/physical,'sampled_physical_pairs':len(omega),'sample_seed':18273,'sample_near_nonzero_fraction_at_1e_12':float((omega>1e-12).mean()),'sample_near_weight_range':[float(omega.min()),float(omega.max())],'sample_mean_near_weight':float(omega.mean()),'coverage_note':'Weighted exact global mass is not count of nonzero pairs; sample is a deterministic finite estimate, not a sparsity proof','leaf_radius_range_A':[min(leaf_r),max(leaf_r)],'allocation_matrix_bytes_current_executor':len(tree.nodes)**2*8,'support_matrix_bytes_current_executor':len(tree.nodes)*n*8,'wall_seconds_CPU_diagnostic_only':time.perf_counter()-start,'scope':'Topology/cost descriptors only, not MACE/GPU timings or QM accuracy','source_manifest_sha256':hashlib.sha256((FROZEN/'SOURCE_MANIFEST.json').read_bytes()).hexdigest()}
    (out/(args.case+'.json')).write_text(json.dumps(result,indent=2));print(json.dumps(result))
if __name__=='__main__':run()
