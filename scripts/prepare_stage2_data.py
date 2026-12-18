"""Bounded official MD22 preparation and deterministic compact fragments.

Standalone --project lets this run outside a frozen source tree. Split selection
is geometric/time-blocked, never based on held-out model errors.
"""
from pathlib import Path
import argparse,hashlib,json,sys,time,urllib.request
import numpy as np

SYSTEMS={'bucky':'md22_buckyball-catcher.npz','tube':'md22_double-walled_nanotube.npz'}
FACTOR=.0433641153087705


def fragments(x,z,target):
    from ase.data import covalent_radii
    delta=x[:,None,:]-x[None,:,:];distance=np.linalg.norm(delta,axis=-1)
    cutoff=1.25*(covalent_radii[z,None]+covalent_radii[z[None,:]])
    adjacency=(distance<cutoff)&(~np.eye(len(z),dtype=bool))
    neighbors=[np.flatnonzero(row).tolist() for row in adjacency]
    components=np.full(len(z),-1,dtype=int);members=[]
    for seed in range(len(z)):
        if components[seed]>=0:continue
        cid=len(members);queue=[seed];components[seed]=cid;ids=[]
        while queue:
            i=queue.pop(0);ids.append(i)
            for j in neighbors[i]:
                if components[j]<0:components[j]=cid;queue.append(j)
        members.append(sorted(ids))
    heavy=[i for i in range(len(z)) if z[i]>1];remaining=set(heavy)
    groups=np.full(len(z),-1,dtype=int);parts=[]
    while remaining:
        seed=min(remaining);queue=[seed];selected=[];seen={seed}
        while queue and len(selected)<target:
            i=queue.pop(0)
            if i not in remaining:continue
            selected.append(i);remaining.remove(i)
            for j in sorted(neighbors[i]):
                if j in remaining and j not in seen and z[j]>1:queue.append(j);seen.add(j)
        gid=len(parts);groups[selected]=gid;parts.append(selected)
    for i in np.flatnonzero(z==1):
        bonded=[j for j in neighbors[i] if z[j]>1]
        if len(bonded)!=1:raise ValueError(f'Hydrogen {i}: expected one heavy neighbor, found {bonded}')
        groups[i]=groups[bonded[0]];parts[groups[i]].append(int(i))
    if np.any(groups<0):raise ValueError('Unassigned atoms')
    if any(len(set(components[ids]))!=1 for ids in parts):raise ValueError('Fragment crosses covalent components')
    return groups,components,{'component_sizes':[len(v) for v in members],
        'fragments':len(parts),'heavy_target':target,'atom_degree_range':[min(map(len,neighbors)),max(map(len,neighbors))],
        'mapping':'first-frame covalent graph, fixed BFS heavy-atom fragments, attached hydrogens'}


def prepare(system,root,download,max_mb):
    raw=root/'raw'/SYSTEMS[system];raw.parent.mkdir(parents=True,exist_ok=True)
    url='https://sgdml.org/secure_proxy.php?file=repo%2Fdatasets%2F'+SYSTEMS[system]
    if not raw.exists():
        if not download:raise FileNotFoundError(raw)
        part=raw.with_suffix('.part');total=0
        request=urllib.request.Request(url,headers={'User-Agent':'BioFMM-research/0.2'})
        with urllib.request.urlopen(request,timeout=30) as response,part.open('wb') as output:
            if 'text/html' in response.headers.get('Content-Type',''):
                raise ValueError('Official endpoint returned HTML instead of an NPZ archive')
            declared=response.headers.get('Content-Length')
            if declared and int(declared)>max_mb*1024**2:raise ValueError('Download exceeds cap')
            while True:
                block=response.read(1024**2)
                if not block:break
                total+=len(block)
                if total>max_mb*1024**2:raise ValueError('Download exceeds cap')
                output.write(block)
                if total%(16*1024**2)==0:print(system,'downloaded MiB',total//1024**2,flush=True)
        with part.open('rb') as check:
            if check.read(4)!=b'PK\x03\x04':raise ValueError('Download is not an NPZ/ZIP archive')
        with np.load(part,allow_pickle=False) as check:
            if not {'R','z','E','F'}<=set(check.files):raise ValueError('Required dataset arrays absent')
        part.replace(raw)
    source_sha=hashlib.sha256(raw.read_bytes()).hexdigest()
    with np.load(raw,allow_pickle=False) as data:
        x=np.asarray(data['R'],dtype=float);z=np.asarray(data['z'],dtype=int)
        energy=np.asarray(data['E'],dtype=float).reshape(-1);force=np.asarray(data['F'],dtype=float)
    if x.shape!=force.shape or len(x)!=len(energy) or not all(np.isfinite(v).all() for v in [x,energy,force]):
        raise ValueError('Invalid labels/shapes')
    n=len(x)
    windows=[np.arange(0,int(.55*n)),np.arange(int(.65*n),int(.75*n)),np.arange(int(.85*n),int(.95*n))]
    full=[]
    for window,count in zip(windows,[1024,256,256]):
        if len(window)<count:raise ValueError('Too few unique frames for declared split')
        ids=window[np.linspace(0,len(window)-1,count,dtype=int)]
        if len(set(ids))!=count:raise ValueError('Repeated frames')
        full.append(ids)
    mappings={};component_reference=None
    for target in [1,2,4,8]:
        g,c,meta=fragments(x[0],z,target)
        if component_reference is not None:assert np.array_equal(c,component_reference)
        component_reference=c;mappings[str(target)]={'atom_to_group':g.tolist(),**meta}
    if len(set(component_reference))!=2:raise ValueError('Expected two covalent components; inspect before interpreting relative forces')
    outputs=[]
    for tag,indices in [('quick',[full[0][::2],full[1][::2],full[2]]),('full',full)]:
        ids=np.concatenate(indices);nt,nv,ns=map(len,indices)
        ee=energy[ids]*FACTOR;offset=float(ee[:nt].mean())
        path=root/f'md22_{system}_{tag}.npz'
        np.savez_compressed(path,positions=x[ids],atomic_numbers=z,energy_eV=ee-offset,forces_eV_A=force[ids]*FACTOR,
            energy_offset_eV=offset,atom_to_group=np.asarray(mappings['1']['atom_to_group']),
            group_to_residue=np.arange(mappings['1']['fragments']),component_ids=component_reference,
            original_frame_indices=ids,train_indices=np.arange(nt),valid_indices=np.arange(nt,nt+nv),test_indices=np.arange(nt+nv,nt+nv+ns))
        outputs.append({'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'split':[nt,nv,ns]})
    metadata={'system':system,'raw_frames':n,'atoms':len(z),'elements':sorted(set(z.tolist())),
        'source_url':url,'source_sha256':source_sha,'raw_bytes':raw.stat().st_size,'conversion_kcalmol_to_eV':FACTOR,
        'prepared_units':{'positions':'Angstrom','energy':'eV','forces':'eV/Angstrom'},'outputs':outputs,
        'mappings':mappings,'prepared_fragment_heavy_target':1,'component_ids':component_reference.tolist(),'test_set_evaluated':False,
        'official_benchmark_split':False,'preparer_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (root/f'md22_{system}_metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print(json.dumps({k:metadata[k] for k in ['system','raw_frames','atoms','raw_bytes','outputs']}),flush=True)
    return metadata


def audit(metadata,project,root):
    sys.path.insert(0,str(project))
    import torch
    from biofmm.hierarchy import choose_anchors
    from biofmm.soft_hierarchy import build_soft_hierarchy
    from biofmm.fmm import FMM
    torch.set_default_dtype(torch.float64);torch.set_num_threads(1)
    with np.load(root/f'md22_{metadata["system"]}_quick.npz',allow_pickle=False) as data:
        positions=data['positions'];train=data['train_indices'];z=data['atomic_numbers']
    anchors=choose_anchors(torch.tensor(positions[0]));rows=[]
    ids=train[np.linspace(0,len(train)-1,20,dtype=int)]
    components=np.asarray(metadata['component_ids'])
    grid=[(4,1.5,6),(4,.75,7),(8,1.5,6),(8,.75,7),(1,1.5,6)]
    for target,spacing,levels in grid:
        mapping=metadata['mappings'][str(target)];g=mapping['atom_to_group'];res=np.arange(mapping['fragments'])
        if True:
            for index in ids:
                start=time.perf_counter();x=torch.tensor(positions[index])
                tree=build_soft_hierarchy(x,g,res,anchors=anchors,spacing=spacing,levels=levels)
                fmm=FMM(p=2,smooth_mac=True);centers,radii=fmm.geometry(x,tree);far,near=fmm.interactions(tree,centers,radii)
                distance=torch.cdist(x,x).numpy();adj=(distance<5)&(~np.eye(len(z),dtype=bool))
                cross=int(np.sum(adj&(components[:,None]!=components[None,:]))//2)
                reach=adj|((adj.astype(int)@adj.astype(int))>0)|np.eye(len(z),dtype=bool)
                pair_coverage=float(reach.mean())
                force_influence=((reach.astype(int).T@reach.astype(int))>0)
                row={'frame':int(index),'heavy_fragment_target':target,'spacing_A':spacing,'levels':levels,
                     'nodes':len(tree.nodes),'far_blocks':len(far),'near_blocks':len(near),
                     'cross_component_local_edges':cross,'two_hop_feature_pair_coverage':pair_coverage,
                     'two_layer_energy_force_dependency_pair_coverage_upper_bound':float(force_influence.mean()),
                     'minimum_intercomponent_distance_A':float(distance[components[:,None]!=components[None,:]].min()),
                     'max_node_radius_A':float(radii.max()),'seconds':time.perf_counter()-start}
                rows.append(row)
                result={'scope':'geometry and interaction-list audit; not QM or learned-field accuracy',
                    'system':metadata['system'],'anchors':list(map(int,anchors)),'rows':rows,'test_set_evaluated':False}
                (root/f'md22_{metadata["system"]}_audit_v4.json').write_text(json.dumps(result,indent=2)+'\n')
            print('audited',metadata['system'],target,spacing,'far range',min(r['far_blocks'] for r in rows[-20:]),max(r['far_blocks'] for r in rows[-20:]),flush=True)
    result={'scope':'geometry and interaction-list audit; not QM or learned-field accuracy',
        'system':metadata['system'],'anchors':list(map(int,anchors)),'rows':rows,'test_set_evaluated':False}
    (root/f'md22_{metadata["system"]}_audit.json').write_text(json.dumps(result,indent=2)+'\n')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,required=True);ap.add_argument('--project',type=Path)
    ap.add_argument('--systems',nargs='+',choices=SYSTEMS,default=['bucky','tube'])
    ap.add_argument('--download',action='store_true');ap.add_argument('--max-mb',type=int,default=300)
    ap.add_argument('--audit',action='store_true');args=ap.parse_args();args.root.mkdir(parents=True,exist_ok=True)
    for system in args.systems:
        metadata=prepare(system,args.root,args.download,args.max_mb)
        if args.audit:
            if args.project is None:raise ValueError('--audit needs --project')
            audit(metadata,args.project,args.root)


if __name__=='__main__':main()
