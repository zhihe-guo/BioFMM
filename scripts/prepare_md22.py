"""Bounded public MD22 download and explicit-unit, blocked pilot splits."""
from pathlib import Path
import sys,json,argparse,hashlib,urllib.request,shutil
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from scripts.run_utils import Run

URL='https://sgdml.org/secure_proxy.php?file=repo%2Fdatasets%2Fmd22_Ac-Ala3-NHMe.npz'
KCALMOL_TO_EV=0.0433641153087705

def peptide_mapping(x,z):
    from rdkit import Chem
    from rdkit.Chem import rdDetermineBonds
    xyz=str(len(z))+'\nMD22 first frame\n'+'\n'.join(
        f'{Chem.GetPeriodicTable().GetElementSymbol(int(a))} {p[0]} {p[1]} {p[2]}' for a,p in zip(z,x))
    mol=Chem.MolFromXYZBlock(xyz)
    rdDetermineBonds.DetermineBonds(mol,charge=0)
    template=Chem.AddHs(Chem.MolFromSmiles('CC(=O)'+'N[C@@H](C)C(=O)'*3+'NC'))
    match=mol.GetSubstructMatch(template,useChirality=False)
    if len(match)!=len(z):raise ValueError('Cannot establish fixed capped-Ala3 chemistry mapping')
    tg=[]
    for i,a in enumerate(template.GetAtoms()):
        if i<3:g=0
        elif i<18:r=1+(i-3)//5;off=(i-3)%5;g=1+(r-1)*2+int(off==2)
        elif i<20:g=7
        else:g=tg[a.GetNeighbors()[0].GetIdx()]
        tg.append(g)
    groups=np.empty(len(z),dtype=int)
    for template_idx,dataset_idx in enumerate(match):groups[dataset_idx]=tg[template_idx]
    return groups,np.array([0,1,1,2,2,3,3,4]),np.array(match)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--download',action='store_true')
    ap.add_argument('--max-mb',type=int,default=300);args=ap.parse_args()
    run=Run(ROOT/'artifacts/local','prepare_md22',vars(args))
    try:
        raw=ROOT/'artifacts/data/raw/md22_Ac-Ala3-NHMe.npz';raw.parent.mkdir(parents=True,exist_ok=True)
        if not raw.exists():
            if not args.download:raise FileNotFoundError('Use --download for the documented public source')
            request=urllib.request.Request(URL,headers={'User-Agent':'BioFMM-research/0.1'})
            part=raw.with_suffix('.part');total=0
            with urllib.request.urlopen(request,timeout=60) as response,part.open('wb') as f:
                length=response.headers.get('Content-Length')
                if length and int(length)>args.max_mb*1024**2:raise ValueError('Remote file exceeds download cap')
                while True:
                    block=response.read(1024**2)
                    if not block:break
                    total+=len(block)
                    if total>args.max_mb*1024**2:raise ValueError('Download cap exceeded')
                    f.write(block)
                    if total%(16*1024**2)==0:run.say(f'Downloaded {total//1024**2} MiB')
            part.replace(raw)
        sha=hashlib.sha256(raw.read_bytes()).hexdigest()
        with np.load(raw,allow_pickle=False) as d:
            x=np.asarray(d['R'],dtype=float);z=np.asarray(d['z'],dtype=int)
            e=np.asarray(d['E'],dtype=float).reshape(-1);f=np.asarray(d['F'],dtype=float)
            keys=list(d.files)
        if x.shape!=f.shape or x.shape[1:]!=(len(z),3) or len(e)!=len(x):raise ValueError('Shape mismatch')
        if not all(np.isfinite(a).all() for a in [x,e,f]):raise ValueError('Nonfinite labels')
        g,r,mapping=peptide_mapping(x[0],z)
        n=len(x)
        # Separate time windows, with deliberately unused gaps. Pilot only.
        train=np.linspace(0,int(.55*n)-1,256,dtype=int)
        valid=np.linspace(int(.65*n),int(.75*n)-1,64,dtype=int)
        test=np.linspace(int(.85*n),int(.95*n)-1,64,dtype=int)
        ids=np.concatenate([train,valid,test])
        energy=e[ids]*KCALMOL_TO_EV;forces=f[ids]*KCALMOL_TO_EV
        offset=float(energy[:len(train)].mean())
        out=ROOT/'artifacts/data/md22_ala3_pilot.npz'
        np.savez_compressed(out,positions=x[ids],atomic_numbers=z,energy_eV=energy-offset,forces_eV_A=forces,
                            energy_offset_eV=offset,atom_to_group=g,group_to_residue=r,
                            original_frame_indices=ids,train_indices=np.arange(256),valid_indices=np.arange(256,320),
                            test_indices=np.arange(320,384))
        meta={'source_url':URL,'source_page':'https://www.sgdml.org/','source_sha256':sha,
              'raw_bytes':raw.stat().st_size,'raw_keys':keys,'raw_frames':n,'atoms':len(z),
              'source_units':{'positions':'Angstrom','energy':'kcal/mol','forces':'kcal/mol/Angstrom'},
              'conversion_kcalmol_to_eV':KCALMOL_TO_EV,'prepared_units':{'energy':'eV','forces':'eV/Angstrom'},
              'energy_offset_training_only_eV':offset,'group_mapping':'Bond-perceived graph matched to ACE-(ALA)3-NME; fixed across frames',
              'template_to_dataset_atom_indices':mapping.tolist(),'split':'256/64/64 pilot, disjoint windows and unused temporal gaps',
              'official_benchmark_split':False,'prepared_path':str(out.relative_to(ROOT))}
        (out.with_suffix('.json')).write_text(json.dumps(meta,indent=2),encoding='utf-8')
        run.finish(meta)
    except Exception:run.fail();raise

if __name__=='__main__':main()
