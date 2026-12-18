"""Postprocess paired QM force errors without additional model evaluations."""
from pathlib import Path
import argparse,json
import numpy as np
from ase.data import atomic_masses


def compute(data_path,error_path):
    with np.load(data_path,allow_pickle=False) as archive:dd={k:archive[k] for k in archive.files}
    with np.load(error_path,allow_pickle=False) as archive:errors={k:archive[k] for k in archive.files}
    mapping={int(original):i for i,original in enumerate(dd['original_frame_indices'])}
    indices=np.asarray([mapping[int(i)] for i in errors['original_frame_indices']])
    if not set(indices)<=set(dd['valid_indices']):raise ValueError('Expected validation-only errors')
    e=errors['force_errors_eV_A'];x=dd['positions'][indices];truth=dd['forces_eV_A'][indices]
    labels=dd['component_ids'];mass=atomic_masses[dd['atomic_numbers']]
    m=[mass[labels==i].sum() for i in range(2)]
    centers=[(x[:,labels==i]*mass[None,labels==i,None]).sum(1)/m[i] for i in range(2)]
    q=(m[0]*e[:,labels==1].sum(1)-m[1]*e[:,labels==0].sum(1))/sum(m)
    displacement=centers[1]-centers[0];norm=np.linalg.norm(displacement,axis=-1)
    if np.any(norm<1e-8):raise ValueError('Undefined radial projection')
    radial=(q*displacement/norm[:,None]).sum(-1)
    torque=np.cross(x[:,labels==1]-centers[1][:,None,:],e[:,labels==1]).sum(1)
    center=(x*mass[None,:,None]).sum(1)/sum(m)
    net=truth.sum(1);net_torque=np.cross(x-center[:,None,:],truth).sum(1)
    rms=lambda a:float(np.sqrt(np.square(a).mean()))
    frame_force=np.sqrt(np.square(e).mean((1,2)))*1000
    return {'frames':len(indices),'relative_translation_component_rmse_meV_A':1000*rms(q),
        'relative_radial_force_rmse_meV_A':1000*rms(radial),'guest_torque_component_rmse_meV':1000*rms(torque),
        'QM_net_force_component_rmse_meV_A':1000*rms(net),'QM_net_torque_component_rmse_meV':1000*rms(net_torque),
        'per_frame_whole_force_rmse_meV_A':{'median':float(np.median(frame_force)),'range':[float(frame_force.min()),float(frame_force.max())]},
        'per_frame_relative_force_vector_error_meV_A':{'median':float(np.median(np.linalg.norm(q,axis=-1)*1000)),
            'range':[float(np.linalg.norm(q,axis=-1).min()*1000),float(np.linalg.norm(q,axis=-1).max()*1000)]},
        'scope':'Correlated validation conformations; no independent-seed confidence interval; error file checkpoint selection must be recorded',
        'source_errors':str(error_path)}


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--data',required=True);ap.add_argument('--errors',required=True);ap.add_argument('--output',required=True)
    args=ap.parse_args();result=compute(args.data,args.errors);Path(args.output).write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))


if __name__=='__main__':main()
