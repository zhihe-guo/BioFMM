"""Label-preserving collective metrics for validation or a frozen test split."""
import numpy as np
from ase.data import atomic_masses


def components(dd,indices,force_errors,system='bucky'):
    labels=dd['component_ids'];mass=atomic_masses[dd['atomic_numbers']];x=dd['positions'][indices]
    m=[mass[labels==i].sum() for i in [0,1]]
    centers=[(x[:,labels==i]*mass[None,labels==i,None]).sum(1)/m[i] for i in [0,1]]
    q=(m[0]*force_errors[:,labels==1].sum(1)-m[1]*force_errors[:,labels==0].sum(1))/sum(m)
    torque=np.cross(x[:,labels==1]-centers[1][:,None,:],force_errors[:,labels==1]).sum(1)
    rms=lambda v:float(np.sqrt(np.square(v).mean()))
    result={'relative_translation_force_component_rmse_meV_A':1000*rms(q),
            'relative_translation_force_vector_rmse_meV_A':1000*float(np.sqrt(np.square(q).sum(-1).mean())),
            'guest_torque_component_rmse_meV':1000*rms(torque),
            'per_frame_relative_force_norm_meV_A':(np.linalg.norm(q,axis=-1)*1000).tolist()}
    if system=='bucky':
        delta=centers[1]-centers[0];length=np.linalg.norm(delta,axis=-1)
        if np.any(length<1e-8):raise ValueError('Undefined COM radial direction')
        result['relative_radial_force_rmse_meV_A']=1000*rms((q*delta/length[:,None]).sum(-1))
    elif system=='tube':
        first=dd['positions'][dd['train_indices'][0]];ids=np.flatnonzero(labels==0)
        reference=first[ids]-first[ids].mean(0);_,_,vh=np.linalg.svd(reference,full_matrices=False);axis0=vh[0]
        if axis0[np.argmax(np.abs(axis0))]<0:axis0=-axis0
        order=ids[np.argsort(reference@axis0)];count=max(3,len(order)//10);lo=order[:count];hi=order[-count:]
        c0=(x[:,lo]*mass[None,lo,None]).sum(1)/mass[lo].sum();c1=(x[:,hi]*mass[None,hi,None]).sum(1)/mass[hi].sum()
        delta=c1-c0;length=np.linalg.norm(delta,axis=-1)
        if np.any(length<1):raise ValueError('Tube end sets became degenerate')
        axis=delta/length[:,None];parallel=(q*axis).sum(-1);transverse=q-parallel[:,None]*axis
        result.update(axial_force_rmse_meV_A=1000*rms(parallel),
            transverse_force_vector_rmse_meV_A=1000*float(np.sqrt(np.square(transverse).sum(-1).mean())),
            axial_guest_torque_rmse_meV=1000*rms((torque*axis).sum(-1)),
            axis_definition={'reference_training_frame':int(dd['original_frame_indices'][dd['train_indices'][0]]),
                'component':0,'low_end_atoms':lo.tolist(),'high_end_atoms':hi.tolist(),'minimum_end_separation_A':float(length.min())})
    else:raise ValueError(system)
    return result
