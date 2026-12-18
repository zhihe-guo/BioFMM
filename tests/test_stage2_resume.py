import hashlib
from pathlib import Path
import sys

import pytest
import torch

from scripts.train_md22 import make_model
from scripts.train_stage2 import main,ROOT


def test_resumed_energy_training_matches_continuous_updates(tmp_path,monkeypatch):
    torch.set_default_dtype(torch.float64);torch.set_num_threads(1);torch.manual_seed(1729)
    elements=[1,6,7,8];base=make_model(elements,2,1,'local')
    parent=tmp_path/'parent.pt'
    torch.save({'config':{'variant':'local','channels':2,'p':1},'elements':elements,'step':-1,
                'dataset_sha256':hashlib.sha256((ROOT/'artifacts/data/md22_ala3_pilot.npz').read_bytes()).hexdigest(),
                'model_state_dict':base.state_dict()},parent)
    def run(name,steps,resume=None):
        out=tmp_path/name
        argv=['train_stage2.py','--parent',str(parent),'--arm','energy','--device','cpu','--channels','2','--p','1',
              '--steps',str(steps),'--freeze','2','--calibration-frames','2','--validation-frames','1',
              '--eval-at','0','2','4','--output',str(out),'--max-seconds','120']
        if resume:argv+=['--resume',str(resume)]
        monkeypatch.setattr(sys,'argv',argv);main()
        return next(out.glob('*/last.pt'))
    continuous=run('continuous',4);interrupted=run('first',2);resumed=run('resumed',4,interrupted)
    a=torch.load(continuous,map_location='cpu',weights_only=True)
    b=torch.load(resumed,map_location='cpu',weights_only=True)
    assert a['additional_updates_completed']==b['additional_updates_completed']==4
    assert [r['original_frame'] for r in a['training_records']]==[r['original_frame'] for r in b['training_records']]
    for key,value in a['model_state_dict'].items():torch.testing.assert_close(value,b['model_state_dict'][key],atol=1e-12,rtol=1e-12)
    for aa,bb in zip(a['training_records'],b['training_records']):assert aa['loss']==pytest.approx(bb['loss'],abs=1e-12)
    # A new numerical-backend continuation must preserve Adam moments and the
    # training-only scale buffers, rather than silently recalibrating a model.
    output=tmp_path/'forked'
    monkeypatch.setattr(sys,'argv',['train_stage2.py','--parent',str(interrupted),'--fork','--arm','energy',
        '--device','cpu','--channels','2','--p','1','--steps','2','--freeze','0','--calibration-frames','1',
        '--validation-frames','1','--eval-at','0','2','--output',str(output),'--max-seconds','120'])
    main();c=torch.load(next(output.glob('*/last.pt')),map_location='cpu',weights_only=True)
    assert c['total_updates']==a['total_updates']==4
    for key,value in a['model_state_dict'].items():torch.testing.assert_close(value,c['model_state_dict'][key],atol=1e-12,rtol=1e-12)
    from scripts.trained_nve import main as nve_main
    nve_results=[]
    for backend in ['direct','soft_support']:
        output_nve=tmp_path/('nve_'+backend)
        monkeypatch.setattr(sys,'argv',['trained_nve.py','--checkpoint',str(next(output.glob('*/last.pt'))),
            '--backend',backend,'--device','cpu','--steps','2','--dt-fs','.25','--output',str(output_nve)])
        nve_main();nve_results.append(__import__('json').loads(next(output_nve.glob('*/summary.json')).read_text()))
    assert all(row['completed'] for row in nve_results)
    assert nve_results[0]['initial_state_array_sha256']==nve_results[1]['initial_state_array_sha256']
    assert nve_results[0]['energy_range_meV_atom']==pytest.approx(nve_results[1]['energy_range_meV_atom'],abs=1e-10)
