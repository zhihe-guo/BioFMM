"""Measured, same-weight multi-start events and NVE with raw trajectory verification."""
from pathlib import Path
import argparse,csv,fcntl,hashlib,json,math,os,signal,subprocess,sys,tarfile,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from scripts.run_utils import Run


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--data',required=True);ap.add_argument('--checkpoint',required=True)
    ap.add_argument('--output',required=True);ap.add_argument('--max-seconds',type=int,default=7200);a=ap.parse_args()
    run=Run(ROOT/a.output,'dynamics',vars(a));state={'state':'running','started_epoch':time.time(),'jobs':[],'NVE_cases':[]}
    lock=(ROOT/'artifacts/server/gpu0.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip():raise RuntimeError('GPU occupied')
    env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONWARNINGS='ignore',PYTHONUNBUFFERED='1')
    archive_root=(Path(__file__).resolve().parents[1] / 'artifacts' / 'stage3_archives');archive_root.mkdir(exist_ok=True)
    def remaining():return a.max_seconds-(time.perf_counter()-run.start)
    def save():
        p=run.path/'status.tmp';p.write_text(json.dumps(state,indent=2));p.replace(run.path/'status.json')
    def launch(name,script,options,cap,nve=False):
        cap=min(cap,int(remaining())-15)
        if cap<60:raise TimeoutError('Dynamics phase cap')
        destination=run.path/name;argv=[sys.executable,str(ROOT/'scripts'/script),*options,'--max-seconds',str(cap-15),'--output',str(destination)]
        job={'id':name,'argv':argv,'started_epoch':time.time(),'timeout_s':cap};state['jobs'].append(job);save()
        with (run.path/(name+'.log')).open('w') as f:
            p=subprocess.Popen(argv,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True);job['pid']=p.pid;save()
            try:rc=p.wait(timeout=cap)
            except BaseException:
                if p.poll() is None:os.killpg(p.pid,signal.SIGTERM);p.wait(timeout=15)
                raise
        job.update(returncode=rc,wall_seconds=time.time()-job['started_epoch']);save()
        if rc:raise RuntimeError(name+' failed')
        paths=list(destination.glob('*/summary.json'))
        if len(paths)!=1:raise ValueError('Expected unique child summary')
        summary=json.loads(paths[0].read_text())
        if summary.get('completed') is not True:raise RuntimeError(name+' scientifically incomplete')
        if nve:
            expected=summary['requested_steps']+1
            with np.load(paths[0].with_name('trajectory.npz'),allow_pickle=False) as t:
                assert len(t['positions_A'])==len(t['velocities_ase'])==expected
                assert np.isfinite(t['positions_A']).all() and np.isfinite(t['velocities_ase']).all()
            with paths[0].with_name('trace.csv').open() as f:assert len(list(csv.DictReader(f)))==expected
            state['NVE_cases'].append(str(paths[0].parent))
        if script=='stage3_event_scan.py':
            command=[sys.executable,str(ROOT/'scripts/stage2_classify_events.py'),'--data',a.data,'--event-run',str(paths[0].parent),'--output',str(paths[0].parent/'classification.json')]
            p=subprocess.run(command,cwd=ROOT,env=env,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,timeout=120)
            if p.returncode:raise RuntimeError('Event classification failed: '+p.stderr.decode())
            job['classification_argv']=command
        job['semantic_completed']=True;job['run_path']=str(paths[0].parent);job['summary']=summary
        archive=archive_root/(run.path.name+'_'+name+'.tar.gz')
        with tarfile.open(archive,'w:gz') as t:t.add(paths[0].parent,arcname=run.path.name+'/'+name+'/'+paths[0].parent.name)
        job.update(archive=str(archive),archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),archive_bytes=archive.stat().st_size)
        save();run.say(name+' completed');return paths[0].parent,summary
    save()
    try:
        common=['--data',a.data,'--checkpoint',a.checkpoint]
        _,cal=launch('precision_train8','stage2_frozen_compare.py',[*common,'--device','cuda','--frames','8','--split','train','--fixed-root','--backend-orders','0','5','5','0'],600)
        bs=['direct','hard','smooth_mac','soft_support'];orders={'direct':0,'hard':5,'smooth_mac':5,'soft_support':0}
        errors=[cal['results'][b]['metrics']['numerical_force_rmse_meV_A'] for b in bs[1:]]
        # Calibrate orders using training poses only, then freeze before any MD.
        # Keep soft p0 fixed; try the adjacent hard/smooth orders, without tuning
        # to observed energy drift. Preserve all candidates in the artifacts.
        if max(errors)/max(min(errors),1e-30)>3:
            candidates={b:[(orders[b],cal['results'][b])] for b in bs[1:]}
            for order in [4,6]:
                _,candidate=launch('precision_train8_p'+str(order),'stage2_frozen_compare.py',
                    [*common,'--device','cuda','--frames','8','--split','train','--fixed-root','--backend-orders','0',str(order),str(order),'0'],900)
                for b in ['hard','smooth_mac']:candidates[b].append((order,candidate['results'][b]))
            target=errors[-1]
            for b in ['hard','smooth_mac']:
                order,selected=min(candidates[b],key=lambda pair:abs(math.log(max(pair[1]['metrics']['numerical_force_rmse_meV_A'],1e-30)/max(target,1e-30))))
                orders[b]=order;cal['results'][b]=selected
            errors=[cal['results'][b]['metrics']['numerical_force_rmse_meV_A'] for b in bs[1:]]
        calibration={'orders':orders,'train_numerical_force_errors_meV_A':dict(zip(bs[1:],errors)),'max_min_ratio':max(errors)/max(min(errors),1e-30)}
        state['calibration']=calibration;save()
        for slot in [0,1,2]:
            launch('event_slot'+str(slot),'stage3_event_scan.py',[*common,'--device','cuda','--fixed-root','--backend-orders',*map(str,[orders[b] for b in bs]),'--training-slot',str(slot)],600)
        if calibration['max_min_ratio']>3 or max(errors)>.01:
            state.update(state='complete',MD_skipped='Prespecified numerical-accuracy calibration failed; multi-event diagnostics retained')
            save();run.finish({'completed':True,'scope':'Event diagnostics completed; NVE expansion deliberately not launched after calibration failed','NVE_cases':[],'calibration':calibration});return
        timing={b:cal['results'][b]['median_seconds_after_first_2'] for b in bs};total=sum(timing.values())
        available=max(0,remaining()-900);starts=3
        duration=min(.2,math.floor(available/(1.2*3*12000*total)/.025)*.025)
        if duration<.1:
            starts=1;duration=min(.2,math.floor(available/(1.2*12000*total)/.025)*.025)
        if duration<.1:raise TimeoutError('Even one paired 0.1ps design does not fit; event diagnostics saved')
        state['measured_design']={'start_count':starts,'duration_ps':duration,'dt_fs':[.25,.125],'backends':bs,'timing_s':timing,'forecast_seconds':1.2*starts*duration*12000*total};save()
        for slot in range(starts):
            for dt in [.25,.125]:
                steps=int(round(duration*1000/dt))
                for backend in bs:
                    name=f'slot{slot}_{backend}_dt'+str(dt).replace('.','p')
                    launch(name,'trained_nve.py',[*common,'--device','cuda','--backend',backend,'--expansion-order',str(orders[backend]),
                        '--fixed-root','--initial-split','train','--initial-slot',str(slot),'--velocity-seed',str(1729+slot),
                        '--dt-fs',str(dt),'--steps',str(steps)],max(180,math.ceil(steps*timing[backend]*1.6+90)),nve=True)
        extension_forecast=1.2*3*4000*(timing['direct']+timing['soft_support'])
        state['one_ps_extension_forecast_seconds']=extension_forecast
        if starts==3 and extension_forecast<remaining()-900:
            for slot in range(3):
                for backend in ['direct','soft_support']:
                    launch(f'long_slot{slot}_{backend}','trained_nve.py',[*common,'--device','cuda','--backend',backend,'--expansion-order',str(orders[backend]),
                        '--fixed-root','--initial-split','train','--initial-slot',str(slot),'--velocity-seed',str(1729+slot),'--dt-fs','.25','--steps','4000'],
                        max(180,math.ceil(4000*timing[backend]*1.6+90)),nve=True)
        launch('trajectory_accuracy','stage3_trajectory_audit.py',[*common,'--dynamics-status',str(run.path/'status.json')],850)
        state['state']='complete';save();run.finish({'completed':True,'scope':'One trained checkpoint; multiple initial poses/velocities; no new QM labels; precision calibrated on train and audited along trajectories',
            'calibration':calibration,'design':state['measured_design'],'NVE_cases':state['NVE_cases'],'one_ps_extension_run':any('long_slot' in j['id'] for j in state['jobs'])})
    except BaseException as e:state.update(state='failed',error=repr(e));save();run.fail();raise


if __name__=='__main__':main()
