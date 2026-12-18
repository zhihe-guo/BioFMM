"""Energy-only execution experiment; same mathematical energy, stronger direct reference."""
from pathlib import Path
import argparse,json,sys,time,traceback
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import torch,numpy as np
from scripts import stage4_gpu_worker as engine
from scripts.run_utils import Run

load_original=engine.load_model;invoke_original=engine.invoke;spec_original=engine.specification
def load_model(state,spec):
    model=load_original(state,spec);model.energy_only_execution=spec.get('energy_only',False);return model
def invoke(model,state,desc,spec,training):
    # Pure per-block energy checkpoints suffice; avoid whole force recomputation.
    return invoke_original(model,state,desc,dict(spec,stream=False) if model.energy_only_execution else spec,training)
def specification(name,desc,protocol,p_override=None):
    return dict(spec_original(name,desc,protocol,p_override),energy_only=True,outer_force_checkpoint=False)
engine.load_model=load_model;engine.invoke=invoke;engine.specification=specification

def audit(run,state,data,protocol):
    rows=[]
    for system,candidate in [('bucky','direct_chunked'),('bucky','coverage'),('bucky','capacity'),('cloud','capacity')]:
        desc=engine.describe(data,system,512,1729);spec=specification(candidate,desc,protocol)
        if system=='cloud':spec.update(stream=True,m2l_chunk_size=512)
        else:spec['stream']=False
        a,_=engine.derivatives(state,desc,dict(spec,energy_only=False));torch.cuda.reset_peak_memory_stats()
        b,stats=engine.derivatives(state,desc,spec);peak=torch.cuda.max_memory_allocated();difference=[]
        for u,v in zip(a,b):
            if u is None:assert v is None;difference.append(None)
            else:torch.testing.assert_close(u,v,atol=2e-9,rtol=2e-9);difference.append(float((u-v).abs().max()))
        rows.append({'system':system,'candidate':candidate,'max_absolute_difference':max(v for v in difference if v is not None),'all_tensor_differences':difference,'peak_energy_only_bytes':peak,'statistics':stats});run.save('rows.json',rows);run.say(system+' '+candidate+' energy-only parity passed')
    run.finish({'completed':True,'scope':'Field contraction versus direct mutual energy; same frozen weights, E/F/3HVP/all parameter gradients; includes actual512 cloud. Direct pair implementation is optimized identically.','rows':rows})

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--task',choices=['energy_audit','benchmark'],required=True);ap.add_argument('--candidate',default='capacity');ap.add_argument('--system',default='cloud');ap.add_argument('--N',type=int,default=512);ap.add_argument('--seed',type=int,default=1729);ap.add_argument('--slot',type=int,default=0);ap.add_argument('--mode',default='inference');ap.add_argument('--repeats',type=int,default=3);ap.add_argument('--no-stream',action='store_true');ap.add_argument('--chunk',type=int);ap.add_argument('--max-seconds',type=int,default=600);ap.add_argument('--output',required=True);a=ap.parse_args()
    torch.set_default_dtype(torch.float64);torch.set_num_threads(1);torch.manual_seed(1729);run=Run(a.output,'energy_only_'+a.task,dict(vars(a),energy_only=True,allocator_policy='warm_cache_after_warmup_v2'))
    try:
        state=torch.load(engine.BASE/'inputs/energy7000.pt',map_location='cpu',weights_only=True)
        with np.load(engine.BASE/'handoff/handoff_20261112/data/md22_bucky_quick.npz',allow_pickle=False) as f:data={k:f[k] for k in f.files}
        protocol=json.loads((ROOT/'configs/stage4_gpu_candidates.json').read_text())
        if a.task=='energy_audit':audit(run,state,data,protocol)
        else:engine.benchmark(run,state,data,protocol,a)
    except torch.cuda.OutOfMemoryError:run.finish({'completed':False,'OOM':True,'energy_only':True,'N':a.N,'candidate':a.candidate,'mode':a.mode,'traceback':traceback.format_exc(),'peak_allocated_bytes':torch.cuda.max_memory_allocated()})
    except BaseException:run.fail();raise

if __name__=='__main__':main()
