"""Matched synchronized step attribution for the frozen Stage 10 N=1000 benchmark."""

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time

import torch


METHODS = ('Direct_full','Direct_chunked','Cartesian5','A4','A5','B5')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--reference-record',type=Path,required=True,help='Archived Stage 10 training JSON for this method')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--method',choices=METHODS,required=True)
    parser.add_argument('--max-seconds',type=int,default=1200)
    args=parser.parse_args()
    assert args.output.resolve().is_relative_to((Path(__file__).resolve().parents[1] / 'artifacts').resolve())
    assert torch.cuda.is_available()
    out=args.output
    out.mkdir(parents=True,exist_ok=False)
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    properties=torch.cuda.get_device_properties(0)
    torch.cuda.set_per_process_memory_fraction(min(.98,20*2**30/properties.total_memory))

    sys.path.insert(0,str(args.source.resolve()))
    from biofmm.body_translations import ConstantTranslations
    from biofmm.energy_residual import DirectPairOperator
    from biofmm.fmm import FMM
    from scripts import stage8_structure_and_cost as base

    reference=json.loads(args.reference_record.read_text())
    assert reference['method']==args.method and reference['N']==1000 and reference['mode']=='force_loss_backward'
    assert reference['status']=='measured' and reference['accuracy_status']=='qualified'
    reference_hash=reference['inputs']['position_sha256']
    x,anchors,levels=base.geometry(10,8.)
    generator=torch.Generator().manual_seed(4744)
    x=x+.003*torch.randn(x.shape,generator=generator,dtype=x.dtype)
    assert hashlib.sha256(x.numpy().tobytes()).hexdigest()==reference_hash
    positions=x.cuda()
    theta=torch.linspace(.2,.8,18,device='cuda').reshape(2,9).detach().requires_grad_(True)
    optimizer=torch.optim.Adam([theta],lr=0.)
    stage_started=time.monotonic()
    direct=args.method.startswith('Direct')
    ops=[]
    for power in (1,6):
        if direct:
            op=DirectPairOperator(power=power,scale=1.,switch=(5.,7.))
            op.chunk_size=65536 if args.method=='Direct_chunked' else None
        else:
            op=FMM(p=int(args.method[-1]),kernel_power=power,kernel_scale=1.,smooth_mac=True,
                   pair_switch=(5.,7.),use_lattice_m2l=True,m2l_chunk_size=2048,
                   exact_max_level=2 if args.method.startswith('A') else None,
                   singleton_bivariate=args.method.startswith('B'))
            op.near_strategy='sparse_leaf'
            op.body_frame_energy=True
            op.fast_grouping=True
            op.far_energy_recompute=True
            op.near_pair_columns=64
            op.body_translation_cache=ConstantTranslations(max_bytes=512*2**20)
        ops.append(op)

    def step(profile):
        if time.monotonic()-stage_started > args.max_seconds:
            raise TimeoutError('Profiling reached its wall-clock budget')
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        timings={}
        timestamps={}
        started=time.perf_counter()

        def run(name, operation):
            if not profile:
                return operation()
            before=torch.cuda.Event(enable_timing=True)
            after=torch.cuda.Event(enable_timing=True)
            t=time.perf_counter()
            before.record()
            value=operation()
            after.record()
            torch.cuda.synchronize()
            timings[name]=time.perf_counter()-t
            timestamps[name]=before.elapsed_time(after)
            return value

        x=run('clone_coordinates',lambda:positions.detach().clone().requires_grad_(True))
        tree=None if direct else run('build_tree',lambda:base.tree_for(x,anchors,levels))
        prepared=None if direct else run('traversal_partition',lambda:ops[0].prepare(x,tree))
        energy=x.sum()*0+theta.sum()*0
        for k,power in enumerate((1,6)):
            q=run(f'source_{power}',lambda:base.sources(x,theta,k))

            def evaluate_energy():
                result,_=ops[k].energy_bilinears(x,q,tree,prepared=prepared)
                return (result*x.new_tensor([.2,-.1,.03])).sum()

            energy=energy+run(f'energy_{power}',evaluate_energy)
        f=run('force_gradient',lambda:torch.autograd.grad(-energy,x,create_graph=True,retain_graph=True)[0])
        run('loss_backward',lambda:base.objective(energy,f,len(x)).backward())
        run('adam',optimizer.step)
        torch.cuda.synchronize()
        total=time.perf_counter()-started
        record={'wall_seconds':total,'max_allocated_GiB':torch.cuda.max_memory_allocated()/2**30}
        if profile:
            residual=total-sum(timings.values())
            assert residual >= -1e-8
            record.update(wall_segments_seconds=timings, unassigned_wall_seconds=max(0.,residual),
                          cuda_default_stream_elapsed_ms=timestamps)
        return record

    warmup=8
    samples=[]
    slices=[]
    record={'completed':False,'method':args.method,'N':1000,'positions_sha256':reference_hash,
            'source':str(args.source),'reference_record_sha256':hashlib.sha256(args.reference_record.read_bytes()).hexdigest(),
            'device':properties.name,'device_bytes':properties.total_memory,'torch':torch.__version__,
            'warmup':warmup,'formal_steps':samples,'profiled_steps':slices,
            'dtype':'float64','scope':'Synchronized mutually exclusive host-wall intervals. Each energy channel may share geometry or include both near/far kernels.'}

    def save():
        target=out/'measurements.json'
        tmp=target.with_suffix('.writing')
        tmp.write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
        tmp.replace(target)

    save()
    for _ in range(warmup):
        step(False)
    for i in range(5):
        samples.append(step(False))
        slices.append(step(True))
        save()
        print(args.method,i+1,samples[-1]['wall_seconds'],slices[-1]['wall_seconds'],flush=True)
    record['formal_median_wall_seconds']=statistics.median(r['wall_seconds'] for r in samples)
    record['profiled_median_wall_seconds']=statistics.median(r['wall_seconds'] for r in slices)
    record['elapsed_seconds']=time.monotonic()-stage_started
    record['completed']=True
    save()


if __name__=='__main__':
    main()
