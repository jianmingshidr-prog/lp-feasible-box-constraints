#!/usr/bin/env python3
"""Resume the frozen study after an external execution interruption.
Solver/generator implementations in benchmark.py are imported unchanged.
"""
from pathlib import Path
import csv,json,hashlib,sys,platform,os,time
import benchmark as B
import numpy as np
import scipy
HERE=Path(__file__).resolve().parent
RESULT=HERE/'results_full.json'
records=json.loads(RESULT.read_text()) if RESULT.exists() else []
hist_path=HERE/'histories_full.json'
histories=json.loads(hist_path.read_text()) if hist_path.exists() else {}
completed={(r['family'],r['m'],r['n'],r['seed'],r['method']) for r in records}
initial_records=len(records)
initial_instances=sorted(set((r['family'],r['m'],r['n'],r['seed']) for r in records))
if not (HERE/'interruption.json').exists():
    (HERE/'interruption.json').write_text(json.dumps({
        'reason':'External conversation execution interruption; original benchmark process was confirmed absent before resumption.',
        'completed_instances_preserved':len(initial_instances),
        'completed_records_preserved':initial_records,
        'interrupted_instance':{'family':'fhyz2009','m':100,'n':500,'seed':20261128},
        'handling':'The interrupted 21st instance is rerun completely. The old log retains its partial attempt; its unsaved timings are not mixed into the final table.',
        'history_limitation':'Original benchmark.py checkpointed results but wrote detailed histories only at end. Per-iterate feasibility maxima remain in all completed hybrid records. Detailed histories of the first 20 instances were lost on interruption; histories_full.json contains available later histories only.',
        'benchmark_source_sha256':hashlib.sha256((HERE/'benchmark.py').read_bytes()).hexdigest(),
        'completed_instance_keys':initial_instances},indent=2))
    (HERE/'run_interrupted.log').write_bytes((HERE/'run.log').read_bytes())

def save():
    RESULT.write_text(json.dumps(records,indent=2))
    hist_path.write_text(json.dumps(histories,indent=2))
    columns=sorted(set().union(*(r.keys() for r in records)))
    with (HERE/'results_full.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=columns);w.writeheader();w.writerows(records)

B.verify_small()
groups=[('fhyz2009',10,200),('fhyz2009',50,350),('fhyz2009',100,500),
        ('dense_feasible',10,40),('dense_feasible',20,80),('dense_feasible',30,120),
        ('designed_degenerate',10,40),('designed_degenerate',20,80),('designed_degenerate',30,120)]
for family,m,n in groups:
    for idx in range(10 if family=='fhyz2009' else 5):
        seed=20261128+idx; key=(family,m,n,seed)
        if all((*key,name) in completed for name in ('highs_ds','hybrid','lp_newton')): continue
        data=B.generate(family,m,n,seed);A,b,c,l,u=data
        tag=f'{family}_m{m}_n{n}_s{seed}'
        path=HERE/'instances'/(tag+'.npz')
        if path.exists():
            existing=np.load(path)
            assert all(np.array_equal(existing[name],value) for name,value in zip(('A','b','c','l','u'),data))
        else: np.savez_compressed(path,A=A,b=b,c=c,l=l,u=u)
        # Reference is computed before timed algorithms; any already saved reference
        # timing remains untouched when this driver is resumed again.
        cpu=time.process_time();wall=time.perf_counter();reference=B.lp(-c,A,b,list(zip(l,u)))
        ref_cpu=time.process_time()-cpu;ref_wall=time.perf_counter()-wall
        if (*key,'highs_ds') not in completed:
            records.append(dict(family=family,m=m,n=n,seed=seed,method='highs_ds',status='ok',cpu_s=ref_cpu,wall_s=ref_wall,objective=-reference.fun,relative_objective_error=0.,scaled_equality_residual=float(np.max(abs(A@reference.x-b))/(1+np.max(abs(b)))),bound_violation=float(max(0,np.max(l-reference.x),np.max(reference.x-u))),iterations=reference.nit))
            completed.add((*key,'highs_ds'));save()
        order=[('hybrid',B.hybrid),('lp_newton',B.lp_newton)]
        if idx%2: order.reverse()
        for name,fun in order:
            if (*key,name) in completed: continue
            x,counts,h,cpu,wall,error=B.measure(fun,data)
            record=dict(family=family,m=m,n=n,seed=seed,method=name,status='failed' if error else 'ok',cpu_s=cpu,wall_s=wall,error=error,**counts)
            if x is not None:
                record.update(objective=float(c@x),relative_objective_error=float(abs(c@x+reference.fun)/(1+abs(reference.fun))),scaled_equality_residual=float(np.max(abs(A@x-b))/(1+np.max(abs(b)))),bound_violation=float(max(0,np.max(l-x),np.max(x-u))))
                if max(record['relative_objective_error'],record['scaled_equality_residual'],record['bound_violation'])>1e-7:record['status']='accuracy_failed'
            records.append(record);histories[tag+'_'+name]=h;completed.add((*key,name));save()
            print(tag,name,record['status'],f'{cpu:.4f}s',error,flush=True)
env={'python':sys.version,'numpy':np.__version__,'scipy':scipy.__version__,'platform':platform.platform(),'machine':platform.machine(),'processor':platform.processor(),'logical_cpus':os.cpu_count(),'date_local':'2026-11-28','timing':'time.process_time and time.perf_counter; one measured completed attempt per method per instance; verification warmup; alternating algorithm order; instance generation excluded; phase I included; run resumed after external interruption (see interruption.json)','lp_method':'scipy.optimize.linprog highs-ds','lp_options':B.LP_OPTIONS,'per_run_wall_limit_s':B.TIME_LIMIT_S,'source_sha256':hashlib.sha256((HERE/'benchmark.py').read_bytes()).hexdigest(),'resume_driver_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'thread_environment':{k:os.environ[k] for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS')}}
if (HERE/'hardware.json').exists():env.update(json.loads((HERE/'hardware.json').read_text()))
(HERE/'environment.json').write_text(json.dumps(env,indent=2))
print('COMPLETE:',len(records),'records',flush=True)
