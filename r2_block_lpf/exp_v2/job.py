#!/usr/bin/env python3
"""Run ONE (instance, method) attempt in a fresh interpreter; write runs/<run_id>.json."""
import sys, json, time, platform
sys.dont_write_bytecode = True
from common import *
sys.path[:0] = [str(ROOT/'blocklpf'), str(ROOT/'code_dec1'), str(ROOT/'code_dec1/matched_v2')]
import blocklpf as BL
sys.path.insert(0, str(ROOT/'blocklpf_v2'))
import blocklpf_v2 as BL2
BL2.OPT.update(V2_OPT)
B = BL.B
import matched_driver as MD

iid, mname, run_id = sys.argv[1], sys.argv[2], sys.argv[3]
meta = {r['id']: r for r in json.loads((HERE/'instance_manifest.json').read_text())}[iid]
with np.load(INST/meta['file']) as z:
    data = tuple(z[k].copy() for k in ('A', 'b', 'c', 'l', 'u'))
A, b, c, l, u = data
ref = meta['reference_objective']
kind, K = methods(meta['m'])[mname]
started = time.time()
row = {'run_id': run_id, 'instance': iid, 'family': meta['family'], 'm': meta['m'], 'n': meta['n'],
       'seed': meta['seed'], 'method': mname, 'kind': kind, 'K': K, 'limit_s': LIMIT_S,
       'reference_objective': ref, 'started_unix': started}
x = None
if kind in ('blf2', 'dual2'):
    r = BL2.run(data, K=K, pricing='geometric' if kind == 'blf2' else 'dual', reuse=True, limit=LIMIT_S)
    x = r.pop('x')
    r.pop('gamma_trace', None)
    row.update(r)
elif kind in ('blf', 'dual'):
    r = BL.run(data, K=K, pricing='geometric' if kind == 'blf' else 'dual', reuse=True, limit=LIMIT_S)
    x = r.pop('x')
    r.pop('gamma_trace', None)
    row.update(r)
elif kind == 'lp_newton':
    r = MD._run_method_unlocked(data, 'lp_newton', LIMIT_S, ref)
    tp = r.get('terminal_point') or {}
    x = np.asarray(tp['x']) if tp.get('x') is not None else None
    met = r.get('metrics') or {}
    sup = r.get('final_projection_support')
    row.update(status=r['solver_status'], error=r['error'], wall_s=r['wall_s'], cpu_s=r['cpu_s'],
               outer_iterations=met.get('newton_iterations_started'),
               wolfe_major=met.get('completed_wolfe_major'), wolfe_minor=met.get('completed_wolfe_minor'),
               oracle_calls=met.get('box_oracle_calls'),
               final_support=len(sup['weights']) if sup else None)
elif kind == 'highs':
    old = B.DEADLINE
    t0, c0 = time.perf_counter(), time.process_time()
    B.DEADLINE = t0+LIMIT_S
    status, err = 'completed', ''
    try:
        res = B.lp(-c, A, b, list(zip(l, u)))
        x = res.x; row['simplex_iterations'] = int(res.nit)
    except Exception as exc:
        err = str(exc); status = 'time_limit' if time.perf_counter() >= B.DEADLINE else 'numerical_failure'
    finally:
        row.update(wall_s=time.perf_counter()-t0, cpu_s=time.process_time()-c0, status=status, error=err)
        B.DEADLINE = old
# ---- outside the measured region: accuracy checks and solution file
if x is not None and np.all(np.isfinite(x)):
    obj = float(c@x)
    row.update(objective=obj, rel_error_vs_highs=abs(obj-ref)/(1+abs(ref)),
               eq_residual=float(np.max(abs(A@x-b))/(1+np.max(abs(b)))),
               bound_violation=float(max(0., np.max(l-x), np.max(x-u))))
    SOLS.mkdir(exist_ok=True)
    np.save(SOLS/f'{run_id}.npy', x)
    row['solution_file'] = f'solutions/{run_id}.npy'
acc = all(row.get(k) is not None and row[k] <= ACCURACY_TOL for k in ('rel_error_vs_highs', 'eq_residual', 'bound_violation'))
row['accurate'] = bool(acc)
row['success'] = bool(row['status'] == 'completed' and acc)
if row['status'] == 'completed' and not acc:
    row['status'] = 'accuracy_failure'
row['finished_unix'] = time.time()
RUNS.mkdir(exist_ok=True)
tmp = RUNS/f'{run_id}.json.tmp'
tmp.write_text(json.dumps(MD.json_safe(row), indent=1))
tmp.replace(RUNS/f'{run_id}.json')
print(json.dumps({k: row.get(k) for k in ('run_id', 'status', 'wall_s', 'rel_error_vs_highs')}), flush=True)
