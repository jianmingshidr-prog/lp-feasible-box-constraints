#!/usr/bin/env python3
"""Matched, serial geometry ablation and unchanged LP-Newton comparison.

Imported v1.0.0 solver sources are never edited. Pure dual pricing changes
only the geometric_direction hook to return None, bypassing all geometry.
Timed region includes solver setup, phase I when required by the method,
and in-memory instrumentation. Loading, reference solves, accuracy checks,
and JSON serialization are outside. Functions patch globals temporarily:
run_method is deliberately non-reentrant and must be called serially.
"""
from pathlib import Path
import argparse
from collections import Counter
from contextlib import contextmanager
import fcntl
from datetime import datetime, timezone
import hashlib
import inspect
import itertools
import json
import os
import platform
import sys
import time

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(EXP))
import benchmark as B  # sets all BLAS thread variables before importing NumPy
import supplementary_hybrid as G
np = B.np
METHODS = ('guarded_hybrid', 'pure_dual', 'lp_newton')
EXPECTED_BENCHMARK = 'e2730b517c7820d281161f108ccb0aac101f74ad0adf62fc6f18ec1f967b8ad2'
ACTIVE = False
ACCURACY_TOL = 1e-7
_LOCK_DEPTH = 0


@contextmanager
def serial_execution_lock():
    """Serialize all users of this driver, including the conditioning study."""
    global _LOCK_DEPTH
    if _LOCK_DEPTH:
        _LOCK_DEPTH += 1
        try: yield
        finally: _LOCK_DEPTH -= 1
        return
    with (HERE/'serial_execution.lock').open('a') as stream:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        _LOCK_DEPTH = 1
        try: yield
        finally:
            _LOCK_DEPTH = 0
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def json_safe(value):
    if isinstance(value,np.ndarray): return json_safe(value.tolist())
    if isinstance(value,np.generic): return json_safe(value.item())
    if isinstance(value,dict): return {k:json_safe(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)): return [json_safe(v) for v in value]
    if isinstance(value,float) and not np.isfinite(value): return None
    return value


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(json_safe(obj), indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def point_record(x, data, reference_value):
    if x is None:
        return None
    A,b,c,l,u = data
    x = np.asarray(x)
    finite = bool(np.all(np.isfinite(x)))
    if not finite:
        return {'x': json_safe(x), 'all_finite': False, 'objective': None,
                'scaled_equality_residual': None, 'bound_violation': None,
                'relative_reference_gap': None}
    return {'x': x.tolist(), 'all_finite': True, 'objective': float(c @ x),
            'scaled_equality_residual': float(np.max(abs(A @ x - b))/(1+np.max(abs(b)))),
            'bound_violation': float(max(0,np.max(l-x),np.max(x-u))),
            'relative_reference_gap': float(abs(c @ x-reference_value)/(1+abs(reference_value)))}


def geometry_disabled(V, res, A, b, c, q, gamma, rec, iteration):
    """Pure-dual ablation: skip compression, SVD, affine solve and geometry."""
    rec.state['geometry_skipped_iterations'] += 1
    return None, None


class MatchedRecorder(G.Recorder):
    """Use identical acceptance tests, recording in memory without timed I/O."""
    def __init__(self, data, reference, method):
        super().__init__(data, reference, path=None)
        self.method = method
        self.last_V = None
        self.last_weights = None
        self.state['geometry_skipped_iterations'] = 0

    def checkpoint(self, *args, **kwargs):
        # The unchanged loop labels v=None as a guard. Geometry is deliberately
        # disabled in pure_dual, so label that branch accurately in its trace.
        if self.method == 'pure_dual' and self.state['safeguard_trace']:
            self.state['safeguard_trace'][-1]['reason'] = 'geometry_disabled'

    def master(self, x, weights, V, gamma):
        super().master(x, weights, V, gamma)
        # Arrays are replaced, not mutated, by the frozen loop; retain references
        # and serialize only after timing. Avoid an O(n*pool) copy per iteration.
        self.last_V = V
        self.last_weights = weights


def _oracle_contexts():
    mapping = {}
    for func in (G.guarded_hybrid, B.lp_newton, B.wolfe_project):
        lines, first = inspect.getsourcelines(func)
        for offset, line in enumerate(lines):
            if 'box_vertex(' not in line:
                continue
            if func is G.guarded_hybrid:
                context = ('initial_box_upper_bound' if 'U=float' in line else
                           'geometric_upper_bound' if 'pi=-v' in line else
                           'geometric_candidate' if 'minimize=True' in line else 'dual_pricing')
            elif func is B.lp_newton:
                context = 'initial_box_upper_bound' if 'gamma=float' in line else 'newton_upper_bound'
            else:
                context = 'wolfe_initialization' if 'V=box_vertex' in line else 'wolfe_pricing'
            mapping[(func.__code__, first+offset)] = context
    return mapping


ORACLE_CONTEXTS = _oracle_contexts()


def _run_method_unlocked(data, method, limit, reference_value):
    """Return complete saved observations for one measured method/input run."""
    global ACTIVE
    if ACTIVE:
        raise RuntimeError('run_method is non-reentrant; run serially')
    if method not in METHODS or not (limit > 0):
        raise ValueError((method, limit))
    ACTIVE = True
    original = (B.lp, B.box_vertex, B.wolfe_project, B.check_deadline,
                G.geometric_direction, B.DEADLINE)
    old_lp, old_box, old_project, old_check, old_geometry, old_deadline = original
    metrics = {'lp_calls_attempted': 0, 'lp_calls_completed': 0,
               'phase_i_lp_wall_s': 0., 'master_lp_wall_s': 0., 'lp_wall_s': 0.,
               'lp_simplex_iterations_completed': 0,
               'box_oracle_calls': 0, 'box_oracle_wall_s': 0.,
               'box_oracle_calls_by_context': {}, 'box_oracle_wall_s_by_context': {},
               'geometry_calls': 0, 'geometry_wall_s': 0.,
               'newton_iterations_started': 0, 'completed_projections': 0,
               'projection_wall_s': 0., 'completed_wolfe_major': 0,
               'completed_wolfe_minor': 0, 'completed_projection_oracle_calls': 0}
    lp_trace = []; projection_trace = []; newton_target_trace = []
    latest_projection = {}; last_lp = {}; rec = None

    def timed_lp(*args, **kwargs):
        metrics['lp_calls_attempted'] += 1
        stage = 'phase_i' if metrics['lp_calls_attempted'] == 1 else 'master'
        start = time.perf_counter()
        event = {'call': metrics['lp_calls_attempted'], 'stage': stage,
                 'variables': int(len(args[0])), 'completed': False}
        try:
            r = old_lp(*args, **kwargs)
            metrics['lp_calls_completed'] += 1
            metrics['lp_simplex_iterations_completed'] += int(r.nit)
            event.update(completed=True, simplex_iterations=int(r.nit), objective_min=float(r.fun))
            last_lp[stage] = r
            return r
        except Exception as exc:
            event['error'] = str(exc)
            raise
        finally:
            elapsed = time.perf_counter()-start
            metrics['lp_wall_s'] += elapsed
            metrics[stage+'_lp_wall_s'] += elapsed
            event['wall_s'] = elapsed
            lp_trace.append(event)

    def timed_box(*args, **kwargs):
        frame = sys._getframe(1)
        context = ORACLE_CONTEXTS.get((frame.f_code, frame.f_lineno), 'other')
        start = time.perf_counter()
        try:
            return old_box(*args, **kwargs)
        finally:
            elapsed = time.perf_counter()-start
            metrics['box_oracle_calls'] += 1
            metrics['box_oracle_wall_s'] += elapsed
            counts = metrics['box_oracle_calls_by_context']; times = metrics['box_oracle_wall_s_by_context']
            counts[context] = counts.get(context,0)+1
            times[context] = times.get(context,0.)+elapsed

    def timed_geometry(*args, **kwargs):
        metrics['geometry_calls'] += 1
        start = time.perf_counter()
        try:
            return old_geometry(*args, **kwargs)
        finally:
            metrics['geometry_wall_s'] += time.perf_counter()-start

    def timed_projection(*args, **kwargs):
        metrics['newton_iterations_started'] += 1
        iteration = metrics['newton_iterations_started']
        M,q = args[:2]
        newton_target_trace.append({'iteration': iteration, 'target': q, 'completed': False})
        start = time.perf_counter()
        try:
            x,V,w,stat = old_project(*args, **kwargs)
            latest_projection.update(x=x, vertices=V, weights=w)
            metrics['completed_projections'] += 1
            metrics['completed_wolfe_major'] += int(stat['wolfe_major'])
            metrics['completed_wolfe_minor'] += int(stat['wolfe_minor'])
            metrics['completed_projection_oracle_calls'] += int(stat['oracle_calls'])
            A,b,c,l,u = data
            projection_trace.append({'iteration': iteration, 'support_size': int(V.shape[1]),
                'objective': float(c @ x),
                'scaled_equality_residual': float(np.max(abs(A @ x-b))/(1+np.max(abs(b)))),
                'x': x, 'projection_residual': M @ x-q,
                'support_vertices': V.T, 'support_weights': w, **stat})
            newton_target_trace[-1]['completed'] = True
            return x,V,w,stat
        finally:
            metrics['projection_wall_s'] += time.perf_counter()-start

    def deadline_check():
        if B.DEADLINE is not None and time.perf_counter() >= B.DEADLINE:
            raise TimeoutError(f'{limit:g}-second wall time limit')

    B.lp = timed_lp; B.box_vertex = timed_box; B.wolfe_project = timed_projection
    B.check_deadline = deadline_check
    G.geometric_direction = geometry_disabled if method == 'pure_dual' else timed_geometry
    error = ''; solver_status = 'completed'; counts = {}; history = []; x = None
    started_utc = utc_now()
    start_wall = time.perf_counter(); start_cpu = time.process_time()
    B.PILOT_CPU_START = start_cpu
    B.DEADLINE = start_wall + limit
    try:
        if method == 'lp_newton':
            x,counts,history = B.lp_newton(*data)
        else:
            rec = MatchedRecorder(data, reference_value, method)
            x = G.guarded_hybrid(data, rec)
    except Exception as exc:
        error = str(exc)
        timed_out = (isinstance(exc, TimeoutError) or 'time limit' in error.lower()
                     or time.perf_counter() >= B.DEADLINE)
        solver_status = 'time_limit' if timed_out else 'numerical_failure'
        x = latest_projection.get('x') if method == 'lp_newton' else (rec.latest_x if rec else None)
    finally:
        cpu_s = time.process_time()-start_cpu; wall_s = time.perf_counter()-start_wall
        B.lp,B.box_vertex,B.wolfe_project,B.check_deadline,G.geometric_direction,B.DEADLINE = original
        ACTIVE = False
    # Everything below this line is outside the measured region.
    terminal = point_record(x, data, reference_value)
    feasible = bool(terminal and terminal['all_finite'] and
                    max(terminal['scaled_equality_residual'],terminal['bound_violation']) <= ACCURACY_TOL)
    accurate = bool(feasible and terminal['relative_reference_gap'] <= ACCURACY_TOL)
    status = 'accuracy_failure' if solver_status == 'completed' and not accurate else solver_status
    success = status == 'completed'
    row = {'method': method, 'solver_status': solver_status, 'status': status, 'error': error,
           'started_utc': started_utc, 'wall_limit_s': limit, 'wall_s': wall_s, 'cpu_s': cpu_s,
           'reference_objective': reference_value, 'terminal_point': terminal,
           'passes_primal_checks': feasible, 'passes_accuracy_checks': accurate,
           'successful': success, 'metrics': metrics, 'lp_trace': lp_trace,
           'projection_trace': projection_trace, 'newton_target_trace': newton_target_trace,
           'newton_returned_counts': counts, 'newton_returned_history': history,
           'terminal_role': ('accepted_solution' if success else
               'latest_completed_projection_not_certified_feasible' if method == 'lp_newton' else
               'last_accepted_incumbent_not_certified_optimal' if feasible else 'last_computed_point')}
    if method != 'lp_newton' and rec is not None:
        row['hybrid_state'] = rec.state
        if rec.last_V is not None:
            ix = np.flatnonzero(rec.last_weights > 0)
            row['final_master_support'] = {'pool_indices': ix.tolist(),
                'vertices': rec.last_V[:,ix].T.tolist(), 'weights': rec.last_weights[ix].tolist(),
                'pool_size': int(rec.last_V.shape[1])}
        else:
            row['final_master_support'] = None
        if 'master' in last_lp:
            dual = -np.asarray(last_lp['master'].eqlin.marginals)
            A,b,c,l,u = data; d = c-A.T @ dual[:-1]
            priced = old_box(d,l,u)
            row['last_master_dual'] = {'pi': dual[:-1].tolist(), 'alpha': float(dual[-1]),
                                      'box_upper_bound': float(dual[:-1] @ b+d @ priced)}
    else:
        row['hybrid_state'] = None
        row['final_master_support'] = None
        if latest_projection:
            row['final_projection_support'] = {
                'vertices': latest_projection['vertices'].T.tolist(),
                'weights': latest_projection['weights'].tolist()}
    return json_safe(row)


def run_method(data, method, limit, reference_value):
    """Public API; acquire the shared process lock outside the timed region."""
    with serial_execution_lock():
        return _run_method_unlocked(data, method, limit, reference_value)


def warmup():
    data = (np.array([[1.,-2.]]),np.array([0.]),np.array([2.,1.]),np.zeros(2),np.ones(2))
    rows = [run_method(data,m,10.,2.5) for m in METHODS]
    if not all(r['successful'] for r in rows):
        raise RuntimeError('Warmup check failed: '+repr([(r['method'],r['status'],r['error']) for r in rows]))
    return [{'method':r['method'],'status':r['status'],'wall_s':r['wall_s']} for r in rows]


def source_hashes():
    return {str(p.relative_to(EXP)):digest(p) for p in
            (EXP/'benchmark.py',EXP/'supplementary_hybrid.py',Path(__file__))}


def build_protocol():
    manifest = json.loads((EXP/'instance_manifest.json').read_text())
    family_order = {'fhyz2009':0,'dense_feasible':1,'designed_degenerate':2}
    items = sorted(manifest,key=lambda x:(family_order[x['family']],x['m'],x['n'],x['seed']))
    permutations = list(itertools.permutations(METHODS))
    repeat_groups = {('fhyz2009',10,200),('dense_feasible',10,40),('dense_feasible',20,80),
                     ('dense_feasible',30,120),('designed_degenerate',10,40),('designed_degenerate',20,80)}
    sensitivity_groups = {('fhyz2009',50,350),('fhyz2009',100,500),('designed_degenerate',30,120)}
    schedule = []
    def add(stage, item, trial, limit, order_index):
        case = Path(item['file']).stem
        for order_position,method in enumerate(permutations[order_index%6]):
            schedule.append({'run_id':f'{stage}__{case}__r{trial}__{method}',
                'stage':stage,'trial':trial,'method':method,'limit_s':limit,
                'order_position':order_position,'method_order':list(permutations[order_index%6]),
                'instance_id':case,**item})
    for i,item in enumerate(items): add('primary',item,1,60.,i)
    repeats = [x for x in items if x['seed']==20261128 and (x['family'],x['m'],x['n']) in repeat_groups]
    for trial in (2,3):
        for item in repeats:
            original_index = items.index(item)
            primary_order = permutations[original_index % 6]
            offset = trial-1
            rotated_order = primary_order[offset:] + primary_order[:offset]
            add('repeat',item,trial,60.,permutations.index(rotated_order))
    sensitivity = [x for x in items if x['seed']==20261128 and (x['family'],x['m'],x['n']) in sensitivity_groups]
    for i,item in enumerate(sensitivity): add('sensitivity',item,1,180.,i+3)
    assert len(schedule)==225
    return {'study':'matched_guarded_geometry_ablation_v2', 'created_utc':utc_now(),
        'frozen_before_first_measured_run':True,'source_sha256':source_hashes(),
        'instance_manifest_sha256':digest(EXP/'instance_manifest.json'),
        'methods':list(METHODS),'schedule':schedule,'planned_runs':225,
        'stages':{'primary':180,'repeat':36,'sensitivity':9},
        'thread_policy':'one thread per solver; all measured runs serialized under matched_v2/serial_execution.lock',
        'timing':'perf_counter and process_time; includes algorithm setup, required initialization/phase I and in-memory instrumentation; excludes imports, input loading, reference solve, validation and JSON writes',
        'reference':'saved direct HiGHS reference objective from v1.0.0; not an independent conditioning certificate',
        'acceptance':{'scaled_equality_residual':ACCURACY_TOL,'absolute_bound_violation':ACCURACY_TOL,'relative_reference_objective_gap':ACCURACY_TOL},
        'initialization':'both column-generation modes use identical included phase I and threshold decomposition; LP-Newton uses its own included initialization and no extra phase-I LP',
        'ablation':'pure_dual calls unchanged guarded_hybrid, replacing only geometric_direction by a hook returning None; no compression/SVD/affine pricing; identical phase I, master and dual safeguard',
        'instrumentation':'in-memory scalar master/support/safeguard/LP traces, all oracle counters, final active supports and terminal vectors; completed Newton projection vectors/supports; partial interrupted Wolfe major/minor counts are not inferred',
        'order':'six method permutations cycle over primary cases; each repeated case cyclically rotates its primary order so every method occupies each position once across three trials; sensitivity order declared in schedule',
        'cutoff_scope':'60 seconds is a practical common budget, not a complexity bound; the three declared cases are also run at 180 seconds',
        'repeats_scope':'six groups selected before results, first seed 20261128, two additional trials; no claim of repeated timings for all 60 cases',
        'resume':'completed per-run JSON files immutable and skipped; an interrupted run with no final JSON may be restarted, with the attempt history retained'}


def prepare():
    assert digest(EXP/'benchmark.py')==EXPECTED_BENCHMARK
    path=HERE/'protocol.json'
    if path.exists():
        protocol=json.loads(path.read_text())
        if protocol['source_sha256']!=source_hashes():
            raise RuntimeError('Driver or solver source changed after protocol freeze')
    else:
        protocol=build_protocol(); save_json(path,protocol)
    return protocol


def _run_study_locked():
    protocol=prepare()
    runtime = {'python':sys.version,'numpy':np.__version__,'scipy':B.scipy.__version__,
               'platform':platform.platform(),'machine':platform.machine(),'logical_cpus':os.cpu_count(),
               'thread_environment':{k:os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS')},
               'lp_options':B.LP_OPTIONS,'run_started_utc':utc_now(),'source_sha256':source_hashes(),
               'protocol_sha256':digest(HERE/'protocol.json')}
    runlog=HERE/'attempts.jsonl'
    warm=warmup();runtime['warmup']=warm
    # Each invocation has a distinct environment file, preserving resume provenance.
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    save_json(HERE/'sessions'/f'{stamp}.json',runtime)
    originals=json.loads((EXP/'results_full.json').read_text())
    references={(x['family'],x['m'],x['n'],x['seed']):x['objective'] for x in originals if x['method']=='highs_ds'}
    outdir=HERE/'runs';outdir.mkdir(exist_ok=True)
    for i,job in enumerate(protocol['schedule'],1):
        path=outdir/(job['run_id']+'.json')
        if path.exists():
            old=json.loads(path.read_text())
            assert old['run_id']==job['run_id'] and old['input_sha256']==job['sha256']
            continue
        input_path=EXP/job['file'];assert digest(input_path)==job['sha256']
        with np.load(input_path) as arr: data=tuple(arr[k].copy() for k in ('A','b','c','l','u'))
        attempt={'event':'start','run_id':job['run_id'],'utc':utc_now(),'session':stamp}
        with runlog.open('a') as f:f.write(json.dumps(attempt)+'\n')
        print(f'START {i}/225 {job["stage"]} {job["instance_id"]} {job["method"]} {job["limit_s"]:g}s',flush=True)
        result=run_method(data,job['method'],job['limit_s'],references[tuple(job[k] for k in ('family','m','n','seed'))])
        if job['family']=='designed_degenerate':
            blocks=data[2].reshape(-1,4)
            exact_objective=float(np.sum(blocks[:,0]+blocks[:,2]+np.maximum(blocks[:,1],blocks[:,3])))
            point=result['terminal_point']
            independent_error=None if not point or not point['all_finite'] else abs(point['objective']-exact_objective)/(1+abs(exact_objective))
            result['independent_analytic_check']={'optimum':exact_objective,
                'formula':'sum over blocks of c[0]+c[2]+max(c[1],c[3]); positive costs and x0-2*x1+x2-2*x3=0',
                'relative_objective_error':independent_error,
                'passes':bool(independent_error is not None and independent_error<=ACCURACY_TOL and result['passes_primal_checks'])}
            if result['solver_status']=='completed' and not result['independent_analytic_check']['passes']:
                result.update(status='accuracy_failure',successful=False,terminal_role='returned_point_failing_independent_validation')
        result.update({k:job[k] for k in ('run_id','stage','trial','order_position','method_order','instance_id','family','m','n','seed')})
        result.update(input_file=job['file'],input_sha256=job['sha256'],session=stamp,
                      protocol_sha256=digest(HERE/'protocol.json'),source_sha256=protocol['source_sha256'])
        save_json(path,result)
        with runlog.open('a') as f:f.write(json.dumps({'event':'finish','run_id':job['run_id'],'utc':utc_now(),'session':stamp,'status':result['status'],'wall_s':result['wall_s']})+'\n')
        print(f'DONE {i}/225 {result["method"]} {result["status"]} wall={result["wall_s"]:.6f}s',flush=True)
    assert source_hashes()==protocol['source_sha256']
    rows=[json.loads((outdir/(job['run_id']+'.json')).read_text()) for job in protocol['schedule']]
    save_json(HERE/'results.json',rows)
    print('COMPLETE 225 matched runs; input/source hashes unchanged.',flush=True)


def run_study():
    with serial_execution_lock():
        return _run_study_locked()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['prepare','run','smoke'])
    args=p.parse_args()
    if args.action=='prepare':
        protocol=prepare();print(f'Protocol prepared: {len(protocol["schedule"])} measured runs.')
    elif args.action=='run':run_study()
    else:
        rows=warmup();save_json(HERE/'development'/'smoke.json',rows);print(json.dumps(rows,indent=2))


if __name__=='__main__':main()
