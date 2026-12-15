#!/usr/bin/env python3
"""Frozen serial comparison; all writes confined to persistent_v3.

prepare creates the schedule before measurements. run verifies every source,
protocol and input hash, writes one immutable result per attempt, and resumes
only missing results. summarize reads saved observations without solving LPs.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time
sys.dont_write_bytecode = True
import persistent as P

B, np, HERE, EXP = P.B, P.np, P.HERE, P.EXP
sys.path.insert(0, str(EXP/'matched_v2'))
import matched_driver as M
METHODS = ('persistent_affine', 'persistent_dual', 'persistent_intrinsic', 'lp_newton', 'direct_highs')
SOURCE_PATHS = (HERE/'persistent.py', Path(__file__), EXP/'benchmark.py',
                EXP/'supplementary_hybrid.py', EXP/'matched_v2/matched_driver.py')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def utc():
    return datetime.now(timezone.utc).isoformat()


def save(path, value):
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(M.json_safe(value), indent=2, allow_nan=False)+'\n')
    tmp.replace(path)


def source_hashes():
    return {str(p.relative_to(EXP)): sha(p) for p in SOURCE_PATHS}


def prepare():
    target = HERE/'protocol.json'
    if target.exists():
        raise RuntimeError('protocol exists; do not silently replace a frozen study')
    manifest = json.loads((EXP/'instance_manifest.json').read_text())
    order = {'fhyz2009': 0, 'dense_feasible': 1, 'designed_degenerate': 2}
    cases = sorted(manifest, key=lambda r: (order[r['family']], r['m'], r['n'], r['seed']))
    selected = {('fhyz2009', 50, 350), ('fhyz2009', 100, 500), ('designed_degenerate', 30, 120)}
    sensitivity = [r for r in cases if (r['family'], r['m'], r['n']) in selected and r['seed'] == 20261128]
    schedule = []
    for stage, items, limit in [('primary', cases, 60.), ('sensitivity', sensitivity, 180.)]:
        for i, case in enumerate(items):
            shift = i % len(METHODS)
            method_order = METHODS[shift:]+METHODS[:shift]
            for position, method in enumerate(method_order):
                identity = f"{case['family']}_m{case['m']}_n{case['n']}_s{case['seed']}"
                schedule.append({**case, 'instance_id': identity, 'stage': stage, 'trial': 1,
                    'method': method, 'limit_s': limit, 'order_position': position,
                    'method_order': method_order, 'run_id': f'{stage}__{identity}__{method}'})
    assert len(cases) == 60 and len(sensitivity) == 3 and len(schedule) == 315
    for method in METHODS:
        positions = Counter(r['order_position'] for r in schedule if r['stage'] == 'primary' and r['method'] == method)
        assert set(positions.values()) == {12}
    protocol = {'study': 'persistent_master_intrinsic_comparison_v3', 'created_utc': utc(),
        'frozen_before_first_measured_run': True, 'methods': METHODS, 'schedule': schedule,
        'source_sha256': source_hashes(), 'instance_manifest_sha256': sha(EXP/'instance_manifest.json'),
        'references_sha256': sha(EXP/'results_full.json'), 'master_options': P.MASTER_OPTIONS,
        'study_design': '60 primary inputs x 5 methods; three prespecified 180-second cases x 5 methods',
        'sensitivity_selection': 'same first-seed difficult cases as v1.1.0, fixed before this study',
        'timing_includes': ['phase I where required', 'persistent model creation', 'row-space SVD for I',
                           'all support/pricing/master operations', 'in-memory diagnostic recording'],
        'timing_excludes': ['input loading', 'external accuracy validation', 'JSON serialization'],
        'thread_policy': 'serial methods; one HiGHS/BLAS thread; no concurrent timed workers',
        'accuracy_tolerance': 1e-7, 'reference_policy': 'saved HiGHS objective; analytic check for degenerate family',
        'limitations': ['single machine and one primary observation per method/input',
                       'no inference of floating-point row invariance from exact intrinsic formula',
                       'all failed attempts preserved', 'persistent master uses primal simplex strategy 4',
                       'private SciPy HiGHS binding version recorded', 'no modification of v1.0/v1.1 records']}
    save(target, protocol)
    print(json.dumps({'protocol': str(target), 'sha256': sha(target), 'attempts': len(schedule)}), flush=True)


def direct_highs(data, limit, reference):
    A, b, c, l, u = data
    old_deadline = B.DEADLINE
    start_wall, start_cpu = time.perf_counter(), time.process_time()
    B.DEADLINE = start_wall+limit
    solver_status, error, x, nit = 'completed', '', None, None
    try:
        result = B.lp(-c, A, b, list(zip(l, u)))
        x, nit = result.x, int(result.nit)
    except Exception as exc:
        error = str(exc)
        solver_status = 'time_limit' if isinstance(exc, TimeoutError) or time.perf_counter() >= B.DEADLINE else 'numerical_failure'
    finally:
        cpu, wall = time.process_time()-start_cpu, time.perf_counter()-start_wall
        B.DEADLINE = old_deadline
    point = M.point_record(x, data, reference)
    accurate = bool(point and point['all_finite'] and max(point[k] for k in
                    ('scaled_equality_residual', 'bound_violation', 'relative_reference_gap')) <= 1e-7)
    status = 'accuracy_failure' if solver_status == 'completed' and not accurate else solver_status
    return {'method': 'direct_highs', 'solver_status': solver_status, 'status': status,
            'error': error, 'wall_limit_s': limit, 'cpu_s': cpu, 'wall_s': wall,
            'terminal_point': point, 'reference_objective': reference, 'simplex_iterations': nit,
            'successful': status == 'completed', 'passes_accuracy_checks': accurate}


def observe(data, method, limit, reference):
    if method.startswith('persistent_'):
        return P.run_method(data, method.removeprefix('persistent_'), limit, reference)
    if method == 'lp_newton':
        # Internal function performs no file writes; this driver supplies its
        # own lock in the new directory, avoiding the frozen v2 lock file.
        return M._run_method_unlocked(data, method, limit, reference)
    return direct_highs(data, limit, reference)


def run(stage, max_attempts, max_wall):
    protocol_path = HERE/'protocol.json'
    protocol = json.loads(protocol_path.read_text())
    protocol_hash = sha(protocol_path)
    if protocol['source_sha256'] != source_hashes():
        raise RuntimeError('source changed after protocol freeze')
    if protocol['instance_manifest_sha256'] != sha(EXP/'instance_manifest.json') or protocol['references_sha256'] != sha(EXP/'results_full.json'):
        raise RuntimeError('frozen inputs or references changed')
    originals = json.loads((EXP/'results_full.json').read_text())
    references = {(r['family'], r['m'], r['n'], r['seed']): r['objective'] for r in originals if r['method'] == 'highs_ds'}
    (HERE/'runs').mkdir(exist_ok=True)
    session_start = time.perf_counter()
    attempted = 0
    with (HERE/'serial_execution.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        # Warm up every method only on a fixed two-variable example.
        tiny = (np.array([[1., -2.]]), np.zeros(1), np.array([2., 1.]), np.zeros(2), np.ones(2))
        warmup = [observe(tiny, method, 5., 2.5) for method in METHODS]
        if not all(r['successful'] for r in warmup):
            raise RuntimeError('fixed warmup failed')
        environment = {'started_utc': utc(), 'python': sys.version, 'executable': sys.executable,
            'numpy': np.__version__, 'scipy': B.scipy.__version__, 'highs': P.H._Highs().version(),
            'platform': platform.platform(), 'machine': platform.machine(), 'logical_cpus': os.cpu_count(),
            'thread_environment': {k: os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS')},
            'protocol_sha256': protocol_hash, 'source_sha256': source_hashes(),
            'warmup': [{'method': r['method'], 'status': r['status']} for r in warmup]}
        session_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        (HERE/'sessions').mkdir(exist_ok=True)
        save(HERE/'sessions'/f'{session_id}.json', environment)
        for item in protocol['schedule']:
            if stage != 'all' and item['stage'] != stage:
                continue
            path = HERE/'runs'/(item['run_id']+'.json')
            if path.exists():
                old = json.loads(path.read_text())
                if old['protocol_sha256'] != protocol_hash:
                    raise RuntimeError('existing record belongs to different protocol')
                continue
            if max_attempts is not None and attempted >= max_attempts:
                break
            if max_wall is not None and time.perf_counter()-session_start >= max_wall:
                break
            input_path = EXP/item['file']
            if sha(input_path) != item['sha256']:
                raise RuntimeError('input hash mismatch: '+str(input_path))
            with np.load(input_path) as stored:
                data = tuple(stored[k].copy() for k in ('A', 'b', 'c', 'l', 'u'))
            reference = references[(item['family'], item['m'], item['n'], item['seed'])]
            started = utc()
            with (HERE/'attempts.jsonl').open('a') as log:
                log.write(json.dumps({'event': 'start', 'run_id': item['run_id'], 'utc': started})+'\n')
                log.flush()
            print(json.dumps({'event': 'start', 'run_id': item['run_id']}), flush=True)
            result = observe(data, item['method'], item['limit_s'], reference)
            # Independent closed-form check for the designed family.
            if item['family'] == 'designed_degenerate' and result.get('terminal_point'):
                blocks = data[2].reshape(-1, 4)
                analytic = float(np.sum(blocks[:, 0]+blocks[:, 2]+np.maximum(blocks[:, 1], blocks[:, 3])))
                objective = result['terminal_point']['objective']
                gap = None if objective is None else abs(objective-analytic)/(1+abs(analytic))
                result['analytic_objective'] = analytic
                result['analytic_relative_gap'] = gap
                if result['successful'] and (gap is None or gap > 1e-7):
                    result.update(status='accuracy_failure', successful=False)
            record = {**result, **item, 'started_utc': started, 'finished_utc': utc(),
                      'protocol_sha256': protocol_hash, 'session_id': session_id,
                      'input_file': item['file'], 'input_sha256': item['sha256']}
            save(path, record)
            attempted += 1
            progress = {'event': 'finish', 'run_id': item['run_id'], 'status': result['status'],
                        'cpu_s': result['cpu_s'], 'wall_s': result['wall_s']}
            with (HERE/'attempts.jsonl').open('a') as log:
                log.write(json.dumps(progress)+'\n')
            print(json.dumps(progress), flush=True)
        fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
    summarize()


def summarize():
    records = [json.loads(p.read_text()) for p in sorted((HERE/'runs').glob('*.json'))]
    rows = []
    for r in records:
        p, state = r.get('terminal_point') or {}, r.get('hybrid_state') or {}
        solves = r.get('master_solve_trace', [])
        rows.append({**{k:r.get(k) for k in ('run_id','stage','method','family','m','n','seed','status','solver_status','cpu_s','wall_s')},
                     'objective': p.get('objective'), 'relative_reference_gap': p.get('relative_reference_gap'),
                     'scaled_equality_residual': p.get('scaled_equality_residual'), 'bound_violation': p.get('bound_violation'),
                     'master_solves': state.get('master_solves_completed'), 'outer_passes': state.get('algorithm3_iterations'),
                     'algorithm4_calls': state.get('algorithm4_calls'), 'geometry_wall_s': state.get('geometry_wall_s'),
                     'warm_master_solves': sum(s['basis_valid_at_start'] for s in solves) if solves else None,
                     'master_simplex_iterations': sum(s['simplex_iterations'] for s in solves) if solves else None,
                     'pool_size': state.get('current_pool_size'), 'error': r.get('error')})
    if rows:
        with (HERE/'all_run_summary.csv').open('w', newline='') as stream:
            writer=csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    primary = [r for r in records if r['stage'] == 'primary']
    counts = {method: dict(Counter(r['status'] for r in primary if r['method'] == method)) for method in METHODS}
    paired = []
    for lhs, rhs in [('persistent_affine','persistent_dual'),('persistent_intrinsic','persistent_dual'),('persistent_intrinsic','persistent_affine')]:
        left = {r['instance_id']:r for r in primary if r['method'] == lhs and r['successful']}
        right = {r['instance_id']:r for r in primary if r['method'] == rhs and r['successful']}
        common = sorted(left.keys() & right.keys())
        ratios = [left[k]['cpu_s']/right[k]['cpu_s'] for k in common]
        paired.append({'numerator': lhs, 'denominator': rhs, 'common_successes':len(common),
                       'median_paired_cpu_ratio':float(np.median(ratios)) if ratios else None,
                       'numerator_faster':sum(r < 1 for r in ratios)})
    summary={'attempts_saved':len(records), 'primary_attempts_saved':len(primary),
             'primary_status_counts': counts, 'paired_cpu':paired,
             'complete':len(records)==315, 'source_sha256':source_hashes()}
    save(HERE/'summary.json',summary)
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action', choices=('prepare','run','summarize'))
    parser.add_argument('--stage', choices=('all','primary','sensitivity'),default='all')
    parser.add_argument('--max-attempts',type=int)
    parser.add_argument('--max-wall',type=float)
    args=parser.parse_args()
    if args.action=='prepare': prepare()
    elif args.action=='run': run(args.stage,args.max_attempts,args.max_wall)
    else: summarize()
