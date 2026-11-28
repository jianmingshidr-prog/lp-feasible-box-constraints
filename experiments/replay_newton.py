#!/usr/bin/env python3
"""New diagnostic LP-Newton runs; never replace the original timing series.

The solver is imported unchanged. A wrapper records the returned point and
support after each completed Wolfe projection. A point retained on failure
is a box point and need not satisfy Ax=b; it is never called an LP solution.
"""
from pathlib import Path
import csv
import hashlib
import json
import time
import benchmark as B

HERE = Path(__file__).resolve().parent
np = B.np
EXPECTED_SOURCE = 'e2730b517c7820d281161f108ccb0aac101f74ad0adf62fc6f18ec1f967b8ad2'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def run():
    assert digest(HERE / 'benchmark.py') == EXPECTED_SOURCE
    manifest = json.loads((HERE / 'instance_manifest.json').read_text())
    original = json.loads((HERE / 'results_full.json').read_text())
    key = lambda row: tuple(row[k] for k in ('family', 'm', 'n', 'seed'))
    ref = {key(row): row['objective'] for row in original if row['method'] == 'highs_ds'}
    destination = HERE / 'supplementary_newton.json'
    records = json.loads(destination.read_text()) if destination.exists() else []
    completed = {key(row) for row in records}
    metadata = {
        'purpose': 'Separate diagnostic reruns: vectors and projection supports, not comparative timings.',
        'solver': 'unchanged benchmark.lp_newton with a recording wrapper around wolfe_project',
        'benchmark_sha256': EXPECTED_SOURCE,
        'driver_sha256': digest(Path(__file__)),
        'wall_limit_s': B.TIME_LIMIT_S,
        'threads': 1,
        'parallel_diagnostics_permitted': True,
        'failed_point_meaning': 'Most recent completed projection; possibly infeasible for Ax=b.',
        'support_history_scope': 'Support at each completed projection, not every Wolfe minor cycle.',
        'algorithm_3_iterations': 'not applicable to LP-Newton',
        'algorithm_4_calls': 'not applicable to LP-Newton',
        'original_timing_records_modified': False,
    }
    save_json(HERE / 'supplementary_newton_metadata.json', metadata)
    original_project = B.wolfe_project
    for item in manifest:
        if key(item) in completed:
            continue
        path = HERE / item['file']
        assert digest(path) == item['sha256']
        with np.load(path) as datafile:
            A, b, c, l, u = [datafile[name].copy() for name in ('A', 'b', 'c', 'l', 'u')]
        trace = []
        latest = {}
        started = [0]

        def record_projection(*args, **kwargs):
            started[0] += 1
            result = original_project(*args, **kwargs)
            x, V, weights, stat = result
            latest['x'] = x.copy()
            trace.append({'newton_iteration': started[0], 'support_size': int(V.shape[1]),
                          'objective': float(c @ x),
                          'scaled_equality_residual': float(np.max(abs(A @ x - b)) / (1 + np.max(abs(b)))),
                          **{k: float(v) if isinstance(v, np.floating) else v for k, v in stat.items()}})
            return result

        B.wolfe_project = record_projection
        error = ''
        counts = {}
        history = []
        x = None
        B.DEADLINE = time.perf_counter() + B.TIME_LIMIT_S
        try:
            x, counts, history = B.lp_newton(A, b, c, l, u)
            status = 'ok'
        except Exception as exc:
            error = str(exc)
            status = 'timeout' if isinstance(exc, TimeoutError) else 'numerical_failure'
            x = latest.get('x')
        finally:
            B.DEADLINE = None
            B.wolfe_project = original_project
        row = {k: item[k] for k in ('family', 'm', 'n', 'seed')}
        row.update(method='lp_newton_diagnostic', status=status, error=error,
                   input_file=item['file'], input_sha256=item['sha256'],
                   reference_objective=ref[key(item)],
                   newton_iterations_started=started[0],
                   completed_projections=len(trace),
                   counters=counts, projection_history=trace, newton_history=history,
                   x=None if x is None else x.tolist(),
                   point_role='returned_solution' if status == 'ok' else 'latest_completed_projection_not_necessarily_feasible')
        if x is not None:
            row.update(objective=float(c @ x),
                       relative_objective_error=float(abs(c @ x - ref[key(item)]) / (1 + abs(ref[key(item)]))),
                       scaled_equality_residual=float(np.max(abs(A @ x - b)) / (1 + np.max(abs(b)))),
                       bound_violation=float(max(0, np.max(l - x), np.max(x - u))))
            row['passes_accuracy_checks'] = all(row[k] <= 1e-7 for k in (
                'relative_objective_error', 'scaled_equality_residual', 'bound_violation'))
            if status == 'ok' and not row['passes_accuracy_checks']:
                row['status'] = 'accuracy_failure'
                row['point_role'] = 'returned_point_failing_validation'
        if trace:
            sizes = [entry['support_size'] for entry in trace]
            row.update(projection_support_min=min(sizes), projection_support_max=max(sizes),
                       projection_support_final=sizes[-1])
        records.append(row)
        save_json(destination, records)
        print(f"{len(records)}/60 {item['family']} ({item['m']},{item['n']}) seed={item['seed']}: {row['status']}", flush=True)

    fields = ['family', 'm', 'n', 'seed', 'status', 'objective', 'reference_objective',
              'relative_objective_error', 'scaled_equality_residual', 'bound_violation',
              'newton_iterations_started', 'completed_projections', 'projection_support_min',
              'projection_support_max', 'projection_support_final', 'point_role', 'error']
    with (HERE / 'supplementary_newton.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(records)
    assert len(records) == len(manifest) == 60
    assert {key(row) for row in records} == {key(row) for row in manifest}
    assert digest(HERE / 'benchmark.py') == EXPECTED_SOURCE
    print('Completed all 60 separate LP-Newton diagnostic runs.', flush=True)


if __name__ == '__main__':
    run()
