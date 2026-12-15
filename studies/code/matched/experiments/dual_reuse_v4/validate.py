#!/usr/bin/env python3
"""Independently check saved dual-reuse observations; never run an LP solver.

The default requires the complete frozen schedule. --partial checks the saved
subset but explicitly reports INCOMPLETE and writes partial_validation.json.
Run after timed execution, so these checks cannot compete for its CPU time.
"""
import argparse
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import sys
sys.dont_write_bytecode = True
import driver as D

np, HERE, EXP = D.np, D.HERE, D.EXP
METHODS = {'lp_feasible_reuse', 'persistent_affine', 'persistent_dual',
           'lp_newton', 'direct_highs'}
PERSISTENT = METHODS - {'lp_newton', 'direct_highs'}
ACCURACY = 1e-7


def require(test, message):
    if not test:
        raise ValueError(message)


def load(path):
    return json.loads(Path(path).read_text())


def close(actual, saved, label, tolerance=1e-12):
    require(saved is not None and np.isfinite(saved), label + ': nonfinite saved value')
    require(abs(actual-saved) <= tolerance*(1+abs(actual)), label + ': recomputed value differs')


def finite_array(value, shape, label):
    result = np.asarray(value, dtype=float)
    require(result.shape == shape and np.all(np.isfinite(result)), label + ': shape or finiteness')
    return result


def support_point(vertices, weights, data, point, label):
    _, _, c, lower, upper = data
    w = np.asarray(weights, dtype=float)
    require(w.ndim == 1 and w.size > 0 and np.all(np.isfinite(w)), label + ': weights')
    V = finite_array(vertices, (len(w), len(c)), label + ': vertices').T
    require(np.max(np.minimum(abs(V-lower[:, None]), abs(V-upper[:, None]))) < 1e-12,
            label + ': support is not box vertices')
    require(np.min(w) >= -1e-7 and abs(w.sum()-1) <= 1e-7, label + ': convex weights')
    difference = float(np.max(abs(V@w-point)))
    require(difference <= 1e-7*(1+float(np.max(abs(point)))), label + ': reconstruction')
    return difference


def verify_terminal(record, data, reference, label):
    A, b, c, lower, upper = data
    point = record.get('terminal_point')
    close(reference, record['reference_objective'], label + ': reference objective')
    if point is None:
        return False, None, 0.0
    raw = np.asarray(point.get('x'), dtype=float)
    require(raw.shape == c.shape, label + ': terminal vector shape')
    if not np.all(np.isfinite(raw)):
        require(not record['successful'], label + ': successful nonfinite terminal vector')
        require(point.get('all_finite', False) is False, label + ': nonfinite flag')
        return False, None, 0.0
    x = raw
    objective = float(c@x)
    close(objective, point['objective'], label + ': objective')
    values = {
        'scaled_equality_residual': float(np.max(abs(A@x-b))/(1+np.max(abs(b)))),
        'bound_violation': float(max(0., np.max(lower-x), np.max(x-upper))),
        'relative_reference_gap': float(abs(objective-reference)/(1+abs(reference))),
    }
    for key, value in values.items():
        close(value, point[key], label + ': ' + key)
    accurate = max(values.values()) <= ACCURACY
    if record['family'] == 'designed_degenerate':
        C = c.reshape(-1, 4)
        analytic = float(np.sum(C[:, 0]+C[:, 2]+np.maximum(C[:, 1], C[:, 3])))
        close(analytic, record['analytic_objective'], label + ': analytic objective')
        analytic_gap = abs(objective-analytic)/(1+abs(analytic))
        close(analytic_gap, record['analytic_relative_gap'], label + ': analytic gap')
        accurate &= analytic_gap <= ACCURACY
    error = abs(objective-point['objective'])/(1+abs(objective))
    return accurate, x, error


def verify_basis_flags(flags, rows, pool_size, label):
    """Check the recorded evidence, without inferring exact nonsingularity."""
    require(flags['row_count'] == rows, label + ': basis row count')
    indices = flags['basic_column_indices']
    require(len(indices) == len(set(indices)) == flags['basic_column_count'], label + ': basic indices')
    require(all(type(i) is int and 0 <= i < pool_size for i in indices), label + ': index range')
    structural = bool(flags['basis_valid'] and flags['dimensions_match'] and flags['finite_weights']
                      and flags['basic_column_count'] == rows and flags['basic_row_count'] == 0
                      and flags['all_basic_columns_positive'] and flags['all_nonbasic_columns_zero'])
    require(flags['full_positive_basis'] == structural, label + ': structural eligibility')
    if structural:
        require(flags['minimum_basic_weight'] > 1e-11 and flags['maximum_absolute_nonbasic_weight'] == 0.,
                label + ': recorded basis weights')
        require(flags['positive_weight_support_size'] == rows and not flags['ineligibility_reasons'],
                label + ': full positive support details')
    return structural


def verify_persistent(record, data, x, label):
    state = record.get('hybrid_state')
    if state is None:
        require(not record['successful'], label + ': missing successful solver state')
        return 0.0, 0
    solves, appends = record['master_solve_trace'], record['column_append_trace']
    accepted = state['master_trace']
    require(state['algorithm4_calls'] == len(state['safeguard_trace']), label + ': safeguard count')
    require(state['master_solves_completed'] == len(accepted), label + ': accepted master count')
    require(state['master_solves_attempted'] >= len(solves) >= len(accepted), label + ': attempted solve count')
    require(len(appends) == state['geometric_additions']+state['dual_additions'], label + ': addition count')
    require(all(a['basis_valid_before'] and a['basis_valid_after'] for a in appends), label + ': append basis reuse')
    require(all(s['basis_valid_at_start'] for s in solves[1:]), label + ': solve basis reuse')
    if record['successful']:
        require(state['master_solves_attempted'] == len(accepted), label + ': incomplete successful master')
    previous_pool, previous_objective = 0, None
    for event in accepted:
        require(event['cumulative_pool_size'] >= previous_pool, label + ': shrinking pool')
        if previous_objective is not None:
            require(event['objective'] >= previous_objective-1e-8*(1+abs(previous_objective)), label + ': objective decrease')
        require(event['scaled_equality_residual'] <= ACCURACY and event['bound_violation'] <= ACCURACY,
                label + ': accepted infeasible master')
        previous_pool, previous_objective = event['cumulative_pool_size'], event['objective']
    if record['method'] == 'persistent_dual':
        require(state['geometry_calls'] == 0 and not state['support_trace'], label + ': geometry in dual baseline')
    difference = 0.0
    support = record.get('final_master_support')
    if support:
        require(x is not None, label + ': support without terminal point')
        require(all(w > 0 for w in support['weights']), label + ': nonpositive final support')
        indices = support['pool_indices']
        require(len(indices) == len(set(indices)) == len(support['weights']), label + ': final support indices')
        require(all(0 <= i < support['pool_size'] for i in indices), label + ': final support index bounds')
        difference = support_point(support['vertices'], support['weights'], data, x, label + ': final master')
    hits = 0
    if record['method'] == 'lp_feasible_reuse':
        rows = data[0].shape[0]+1
        for event in solves:
            if 'dual_reuse_basis' in event:
                verify_basis_flags(event['dual_reuse_basis'], rows, event['pool_size'], label)
        fallbacks, rejected, reasons = 0, 0, Counter()
        A, b, c, lower, upper = data
        upper_reference = float(c@np.where(c > 0., upper, lower))+1.
        for event_number, event in enumerate(state['support_trace']):
            reuse = event.get('dual_reuse')
            if reuse is None:
                # The unchanged fallback can check its deadline after it has
                # appended an event but before returning to the wrapper.
                require(not record['successful'] and event_number == len(state['support_trace'])-1,
                        label + ': missing completed shortcut metadata')
                continue
            index = reuse['master_solve_index']
            require(type(index) is int and 1 <= index <= len(solves), label + ': shortcut solve index')
            master = solves[index-1]
            require(master['pool_size'] == event['cumulative_pool_size'], label + ': shortcut pool index')
            require(master['dual_reuse_basis'] == reuse['basis'], label + ': shortcut basis trace differs')
            structural = verify_basis_flags(reuse['basis'], rows, event['cumulative_pool_size'], label)
            if reuse['used']:
                require(structural and reuse['reason']=='accepted', label + ': shortcut without eligible basis')
                checks = reuse['checks']
                for key, threshold in [('active_dual_scaled_residual',1e-8), ('weight_sum_error',1e-10),
                                       ('primal_scaled_equality_residual',1e-8), ('primal_objective_relative_error',1e-8),
                                       ('master_primal_dual_relative_gap',1e-8), ('scaled_affine_orthogonality_error',1e-8)]:
                    require(checks[key] is not None and np.isfinite(checks[key]) and 0 <= checks[key] <= threshold,
                            label + ': rejected shortcut check '+key)
                dual = finite_array(checks['master_dual'], (rows,), label + ': reused master dual')
                pi, alpha = dual[:-1], dual[-1]
                gamma = -master['objective_min']
                close(float(abs(pi@b+alpha-gamma)/(1+abs(gamma))), checks['master_primal_dual_relative_gap'],
                      label + ': reused master dual gap')
                t = float((gamma-upper_reference)/(1.+pi@pi))
                norm = float(np.linalg.norm(t*np.r_[-pi,1.]))
                close(t, checks['direction_last_coordinate'], label + ': reconstructed direction orientation')
                close(norm, checks['direction_norm'], label + ': reconstructed direction norm')
                scale = checks['translated_column_scale']
                require(np.isfinite(scale) and scale >= 0 and norm > 1e-12*(1+scale)
                        and t < -1e-12*(1+norm), label + ': reused geometric direction guard')
                hits += 1
            else:
                fallbacks += 1
                rejected += int(structural)
                reasons[reuse['reason']] += 1
        attempts = state['dual_reuse_attempts']
        pending = attempts-hits-fallbacks
        require(pending in (0,1) and (pending == 0 or not record['successful']), label + ': shortcut incomplete attempt count')
        require(hits == state['dual_reuse_hits'], label + ': shortcut hit count')
        require(fallbacks <= state['dual_reuse_fallbacks'] <= fallbacks+pending, label + ': shortcut fallback count')
        require(rejected <= state['dual_reuse_numerical_rejections'] <= rejected+pending, label + ': shortcut rejection count')
        saved_reasons = state['dual_reuse_fallback_reasons']
        require(all(saved_reasons.get(k,0) >= v for k,v in reasons.items())
                and sum(saved_reasons.values()) == state['dual_reuse_fallbacks'], label + ': shortcut fallback reasons')
        require(state['dual_reuse_hits']+state['dual_reuse_fallbacks'] <= attempts
                <= state['dual_reuse_hits']+state['dual_reuse_fallbacks']+pending, label + ': shortcut counters')
        require(attempts == state['geometry_calls'] and attempts-pending <= len(state['support_trace']) <= attempts,
                label + ': shortcut attempt count')
    return difference, hits


def verify_newton(record, data, x, label):
    A, b, c, _, _ = data
    projections = record.get('projection_trace', [])
    targets = {q['iteration']: q for q in record.get('newton_target_trace', [])}
    metrics = record['metrics']
    require(metrics['completed_projections'] == len(projections), label + ': completed projection count')
    require(metrics['newton_iterations_started'] == len(targets), label + ': Newton iteration count')
    difference = 0.0
    for projection in projections:
        iteration = projection['iteration']
        require(iteration in targets and targets[iteration]['completed'], label + ': missing completed target')
        y = finite_array(projection['x'], c.shape, label + ': projection vector')
        weights = projection['support_weights']
        require(projection['support_size'] == len(weights), label + ': projection support count')
        difference = max(difference, support_point(projection['support_vertices'], weights, data, y, label + ': projection'))
        close(float(c@y), projection['objective'], label + ': projection objective')
        close(float(np.max(abs(A@y-b))/(1+np.max(abs(b)))), projection['scaled_equality_residual'], label + ': projection equality')
        target = finite_array(targets[iteration]['target'], (len(b)+1,), label + ': target')
        residual = finite_array(projection['projection_residual'], target.shape, label + ': projection residual')
        require(np.max(abs(np.r_[A@y, c@y]-target-residual)) <= 1e-10*(1+np.max(abs(target))), label + ': projection residual differs')
    for metric, key in [('completed_wolfe_major', 'wolfe_major'), ('completed_wolfe_minor', 'wolfe_minor'),
                        ('completed_projection_oracle_calls', 'oracle_calls')]:
        require(metrics[metric] == sum(p[key] for p in projections), label + ': ' + metric)
    support = record.get('final_projection_support')
    if support:
        require(x is not None, label + ': final projection without terminal point')
        difference = max(difference, support_point(support['vertices'], support['weights'], data, x, label + ': final projection'))
    return difference, len(projections)


def main(partial=False):
    protocol = load(HERE/'protocol.json')
    protocol_hash = D.sha(HERE/'protocol.json')
    require(protocol['source_sha256'] == D.source_hashes(), 'Frozen source changed')
    require(protocol['instance_manifest_sha256'] == D.sha(EXP/'instance_manifest.json'), 'Input manifest changed')
    require(protocol['references_sha256'] == D.sha(EXP/'results_full.json'), 'Saved references changed')
    require(protocol['checks_sha256'] == D.sha(HERE/'checks.json') and load(HERE/'checks.json')['passed'],
            'Correctness-check evidence changed or failed')
    require(protocol['prior_preservation_sha256'] == D.sha(HERE/'prior_preservation.json'),
            'Prior preservation manifest changed')
    require(set(protocol['methods']) == METHODS, 'Unexpected method set')
    expected = {r['run_id']: r for r in protocol['schedule']}
    require(len(expected) == len(protocol['schedule']) == 405, 'Schedule duplicates or size')
    require(Counter(r['stage'] for r in expected.values()) == {'primary':300, 'repeat':90, 'sensitivity':15}, 'Stage counts')
    for item in expected.values():
        require(item['limit_s'] == (180. if item['stage']=='sensitivity' else 60.), 'Unexpected cutoff')
        require(item['trial'] in ((2,3) if item['stage']=='repeat' else (1,)), 'Unexpected trial number')
        require(len(item['method_order']) == 5 and set(item['method_order']) == METHODS
                and item['method_order'][item['order_position']] == item['method'], 'Invalid method order')
    for method in METHODS:
        require(Counter(r['order_position'] for r in expected.values() if r['stage']=='primary' and r['method']==method)
                == {i:12 for i in range(5)}, 'Primary order balance: '+method)
    files = {p.stem:p for p in (HERE/'runs').glob('*.json')}
    require(not (set(files)-set(expected)), 'Unexpected saved run IDs')
    missing = sorted(set(expected)-set(files))
    require(partial or not missing, f'Incomplete records: {len(files)}/405; use --partial for a labeled subset check')
    preserved = load(HERE/'prior_preservation.json')['sha256']
    for relative, digest in preserved.items():
        require(D.sha(EXP/relative) == digest, 'Prior study file changed: '+relative)
    references = {(r['family'], r['m'], r['n'], r['seed']):r['objective']
                  for r in load(EXP/'results_full.json') if r['method']=='highs_ds'}
    data_cache, sessions = {}, {}
    counts, intervals = Counter(), []
    max_objective_error = max_master_error = max_projection_error = 0.0
    shortcut_uses = projection_count = 0
    for run_id, path in sorted(files.items()):
        record, item = load(path), expected[run_id]
        for key, value in item.items():
            require(record.get(key) == value, run_id+': schedule field '+key)
        require(record['protocol_sha256'] == protocol_hash, run_id+': protocol hash')
        require(record['wall_limit_s'] == item['limit_s'], run_id+': limit')
        for key in ('cpu_s','wall_s'):
            require(np.isfinite(record[key]) and record[key]>=0, run_id+': timing '+key)
        started, finished = datetime.fromisoformat(record['started_utc']), datetime.fromisoformat(record['finished_utc'])
        require(started <= finished, run_id+': timestamp order')
        intervals.append((started, finished, run_id))
        session_id = record['session_id']
        if session_id not in sessions:
            session = load(HERE/'sessions'/(session_id+'.json'))
            require(session['protocol_sha256'] == protocol_hash and session['source_sha256'] == protocol['source_sha256'], run_id+': session provenance')
            require(all(str(v)=='1' for v in session['thread_environment'].values()), run_id+': session threads')
            require(all(r['status']=='completed' for r in session['warmup']), run_id+': session warmup')
            sessions[session_id] = session
        source = EXP/item['file']
        require(D.sha(source) == item['sha256'] == record['input_sha256'], run_id+': input hash')
        if item['instance_id'] not in data_cache:
            with np.load(source) as arrays:
                data_cache[item['instance_id']] = tuple(arrays[k].copy() for k in ('A','b','c','l','u'))
        data = data_cache[item['instance_id']]
        reference = references[(item['family'],item['m'],item['n'],item['seed'])]
        accurate, x, error = verify_terminal(record, data, reference, run_id)
        max_objective_error = max(max_objective_error, error)
        require(record['successful'] == (record['status']=='completed'), run_id+': success status')
        if record['solver_status']=='completed':
            require(record['status'] == ('completed' if accurate else 'accuracy_failure'), run_id+': acceptance classification')
        else:
            require(not record['successful'] and record['status']==record['solver_status'], run_id+': failure classification')
        if item['method'] in PERSISTENT:
            difference, hits = verify_persistent(record, data, x, run_id)
            max_master_error = max(max_master_error, difference); shortcut_uses += hits
        if item['method']=='lp_newton':
            difference, count = verify_newton(record, data, x, run_id)
            max_projection_error = max(max_projection_error, difference); projection_count += count
        counts[(item['stage'],item['method'],record['status'])] += 1
    ordered = sorted(intervals)
    for previous, following in zip(ordered, ordered[1:]):
        require(previous[1] <= following[0], 'Measured attempts overlap: '+previous[2]+' / '+following[2])
    report = {
        'validation': 'INCOMPLETE' if missing else 'PASS', 'saved_subset_checks_passed':True,
        'passed':not missing, 'complete':not missing, 'attempts':len(files), 'planned_attempts':405,
        'missing_runs':missing, 'inputs':len(data_cache), 'sessions':len(sessions),
        'protocol_sha256':protocol_hash, 'source_sha256':protocol['source_sha256'],
        'validator_sha256':D.sha(Path(__file__)), 'prior_files_preserved':len(preserved),
        'prior_preservation_manifest_sha256':D.sha(HERE/'prior_preservation.json'),
        'run_sha256':{str(path.relative_to(HERE)):D.sha(path) for _,path in sorted(files.items())},
        'session_sha256':{str(Path('sessions')/(s+'.json')):D.sha(HERE/'sessions'/(s+'.json')) for s in sorted(sessions)},
        'all_successful_points_recomputed':True, 'serial_attempt_intervals_verified':True,
        'master_counter_and_pool_invariants_verified':True, 'persistent_basis_reuse_verified':True,
        'max_objective_recompute_relative_error':max_objective_error,
        'max_master_support_reconstruction_error':max_master_error,
        'max_newton_support_reconstruction_error':max_projection_error,
        'completed_newton_projections_verified':projection_count,
        'full_positive_basis_shortcut_uses_verified':shortcut_uses,
        'scope':'Recomputes saved vectors, residuals, supports and trace invariants; no solver calls or exact-arithmetic rank certificate.',
        'new_solver_calls':0,
        'counts':[{'stage':k[0],'method':k[1],'status':k[2],'count':v} for k,v in sorted(counts.items())],
    }
    target = HERE/('partial_validation.json' if partial else 'validation.json')
    D.save(target, report)
    print(json.dumps({k:report[k] for k in ('validation','attempts','planned_attempts','inputs','sessions',
                                           'prior_files_preserved','completed_newton_projections_verified',
                                           'full_positive_basis_shortcut_uses_verified','counts')}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--partial', action='store_true')
    main(parser.parse_args().partial)
