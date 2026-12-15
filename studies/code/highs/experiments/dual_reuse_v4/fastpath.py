#!/usr/bin/env python3
"""LP-Feasible with master-dual reuse at a full positive structural basis.

The v3 implementation and measurements are imported read-only. This module
changes only the affine-direction calculation for the new v4 method. The
same-state equivalence is exact-arithmetic; floating-point paths may differ.
Use serially: the scoped patches are restored even after a failed solve.
"""
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'persistent_v3'))
import persistent as P

np, H = P.np, P.H
ORIGINAL_MASTER = P.PersistentMaster
ORIGINAL_GEOMETRY = P.G.geometric_direction
SUPPORT_THRESHOLD = 1e-11
ACTIVE_DUAL_TOLERANCE = 1e-8


def basis_flags(basis, weights, row_count):
    """Check a full structural basis, not merely a positive-support count.

All equality-row variables must be nonbasic and all structural basic
weights strictly positive. Consistent redundant rows conservatively fail
this m+1-column test and retain the original geometric calculation.
"""
    weights = np.asarray(weights)
    basic = np.asarray([s == H.HighsBasisStatus.kBasic for s in basis.col_status])
    row_basics = sum(s == H.HighsBasisStatus.kBasic for s in basis.row_status)
    dimensions = bool(weights.ndim == 1 and len(basic) == len(weights)
                      and len(basis.row_status) == row_count)
    finite = bool(dimensions and np.all(np.isfinite(weights)))
    positive = bool(finite and np.all(weights[basic] > SUPPORT_THRESHOLD))
    zero = bool(finite and np.all(weights[~basic] == 0.))
    reasons = []
    if not basis.valid: reasons.append('invalid_basis')
    if not dimensions: reasons.append('basis_dimensions')
    if not finite: reasons.append('nonfinite_weights')
    if int(basic.sum()) != row_count: reasons.append('not_full_structural_basis')
    if row_basics: reasons.append('basic_row_variables')
    if not positive: reasons.append('nonpositive_or_small_basic_weight')
    if not zero: reasons.append('nonzero_nonbasic_weight')
    return {
        'basis_valid': bool(basis.valid), 'dimensions_match': dimensions,
        'row_count': int(row_count), 'basic_column_count': int(basic.sum()),
        'basic_row_count': int(row_basics), 'finite_weights': finite,
        'all_basic_columns_positive': positive, 'all_nonbasic_columns_zero': zero,
        'minimum_basic_weight': float(np.min(weights[basic])) if finite and basic.any() else None,
        'maximum_absolute_nonbasic_weight': float(np.max(abs(weights[~basic]))) if finite and (~basic).any() else 0.,
        'positive_weight_support_size': int(np.sum(weights > SUPPORT_THRESHOLD)) if finite else None,
        'basic_column_indices': np.flatnonzero(basic).tolist(),
        'full_positive_basis': not reasons, 'ineligibility_reasons': reasons,
    }


class BasisMaster(ORIGINAL_MASTER):
    def solve(self):
        result = super().solve()
        # Inspect the basis only when the outer affine step needs it, not
        # during every intermediate solve of the unchanged safeguard.
        result.dual_reuse_master = self
        return result


def checked_direction(master, res, A, b, c, q, gamma, flags):
    """Reconstruct the affine direction using cached column images/costs.

HiGHS' basis status supplies structural independence; no SVD or support
compression is performed. Cheap primal, active-dual, and geometric checks
use the existing geometric guard tolerances. Failure requests the original
affine calculation, which retains its full checks and safeguard behavior.
"""
    checks = {}
    dual = -np.asarray(res.eqlin.marginals)
    if dual.shape != (len(b)+1,) or not np.all(np.isfinite(dual)):
        return None, 'nonfinite_or_invalid_master_dual', checks
    indices = np.asarray(flags['basic_column_indices'], dtype=int)
    if len(res.x) != master.size or not np.all(np.isfinite(res.primal)):
        return None, 'inconsistent_master_state', checks
    pi, alpha = dual[:-1], dual[-1]
    columns = master.columns[:, indices]
    costs = master.costs[indices]
    weights = res.x[indices]
    active = columns.T @ dual - costs
    active_scale = 1. + abs(costs) + abs(columns).T @ abs(dual)
    checks.update(
        active_dual_scaled_residual=float(np.max(abs(active)/active_scale)),
        weight_sum_error=float(abs(weights.sum()-1.)),
        primal_scaled_equality_residual=float(np.max(abs(A@res.primal-b))/(1.+np.max(abs(b)))),
        primal_objective_relative_error=float(abs(c@res.primal-gamma)/(1.+abs(gamma))),
        master_primal_dual_relative_gap=float(abs(pi@b+alpha-gamma)/(1.+abs(gamma))),
        master_dual=dual.tolist(),
    )
    if not all(np.isfinite(v) for k, v in checks.items() if k != 'master_dual'):
        return None, 'nonfinite_dual_reuse_check', checks
    if checks['weight_sum_error'] > P.G.GUARDS['weight_sum']:
        return None, 'master_weight_sum', checks
    if (checks['primal_scaled_equality_residual'] > P.G.GUARDS['compressed_equality']
            or checks['primal_objective_relative_error'] > P.G.GUARDS['compressed_objective']):
        return None, 'master_point_consistency', checks
    if (checks['active_dual_scaled_residual'] > ACTIVE_DUAL_TOLERANCE
            or checks['master_primal_dual_relative_gap'] > ACTIVE_DUAL_TOLERANCE):
        return None, 'master_dual_consistency', checks
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        t = (gamma-q[-1])/(1.+float(pi@pi))
        direction = t*np.r_[-pi, 1.]
    if not np.all(np.isfinite(direction)):
        return None, 'nonfinite_reused_direction', checks
    lifted = np.vstack((columns[:-1], costs))
    differences = lifted[:, 1:] - lifted[:, [0]]
    translated = lifted - q[:, None]
    norm = float(np.linalg.norm(direction))
    scale = float(np.max(np.linalg.norm(translated, axis=0)))
    orth = float(np.max(abs(differences.T@direction))) if differences.shape[1] else 0.
    orth_scale = (1.+float(np.linalg.norm(differences, 'fro')))*(1.+norm)
    checks.update(direction_norm=norm, direction_last_coordinate=float(t),
                  scaled_affine_orthogonality_error=orth/orth_scale,
                  translated_column_scale=scale)
    if not all(np.isfinite(v) for k, v in checks.items() if k != 'master_dual'):
        return None, 'nonfinite_reused_geometry', checks
    if orth > P.G.GUARDS['orthogonality']*orth_scale:
        return None, 'reused_affine_orthogonality_failure', checks
    if norm <= P.G.GUARDS['zero_direction']*(1.+scale):
        return None, 'near_zero_reused_direction', checks
    if t >= -P.G.GUARDS['orientation']*(1.+norm):
        return None, 'invalid_reused_orientation', checks
    return direction, 'accepted', checks


def fast_geometry(V, res, A, b, c, q, gamma, rec, iteration):
    start = time.perf_counter()
    s = rec.state
    s['dual_reuse_attempts'] = s.get('dual_reuse_attempts', 0)+1
    master = getattr(res, 'dual_reuse_master', None)
    flags, checks, direction = {}, {}, None
    reason, eligible = 'missing_master_basis', False
    solve_index = None
    if master is not None:
        flags = basis_flags(master.h.getBasis(), res.x, len(b)+1)
        solve_index = len(master.solve_trace)
        master.solve_trace[-1]['dual_reuse_basis'] = flags
        eligible = flags['full_positive_basis']
        if eligible:
            direction, reason, checks = checked_direction(master, res, A, b, c, q, gamma, flags)
        else:
            reason = 'ineligible_basis'
    used = direction is not None
    s['dual_reuse_check_wall_s'] = s.get('dual_reuse_check_wall_s', 0.)+time.perf_counter()-start
    if used:
        s['dual_reuse_hits'] = s.get('dual_reuse_hits', 0)+1
        event = {'outer_iteration': iteration, 'cumulative_pool_size': int(V.shape[1]),
                 'positive_weight_support_size': flags['positive_weight_support_size'],
                 'compressed_support_size': flags['row_count'], 'guards_triggered': []}
        s['support_trace'].append(event)
    else:
        s['dual_reuse_fallbacks'] = s.get('dual_reuse_fallbacks', 0)+1
        if eligible:
            s['dual_reuse_numerical_rejections'] = s.get('dual_reuse_numerical_rejections', 0)+1
        reasons = s.setdefault('dual_reuse_fallback_reasons', {})
        reasons[reason] = reasons.get(reason, 0)+1
        direction, event = ORIGINAL_GEOMETRY(V, res, A, b, c, q, gamma, rec, iteration)
    event['dual_reuse'] = {'used': used, 'reason': reason, 'master_solve_index': solve_index,
                           'basis': flags, 'checks': checks}
    P.B.check_deadline()
    return direction, event


def run_method(data, limit, reference):
    """One timed improved-affine observation; the three comparators stay unchanged."""
    old_master, old_geometry = P.PersistentMaster, P.G.geometric_direction
    P.PersistentMaster, P.G.geometric_direction = BasisMaster, fast_geometry
    try:
        row = P.run_method(data, 'affine', limit, reference)
    finally:
        P.PersistentMaster, P.G.geometric_direction = old_master, old_geometry
    row['method'] = 'dual_reuse_affine'
    row['dual_reuse_scope'] = 'full positive m+1 structural master basis; otherwise original affine calculation'
    state = row.get('hybrid_state')
    if state is not None:
        for name in ('attempts', 'hits', 'fallbacks', 'numerical_rejections'):
            state.setdefault('dual_reuse_'+name, 0)
        state.setdefault('dual_reuse_check_wall_s', 0.)
        state.setdefault('dual_reuse_fallback_reasons', {})
    return row
