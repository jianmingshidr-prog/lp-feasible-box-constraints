#!/usr/bin/env python3
"""Persistent restricted masters; new development study, never v1.1 data.

Run with Python -B so importing frozen helpers writes no bytecode beside them.
SciPy's bundled low-level HiGHS binding is private and version-pinned in the
study environment. No standalone highspy installation is required.
"""
from pathlib import Path
from types import SimpleNamespace
import sys
import time
sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(EXP))
import benchmark as B  # Sets BLAS threads before NumPy import.
import supplementary_hybrid as G
from vertex_test import certificate as vertex_certificate
from scipy.optimize._highspy import _core as H

np = B.np
SUPPLIED_FEASIBLE_START = None  # Set only for the serial pilot's supplied-start trials.
MASTER_OPTIONS = {'output_flag': False, 'threads': 1, 'parallel': 'off',
                  'solver': 'simplex', 'simplex_strategy': 4,
                  'primal_feasibility_tolerance': 1e-9,
                  'dual_feasibility_tolerance': 1e-9}


def require_ok(status, action):
    if status != H.HighsStatus.kOk:
        raise RuntimeError(f'{action}: {status}')


class PersistentMaster:
    """Append columns without rebuilding LP data or discarding the basis.

    Primal simplex is chosen before timing: a new zero-weight column leaves
    the previous basic primal point feasible. H and D use identical options.
    Every stored vertex remains in the pool. Capacity doubles only as needed.
    """
    def __init__(self, A, b, c, vertices):
        self.A, self.b, self.c = A, b, c
        self.size = vertices.shape[1]
        self.capacity = max(32, 2 * self.size)
        self.vertices = np.empty((A.shape[1], self.capacity), order='F')
        self.vertices[:, :self.size] = vertices
        self.columns = np.empty((A.shape[0] + 1, self.capacity), order='F')
        self.columns[:-1, :self.size] = A @ vertices
        self.columns[-1, :self.size] = 1.
        self.costs = np.empty(self.capacity)
        self.costs[:self.size] = c @ vertices
        self.seen = {v.tobytes() for v in vertices.T}
        self.h = H._Highs()
        for key, value in MASTER_OPTIONS.items():
            require_ok(self.h.setOptionValue(key, value), key)
        rhs = np.r_[b, 1.]
        empty_i = np.empty(0, np.int32)
        empty_f = np.empty(0)
        require_ok(self.h.addRows(len(rhs), rhs, rhs, 0, empty_i, empty_i, empty_f), 'addRows')
        rows = len(rhs)
        require_ok(self.h.addCols(self.size, -self.costs[:self.size],
                   np.zeros(self.size), np.full(self.size, np.inf), rows*self.size,
                   np.arange(self.size+1, dtype=np.int32)*rows,
                   np.tile(np.arange(rows, dtype=np.int32), self.size),
                   self.columns[:, :self.size].ravel(order='F')), 'initial addCols')
        self.solve_trace = []
        self.append_trace = []

    @property
    def V(self):
        return self.vertices[:, :self.size]

    def append(self, vertex, kind):
        B.check_deadline()
        key = vertex.tobytes()
        if key in self.seen:
            raise RuntimeError('attempted duplicate pool insertion')
        if self.size == self.capacity:
            self.capacity *= 2
            for attr in ('vertices', 'columns'):
                old = getattr(self, attr)
                new = np.empty((old.shape[0], self.capacity), order='F')
                new[:, :self.size] = old
                setattr(self, attr, new)
            old = self.costs
            self.costs = np.empty(self.capacity)
            self.costs[:self.size] = old
        column = np.r_[self.A @ vertex, 1.]
        cost = float(self.c @ vertex)
        valid_before = bool(self.h.getBasis().valid)
        require_ok(self.h.addCol(-cost, 0., np.inf, len(column),
                   np.arange(len(column), dtype=np.int32), column), 'addCol')
        valid_after = bool(self.h.getBasis().valid)
        if valid_before and not valid_after:
            raise RuntimeError('HiGHS discarded basis after append')
        self.vertices[:, self.size] = vertex
        self.columns[:, self.size] = column
        self.costs[self.size] = cost
        self.size += 1
        self.seen.add(key)
        self.append_trace.append({'pool_size': self.size, 'kind': kind,
                                  'basis_valid_before': valid_before,
                                  'basis_valid_after': valid_after})

    def solve(self):
        B.check_deadline()
        remaining = np.inf if B.DEADLINE is None else B.DEADLINE-time.perf_counter()
        if remaining <= 0:
            raise TimeoutError('persistent master wall time limit')
        # HiGHS' timer is cumulative across run() calls on this same object.
        require_ok(self.h.setOptionValue('time_limit', self.h.getRunTime()+remaining), 'time_limit')
        warm = bool(self.h.getBasis().valid)
        start = time.perf_counter()
        run_status = self.h.run()
        status = self.h.getModelStatus()
        info = self.h.getInfo()
        self.solve_trace.append({'pool_size': self.size, 'basis_valid_at_start': warm,
                                'basis_valid_after': bool(self.h.getBasis().valid),
                                'simplex_iterations': int(info.simplex_iteration_count),
                                'wall_s': time.perf_counter()-start, 'model_status': str(status)})
        B.check_deadline()
        if status == H.HighsModelStatus.kTimeLimit:
            raise TimeoutError('persistent master solver time limit')
        if status != H.HighsModelStatus.kOptimal:
            raise RuntimeError(f'persistent master {run_status}: {status}')
        sol = self.h.getSolution()
        if not sol.value_valid or not sol.dual_valid:
            raise RuntimeError('invalid master primal or dual solution')
        weights = np.asarray(sol.col_value)
        # Use every nonzero weight, including small negative values, so no
        # feasibility error is silently hidden by numerical support selection.
        ix = np.flatnonzero(weights != 0.)
        x = self.V[:, ix] @ weights[ix]
        return SimpleNamespace(x=weights, fun=float(info.objective_function_value),
                               eqlin=SimpleNamespace(marginals=np.asarray(sol.row_dual)),
                               primal=x)


class Recorder(G.Recorder):
    def __init__(self, data, reference):
        super().__init__(data, reference, path=None)
        self.last_V = self.last_weights = self.last_res = self.master_object = None
        self.state.update(geometry_calls=0, geometry_wall_s=0., phase_i_wall_s=0.)

    def checkpoint(self, *args, **kwargs):
        pass

    def master(self, x, weights, V, gamma):
        super().master(x, weights, V, gamma)
        self.last_V, self.last_weights = V, weights


def direct_direction(V, res, A, b, c, q, gamma, rec, iteration):
    """Equivalent Euclidean active multiplier, with explicit validity checks.

    This is not row invariant: the norm is in the supplied row coordinates.
    It is an optional implementation of the manuscript's pseudoinverse
    formula, not a new selection rule or a claimed conditioning remedy.
    """
    event = {'outer_iteration': iteration, 'cumulative_pool_size': V.shape[1],
             'positive_weight_support_size': int(np.sum(res.x > 1e-11)),
             'compressed_support_size': None, 'guards_triggered': []}
    rec.state['support_trace'].append(event)
    def reject(name):
        rec.guard(name, event)
        return None, event
    try:
        S, w = B.compress(V, res.x, A, c)
        event['compressed_support_size'] = S.shape[1]
        y = S @ w
        if not all(np.all(np.isfinite(z)) for z in (S, w, y)):
            return reject('nonfinite_compressed_support')
        if abs(w.sum()-1) > 1e-10 or max(0., -w.min()) > 1e-12:
            return reject('compressed_weights_invalid')
        if (np.max(abs(A@y-b))/(1+np.max(abs(b))) > 1e-8 or
                abs(c@y-gamma)/(1+abs(gamma)) > 1e-8):
            return reject('compressed_point_not_preserved')
        AS = A @ S
        F = np.vstack((AS, np.ones(S.shape[1])))
        sv = np.linalg.svd(F/np.maximum(1., np.max(abs(F), axis=1))[:, None], compute_uv=False)
        if S.shape[1] > F.shape[0] or sv[-1] <= 1e-11*sv[0]:
            return reject('numerical_affine_rank_loss')
        E = AS-b[:, None]
        rhs = c @ S-gamma
        pi = np.linalg.lstsq(E.T, rhs, rcond=1e-12)[0]
        equation_error = np.max(abs(E.T@pi-rhs))/(1+np.max(abs(rhs)))
        event['active_equation_error'] = float(equation_error)
        if equation_error > 1e-8:
            return reject('active_equation_residual')
        t = (gamma-q[-1])/(1+float(pi@pi))
        v = t*np.r_[-pi, 1.]
        M = np.vstack((A, c))
        P = M@S-q[:, None]
        Hdiff = M@(S[:, 1:]-S[:, [0]])
        nv = float(np.linalg.norm(v))
        if not np.all(np.isfinite(v)):
            return reject('nonfinite_affine_direction')
        orth = np.max(abs(Hdiff.T@v)) if Hdiff.shape[1] else 0.
        if orth > 1e-8*(1+np.linalg.norm(Hdiff, 'fro'))*(1+nv):
            return reject('affine_orthogonality_failure')
        if nv <= 1e-12*(1+np.max(np.linalg.norm(P, axis=0))):
            return reject('near_zero_affine_direction')
        if v[-1] >= -1e-12*(1+nv):
            return reject('invalid_affine_orientation')
        B.check_deadline()
        return v, event
    except (np.linalg.LinAlgError, ValueError, FloatingPointError) as exc:
        event['guard_detail'] = str(exc)
        return reject('support_or_projection_exception')


def row_space_basis(A):
    """Numerical orthonormal row basis; invariance is an exact-arithmetic fact.

    The numerical-rank cutoff is fixed, disclosed, and not tuned per input.
    Near dependence can change the detected row space; no floating-point
    invariance or robustness guarantee follows from the exact formula.
    """
    _, singular, vt = np.linalg.svd(A, full_matrices=False)
    threshold = np.finfo(float).eps*max(A.shape)*(singular[0] if len(singular) else 0.)
    rank = int(np.sum(singular > threshold))
    return vt[:rank].T, {'rank': rank, 'rank_threshold': float(threshold),
                        'singular_values': singular.tolist()}


def intrinsic_reduced_cost(S, x0, c, R):
    """Project c onto {q in row(A): (S-x0)'q=(S-x0)'c}.

    This uniquely minimizes ||c-q|| and is exactly invariant to invertible
    row transformations and redundant equality rows with the same row space.
    It need not satisfy the inactive stored-column dual inequalities.
    """
    W = S-x0[:, None]
    T = W.T@R
    rhs = W.T@c
    z0 = R.T@c
    correction = np.linalg.lstsq(T, rhs-T@z0, rcond=1e-12)[0]
    z = z0+correction
    d = c-R@z
    residual = float(np.max(abs(W.T@d))) if W.shape[1] else 0.
    return d, residual/(1+float(np.max(abs(rhs))))


def intrinsic_direction(V, res, A, b, c, gamma, R, rec, iteration):
    event = {'outer_iteration': iteration, 'cumulative_pool_size': V.shape[1],
             'positive_weight_support_size': int(np.sum(res.x > 1e-11)),
             'compressed_support_size': None, 'guards_triggered': []}
    rec.state['support_trace'].append(event)
    def reject(name):
        rec.guard(name, event)
        return None, event
    try:
        S, w = B.compress(V, res.x, A, c)
        event['compressed_support_size'] = S.shape[1]
        y = S@w
        if not all(np.all(np.isfinite(z)) for z in (S, w, y)):
            return reject('nonfinite_compressed_support')
        if abs(w.sum()-1) > 1e-10 or max(0., -w.min()) > 1e-12:
            return reject('compressed_weights_invalid')
        if (np.max(abs(A@y-b))/(1+np.max(abs(b))) > 1e-8 or
                abs(c@y-gamma)/(1+abs(gamma)) > 1e-8):
            return reject('compressed_point_not_preserved')
        F = np.vstack((A@S, np.ones(S.shape[1])))
        sv = np.linalg.svd(F/np.maximum(1., np.max(abs(F), axis=1))[:, None], compute_uv=False)
        if S.shape[1] > F.shape[0] or sv[-1] <= 1e-11*sv[0]:
            return reject('numerical_affine_rank_loss')
        d, residual = intrinsic_reduced_cost(S, res.primal, c, R)
        event['active_equation_error'] = residual
        if not np.all(np.isfinite(d)):
            return reject('nonfinite_intrinsic_reduced_cost')
        if residual > 1e-8:
            return reject('active_equation_residual')
        B.check_deadline()
        return d, event
    except (np.linalg.LinAlgError, ValueError, FloatingPointError) as exc:
        event['guard_detail'] = str(exc)
        return reject('support_or_projection_exception')


def solve(data, rec, pricing='affine', maxiter=10000, check_vertex=False):
    """Same cumulative-pool control logic; persistent masters in H and D.

    pricing='affine': frozen guarded affine projection.
    pricing='dual': exact ablation skipping all support/affine calculations.
    pricing='direct': optional direct active-multiplier formula.
    pricing='intrinsic': optional minimum reduced-cost norm in row space.
    """
    if pricing not in ('affine', 'dual', 'direct', 'intrinsic'):
        raise ValueError(pricing)
    A, b, c, l, u = data
    m, n = A.shape
    start = time.perf_counter()
    if SUPPLIED_FEASIBLE_START is None:
        phase = B.lp(np.r_[np.zeros(n), np.ones(2*m)], np.hstack((A, np.eye(m), -np.eye(m))),
                     b, list(zip(l, u))+[(0, None)]*(2*m))
        rec.state['phase_i_wall_s'] = time.perf_counter()-start
        rec.state['phase_i_simplex_iterations'] = int(phase.nit)
        if phase.fun > 1e-8*(1+np.linalg.norm(b, 1)):
            raise RuntimeError('positive Phase I residual')
        x0 = phase.x[:n]
    else:
        x0 = np.asarray(SUPPLIED_FEASIBLE_START, dtype=float).copy()
        if x0.shape != (n,) or not np.isfinite(x0).all():
            raise ValueError('Invalid supplied start')
        rec.state['phase_i_simplex_iterations'] = 0
    if (np.max(abs(A@x0-b))/(1+np.max(abs(b))) > 1e-7 or
            max(0., np.max(l-x0), np.max(x0-u)) > 1e-7):
        raise RuntimeError('Phase I point feasibility failure')
    rec.latest_x = x0.copy()
    V, _ = B.decompose(x0, l, u)
    master = rec.master_object = PersistentMaster(A, b, c, V)
    rec.state['initial_pool_size'] = master.size
    rec.state['current_pool_size'] = master.size
    M = np.vstack((A, c))
    U = float(c@B.box_vertex(c, l, u))+1.
    q = np.r_[b, U]
    R = None
    if pricing == 'intrinsic':
        start = time.perf_counter()
        R, metadata = row_space_basis(A)
        rec.state['row_basis'] = metadata
        rec.state['row_basis_wall_s'] = time.perf_counter()-start
    def restricted():
        rec.state['master_solves_attempted'] += 1
        rec.state['current_pool_size'] = master.size
        r = master.solve()
        rec.master(r.primal, r.x, master.V, -r.fun)
        rec.last_res = r
        return r
    res = restricted()
    gamma = -res.fun
    for iteration in range(1, maxiter+1):
        B.check_deadline()
        rec.state['algorithm3_iterations'] = iteration
        oldgamma = gamma
        v = event = candidate = None
        if pricing != 'dual':
            start = time.perf_counter()
            rec.state['geometry_calls'] += 1
            if pricing == 'intrinsic':
                d, event = intrinsic_direction(master.V, res, A, b, c, gamma, R, rec, iteration)
                if d is not None:
                    candidate = B.box_vertex(d, l, u)
                    upper = float(gamma+d@(candidate-res.primal))
            else:
                direction = G.geometric_direction if pricing == 'affine' else direct_direction
                v, event = direction(master.V, res, A, b, c, q, gamma, rec, iteration)
            rec.state['geometry_wall_s'] += time.perf_counter()-start
        if v is not None:
            pi = -v[:-1]/v[-1]
            d = c-A.T@pi
            upper = float(pi@b+d@B.box_vertex(d, l, u))
            candidate = B.box_vertex(M.T@v, l, u, minimize=True)
        if candidate is not None:
            tol = 1e-8*(1+abs(gamma))
            if not np.isfinite(upper) or upper < gamma-tol:
                rec.guard('inconsistent_geometric_upper_bound', event)
                candidate = None
            elif upper-gamma <= tol:
                rec.state.update(certificate='intrinsic' if pricing == 'intrinsic' else 'geometric', certified_objective_upper_bound=upper,
                                 certified_objective_gap=max(0., upper-gamma))
                return res.primal
        if candidate is not None:
            if check_vertex and v is not None:
                proof = vertex_certificate(A, b, c, l, u, pi, candidate)
                if proof is not None:
                    rec.state.update(certificate='box_vertex_geometric', vertex_dual=proof)
                    return candidate
            if candidate.tobytes() not in master.seen:
                master.append(candidate, 'geometric')
                rec.state['geometric_additions'] += 1
                res = restricted()
                gamma = -res.fun
                gain = gamma-oldgamma
                rec.state['zero_gain_additions'] += int(gain <= 1e-9*(1+abs(gamma)))
                if gain < -1e-8*(1+abs(oldgamma)):
                    raise RuntimeError('material objective decrease')
                if gain > 1e-9*(1+abs(gamma)):
                    continue
        rec.state['algorithm4_calls'] += 1
        reason = ('geometry_disabled' if pricing == 'dual' else
                  'geometric_guard' if candidate is None else 'repeated_column_or_no_strict_improvement')
        rec.state['safeguard_trace'].append({'call': rec.state['algorithm4_calls'],
                    'outer_iteration': iteration, 'pool_size_on_entry': master.size, 'reason': reason})
        while True:
            B.check_deadline()
            dual = -np.asarray(res.eqlin.marginals)
            pi, alpha = dual[:-1], dual[-1]
            d = c-A.T@pi
            candidate = B.box_vertex(d, l, u)
            upper = float(pi@b+d@candidate)
            tol = 1e-8*(1+abs(gamma))
            if not np.isfinite(upper) or upper < gamma-tol:
                raise RuntimeError('inconsistent dual upper bound')
            if upper-gamma <= tol:
                rec.state.update(certificate='dual', certified_objective_upper_bound=upper,
                                 certified_objective_gap=max(0., upper-gamma))
                return res.primal
            if check_vertex:
                proof = vertex_certificate(A, b, c, l, u, pi, candidate)
                if proof is not None:
                    rec.state.update(certificate='box_vertex_dual', vertex_dual=proof)
                    return candidate
            if candidate.tobytes() in master.seen:
                raise RuntimeError('dual repeated column')
            master.append(candidate, 'dual')
            rec.state['dual_additions'] += 1
            before = gamma
            res = restricted()
            gamma = -res.fun
            gain = gamma-before
            rec.state['zero_gain_additions'] += int(gain <= 1e-9*(1+abs(gamma)))
            if gain < -1e-8*(1+abs(before)):
                raise RuntimeError('material objective decrease')
            if gamma > oldgamma+1e-9*(1+abs(gamma)):
                break
            if rec.state['master_solves_attempted'] >= maxiter:
                raise RuntimeError('persistent master iteration limit')
    raise RuntimeError('persistent outer iteration limit')


def run_method(data, pricing, limit, reference_value):
    """One observation; no filesystem writes. Caller owns protocol and timing.

    Initialization/setup/in-memory histories are timed; loading, external
    reference validation and serialization are excluded. Serial use only.
    """
    if limit <= 0:
        raise ValueError('positive wall limit required')
    rec = None
    old_deadline = B.DEADLINE
    old_box = B.box_vertex
    oracle_calls = 0
    oracle_wall_s = 0.
    def counted_box(*args, **kwargs):
        nonlocal oracle_calls, oracle_wall_s
        start = time.perf_counter()
        try:
            return old_box(*args, **kwargs)
        finally:
            oracle_calls += 1
            oracle_wall_s += time.perf_counter()-start
    start_wall, start_cpu = time.perf_counter(), time.process_time()
    B.PILOT_CPU_START = start_cpu
    B.DEADLINE = start_wall+limit
    B.box_vertex = counted_box
    solver_status, error, x = 'completed', '', None
    try:
        rec = Recorder(data, reference_value)
        x = solve(data, rec, pricing)
    except Exception as exc:
        error = str(exc)
        solver_status = ('time_limit' if isinstance(exc, TimeoutError) or
                         time.perf_counter() >= B.DEADLINE else 'numerical_failure')
        x = rec.latest_x if rec is not None else None
    finally:
        cpu_s, wall_s = time.process_time()-start_cpu, time.perf_counter()-start_wall
        B.DEADLINE = old_deadline
        B.box_vertex = old_box
    A, b, c, l, u = data
    terminal = G.point_record(x, A, b, c, l, u, reference_value)
    accurate = bool(terminal and all(np.isfinite(terminal[k]) and terminal[k] <= 1e-7
                    for k in ('scaled_equality_residual', 'bound_violation', 'relative_reference_gap')))
    status = 'accuracy_failure' if solver_status == 'completed' and not accurate else solver_status
    row = {'method': 'persistent_'+pricing, 'solver_status': solver_status, 'status': status,
           'error': error, 'wall_limit_s': limit, 'wall_s': wall_s, 'cpu_s': cpu_s,
           'reference_objective': reference_value, 'terminal_point': terminal,
           'successful': status == 'completed', 'passes_accuracy_checks': accurate,
           'terminal_role': 'accepted_solution' if status == 'completed' else 'last_accepted_incumbent_not_certified_optimal',
           'hybrid_state': rec.state if rec else None, 'highs_version': H._Highs().version(),
           'master_options': MASTER_OPTIONS, 'final_master_support': None,
           'master_solve_trace': [], 'column_append_trace': [],
           'box_oracle_calls': oracle_calls, 'box_oracle_wall_s': oracle_wall_s,
           'upper_bound_interpretation': 'floating-point surrogate; exact bound requires an exactly feasible incumbent and exact row-space arithmetic'}
    if rec is not None and rec.master_object is not None:
        row['master_solve_trace'] = rec.master_object.solve_trace
        row['column_append_trace'] = rec.master_object.append_trace
    if rec is not None and rec.last_weights is not None:
        ix = np.flatnonzero(rec.last_weights > 0)
        row['final_master_support'] = {'pool_indices': ix, 'vertices': rec.last_V[:, ix].T,
                                      'weights': rec.last_weights[ix], 'pool_size': rec.last_V.shape[1]}
    return G.json_safe(row)
