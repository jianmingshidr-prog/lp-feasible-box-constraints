#!/usr/bin/env python3
"""Small correctness checks only; no saved benchmark inputs or timing claims."""
import hashlib
import json
from pathlib import Path
import persistent as P

B, np = P.B, P.np
HERE = Path(__file__).resolve().parent


def main():
    cases = [
        ('two_variable', (np.array([[1., -2.]]), np.array([0.]), np.array([2., 1.]), np.zeros(2), np.ones(2))),
        ('dependent_rows', (np.array([[1., 1.], [2., 2.]]), np.array([1., 2.]), np.array([1., 2.]), np.zeros(2), np.ones(2))),
        ('fixed_box', (np.array([[1., 1.]]), np.array([3.]), np.array([2., -1.]), np.array([1., 2.]), np.array([1., 2.]))),
        ('zero_rows', (np.zeros((1, 3)), np.zeros(1), np.array([1., -2., 3.]), np.zeros(3), np.ones(3))),
    ]
    cases.extend((f, B.generate(f, 4, 16, 20010203)) for f in ('fhyz2009', 'dense_feasible', 'designed_degenerate'))
    rows = []
    for name, data in cases:
        A, b, c, l, u = data
        ref = float(-B.lp(-c, A, b, list(zip(l, u))).fun)
        for mode in ('affine', 'dual', 'direct', 'intrinsic'):
            result = P.run_method(data, mode, 5., ref)
            assert result['successful'], (name, mode, result['status'], result['error'])
            appends = result['column_append_trace']
            assert all(r['basis_valid_before'] and r['basis_valid_after'] for r in appends)
            solves = result['master_solve_trace']
            assert all(r['basis_valid_at_start'] for r in solves[1:])
            state = result['hybrid_state']
            assert state['algorithm4_calls'] == len(state['safeguard_trace'])
            assert state['master_solves_completed'] == len(state['master_trace'])
            assert len(appends) == state['geometric_additions']+state['dual_additions']
            if mode == 'dual':
                assert state['geometry_calls'] == 0 and state['support_trace'] == []
            support = result['final_master_support']
            restored = np.array(support['vertices']).T@np.array(support['weights'])
            assert np.max(abs(restored-np.array(result['terminal_point']['x']))) < 1e-9
            rows.append({'case': name, 'pricing': mode, 'status': result['status'],
                         'objective': result['terminal_point']['objective'],
                         'reference_objective': ref, 'master_solves': len(solves),
                         'warm_starts': sum(r['basis_valid_at_start'] for r in solves),
                         'column_additions': len(appends), 'guards': state['guard_activations']})
    # Fixed-support structural checks, not performance runs.
    A = np.array([[1., 2., -1., 0.], [0., 1., 1., 2.]])
    S = np.array([[0., 1.], [1., 0.], [0., 1.], [1., 0.]])
    x0 = S@np.array([.375, .625])
    c = np.array([2., -1., 3., .5])
    # The active equations are consistent for any pair of columns if T != 0.
    R, _ = P.row_space_basis(A)
    d0, residual = P.intrinsic_reduced_cost(S, x0, c, R)
    assert residual < 1e-12
    transforms = [np.array([[2., 1.], [-1., 3.]])@A,
                  np.diag([.25, 4.])@A, np.vstack((A, 2*A[0]-3*A[1]))]
    invariance_errors = []
    for transformed in transforms:
        R2, _ = P.row_space_basis(transformed)
        d2, residual = P.intrinsic_reduced_cost(S, x0, c, R2)
        error = float(np.max(abs(d2-d0)))
        assert error < 1e-12 and residual < 1e-12
        invariance_errors.append(error)
    # Basis rotation must not change the selected reduced cost.
    Q = np.array([[.6, -.8], [.8, .6]])
    dq, _ = P.intrinsic_reduced_cost(S, x0, c, R@Q)
    assert np.max(abs(dq-d0)) < 1e-12
    # A complete positive master basis gives the ordinary unique dual.
    Af = np.array([[1., 2.]])
    Sf = np.array([[0., 1.], [0., 0.]])
    xf = np.array([.5, 0.])
    cf = np.array([1., 3.])
    Rf, _ = P.row_space_basis(Af)
    df, residual = P.intrinsic_reduced_cost(Sf, xf, cf, Rf)
    assert np.max(abs(df-np.array([0., 1.]))) < 1e-12
    # Verify the phase-I infeasibility path for the replacement loop.
    bad = (np.array([[1., 1.]]), np.array([3.]), np.ones(2), np.zeros(2), np.ones(2))
    r = P.run_method(bad, 'dual', 5., 0.)
    assert r['status'] == 'numerical_failure' and 'positive Phase I residual' in r['error']
    report = {'kind': 'development_correctness_only', 'benchmark_timing_claim': False,
              'checks_passed': True, 'solves': rows,
              'intrinsic_row_representation_errors': invariance_errors,
              'intrinsic_basis_rotation_error': float(np.max(abs(dq-d0))),
              'infeasible_phase_i_detected': True, 'highs_version': P.H._Highs().version(),
              'numpy_version': np.__version__, 'scipy_version': B.scipy.__version__,
              'source_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                for p in (HERE/'persistent.py', Path(__file__))}}
    (HERE/'smoke.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(json.dumps({'checks_passed': True, 'small_method_solves': len(rows),
                      'max_row_invariance_error': max(invariance_errors)}))


if __name__ == '__main__':
    main()
