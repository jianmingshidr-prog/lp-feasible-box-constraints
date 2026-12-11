#!/usr/bin/env python3
"""Unit tests: small exact LPs (paper examples) for K in {1,2,3}, both pricings."""
import sys, itertools
import os; _R=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # r2_block_lpf/
sys.dont_write_bytecode = True
sys.path[:0]=[_R+'/blocklpf_v2']
import blocklpf_v2 as BL
import itertools as _it
CONFIGS=[dict(),dict(extra_flips=2),dict(prune_after=2,prune_budget=5),dict(init_vc=True),dict(strategy=1),dict(extra_flips=2,prune_after=2,init_vc=True,strategy=1)]
np = BL.np

def brute(A, b, c, l, u):
    return -BL.B.lp(-c, A, b, list(zip(l, u))).fun

CASES = {
 'paper_2D_worked_example': (np.array([[1., 1.]]), np.array([1.]), np.array([1., 2.]), -np.ones(2), np.ones(2), 2.0),
 'paper_fixed_3var_LP': (np.array([[1., 0, 0], [0, 1., 0]]), np.array([.5, .5]), np.array([1., 0, 1]), np.zeros(3), np.ones(3), 1.5),
 'paper_counterexample_M=5': (np.array([[1., 1, 1]]), np.array([1.]), np.array([0., -10., 1.]), np.zeros(3), np.ones(3), 1.0),
 'redundant_rows_fixed_var': (np.array([[1., 1, 0], [2., 2, 0]]), np.array([1., 2.]), np.zeros(3), np.zeros(3), np.array([1., 1, 0]), 0.0),
 'ratio_row': (np.array([[1., -2.]]), np.array([0.]), np.array([2., 1.]), np.zeros(2), np.ones(2), None),
 'singleton_feasible': (np.array([[1., 1.]]), np.array([3.]), np.array([2., -1.]), np.array([1., 2.]), np.array([1., 2.]), 0.0),
 'identity_rows': (np.eye(3), np.array([0., 1., .5]), np.array([3., -1., 2.]), np.zeros(3), np.ones(3), None),
}
for s in range(10):
    A, b, c, l, u = BL.B.generate('degenerate', 3, 8, s)
    CASES[f'degenerate_3x8_s{s}'] = (A, b, c, l, u, None)
fails = 0; n = 0
for cfg, (name, (A, b, c, l, u, val)) in _it.product(CONFIGS, CASES.items()):
    BL.OPT.update({'extra_flips': 0, 'prune_after': 0, 'prune_budget': 20, 'init_vc': False, 'strategy': 4}); BL.OPT.update(cfg)
    ref = brute(A, b, c, l, u)
    if val is not None: assert abs(ref-val) < 1e-12, (name, ref, val)
    for K, pricing, reuse in itertools.product(range(1, min(3, A.shape[1])+1), ('geometric', 'dual'), (True, False)):
        r = BL.run((A, b, c, l, u), K=K, pricing=pricing, reuse=reuse, limit=30)
        x = r['x']; n += 1
        good = (r['status'] == 'completed' and abs(c@x-ref) <= 1e-9*(1+abs(ref)) and
                np.max(abs(A@x-b)) <= 1e-9 and np.all(x >= l-1e-12) and np.all(x <= u+1e-12))
        if not good:
            fails += 1; print('FAIL', name, K, pricing, reuse, r['status'], r['error'], c@x if x is not None else None, ref)
# infeasible instance must be detected
r = BL.run((np.array([[1.]]), np.array([2.]), np.array([1.]), np.array([0.]), np.array([1.])), K=1)
assert r['status'] == 'numerical_failure' and ('Phase I' in r['error'] or 'LP status' in r['error']), r
print(f'{n} solver checks, {fails} failures; infeasibility detected')
sys.exit(1 if fails else 0)
