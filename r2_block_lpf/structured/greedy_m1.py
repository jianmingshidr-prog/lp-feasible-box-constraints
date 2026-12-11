"""Exact ratio greedy for the m=1 continuous resource-allocation LP (reference, O(n log n)):
max c'x s.t. a'x = b, 0 <= x <= 1 with a > 0, c > 0: sort by c_j/a_j, fill in order, one fractional item."""
import os
for v in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'): os.environ[v]='1'
import sys, json, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_struct_gen import generate
n, seed = int(sys.argv[1]), int(sys.argv[2])
A, b, c, l, u = generate('knapsack', 1, n, seed); a = A[0]
best = None
for rep in range(3):
    t = time.perf_counter()
    order = np.argsort(-c/a); cum = np.cumsum(a[order])
    k = int(np.searchsorted(cum, b[0]))
    x = np.zeros(n); x[order[:k]] = 1.
    if k < n: x[order[k]] = (b[0]-(cum[k-1] if k else 0.))/a[order[k]]
    w = time.perf_counter()-t; best = w if best is None else min(best, w)
print(json.dumps({'instance': f'knapsack_m1_n{n}_s{seed}', 'method': 'greedy', 'wall_s_first': w if rep == 0 else None,
                  'wall_s_min3': best, 'obj': float(c@x), 'eq_residual': float(abs(a@x-b[0])/(1+abs(b[0])))}))
