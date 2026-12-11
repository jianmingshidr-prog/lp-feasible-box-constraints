"""Shared definitions for the frozen Dec 10 experiment (Block LP-Feasible)."""
from pathlib import Path
import os
for v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[v] = '1'
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
INST = ROOT/'exp_supp'/'instances'   # amendment: frozen instances, read only
FROZEN_RUNS = ROOT/'exp_supp'/'runs'
RUNS = HERE/'runs'
SOLS = HERE/'solutions'
FAMILIES = ('r1draft',)
SIZES = (100, 250, 500, 1000, 2000)
RATIOS = (10, 5)                 # m = n/10 and m = n/5
SEEDS = tuple(20261210+i for i in range(5))
LIMIT_S = 300.
ACCURACY_TOL = 1e-7
STAGES = {1: (100, 250), 2: (500,), 3: (1000,), 4: (2000,)}


def k_values(m):
    return {'K1': 1, 'Kq': max(1, round(m/4)), 'Kh': max(1, round(m/2))}


def methods(m):
    out = {}
    for tag, K in k_values(m).items():
        out[f'blf_{tag}'] = ('blf', K)
        out[f'dual_{tag}'] = ('dual', K)
    out['lp_newton'] = ('lp_newton', None)
    out['highs'] = ('highs', None)
    return out


def generate(family, m, n, seed):
    """Instance generators. fhyz = generator used in the paper for Fujishige et al. [4]."""
    rng = np.random.default_rng([seed, n, m, FAMILIES.index(family)])
    if family == 'r1draft':
        # construction in the user's R1 MATLAB script (LP_Interior_Approach.m, commented block):
        # A = 100*rand(m,n); x_feasible = rand(n,1); b = A*x_feasible; c = rand(n,1); l = 0, u = 1
        A = 100*rng.uniform(0, 1, (m, n)); xb = rng.uniform(0, 1, n); b = A@xb
        c = rng.uniform(0, 1, n); l = np.zeros(n); u = np.ones(n)
    elif family == 'fhyz':
        A = rng.uniform(0, 1, (m, n)); c = rng.uniform(-.5, .5, n); xb = rng.uniform(0, 10, n)
        b = A@xb; l = np.zeros(n); u = np.full(n, 10.)
    elif family == 'dense':
        A = rng.uniform(-1, 1, (m, n)); c = rng.uniform(-1, 1, n); xb = rng.uniform(-1, 1, n)
        b = A@xb; l = -np.ones(n); u = np.ones(n)
    elif family == 'scaled':
        # dense random rows multiplied by 10^(4 s_i), s_1 = 0, s_m = 1, others U(0,1)
        A = rng.uniform(-1, 1, (m, n)); s = rng.uniform(0, 1, m); s[0], s[-1] = 0., 1.
        A = A*(10.**(4*s))[:, None]
        c = rng.uniform(-1, 1, n); xb = rng.uniform(-1, 1, n)
        b = A@xb; l = -np.ones(n); u = np.ones(n)
    elif family == 'degen_block':
        # generalisation of the paper's designed degenerate family: row i acts on its own
        # group of g = n/m columns with pattern 1,-2,1,-2,...; b = 0, box [0,1]^n
        g = n//m
        A = np.zeros((m, n))
        for i in range(m):
            A[i, i*g:(i+1)*g] = [1. if j % 2 == 0 else -2. for j in range(g)]
        c = rng.uniform(.5, 1.5, n); b = np.zeros(m); l = np.zeros(n); u = np.ones(n)
    else:
        raise ValueError(family)
    return A, b, c, l, u


def instance_id(family, m, n, seed):
    return f'{family}_m{m}_n{n}_s{seed}'


# ---- v2 amendment (Dec 11 2026): final Block LP-Feasible v2 only; other methods are read from the frozen runs
V2_OPT = {'prune_after': 5, 'prune_budget': 20, 'init_vc': True, 'strategy': 1}
V2_KMUL = 2.0
def methods(m):
    K = max(1, int(round(V2_KMUL*m)))
    return {'blf2': ('blf2', K), 'dual2': ('dual2', K)}
