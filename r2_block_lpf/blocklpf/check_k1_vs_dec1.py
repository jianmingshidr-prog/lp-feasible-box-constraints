#!/usr/bin/env python3
"""K=1 Block LP-Feasible vs the Dec 1 implementation on small saved inputs."""
import sys, json
from pathlib import Path
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
CODE = HERE.parent/'code_dec1'
sys.path[:0] = [str(HERE), str(CODE/'persistent_v3'), str(CODE/'dual_reuse_v4')]
import blocklpf as BL
import fastpath as F
P = F.P; np = BL.np
import os; EXP = Path(os.environ.get('LPF_V1_EXPERIMENTS', '../../experiments'))  # experiments/ folder of release v1.2.0
refs = {(r['family'], r['m'], r['n'], r['seed']): r['objective'] for r in json.load(open(EXP/'results_full.json')) if r['method'] == 'highs_ds'}
cases = [('fhyz2009', 10, 200, 20261128), ('dense_feasible', 20, 80, 20261128), ('designed_degenerate', 20, 80, 20261128)]
rows = []
for fam, m, n, s in cases:
    with np.load(EXP/f'instances/{fam}_m{m}_n{n}_s{s}.npz') as z:
        data = tuple(z[k].copy() for k in 'Abclu')
    ref = refs[(fam, m, n, s)]
    pairs = [('affine, no reuse', lambda: P.run_method(data, 'affine', 60, ref), dict(pricing='geometric', reuse=False)),
             ('affine + dual reuse', lambda: F.run_method(data, 60, ref), dict(pricing='geometric', reuse=True)),
             ('dual-guided', lambda: P.run_method(data, 'dual', 60, ref), dict(pricing='dual', reuse=False))]
    for label, dec1, kw in pairs:
        reps_d = [dec1() for _ in range(3)]
        reps_b = [BL.run(data, K=1, limit=60, **kw) for _ in range(3)]
        d = reps_d[0]; hs = d['hybrid_state']; b = reps_b[0]
        A, bb, c, l, u = data
        row = {'instance': f'{fam}_m{m}_n{n}_s{s}', 'variant': label,
               'dec1': {'status': d['status'], 'outer': hs['algorithm3_iterations'], 'geo_add': hs['geometric_additions'],
                        'safeguard': hs['algorithm4_calls'], 'dual_add': hs['dual_additions'], 'pool': hs['current_pool_size'],
                        'objective': d['terminal_point']['objective'], 'certificate': hs.get('certificate')},
               'block_K1': {'status': b['status'], 'outer': b['outer_iterations'], 'geo_add': b['geometric_additions'],
                            'safeguard': b['safeguard_calls'], 'dual_add': b['dual_additions'], 'pool': b['pool_size'],
                            'objective': float(c@b['x']), 'certificate': b['certificate']}}
        row['dec1_outer_over_3_repeats'] = [r['hybrid_state']['algorithm3_iterations'] for r in reps_d]
        row['blockK1_outer_over_3_repeats'] = [r['outer_iterations'] for r in reps_b]
        row['same_counts'] = all(row['dec1'][k] == row['block_K1'][k] for k in ('outer', 'geo_add', 'safeguard', 'dual_add', 'pool', 'certificate'))
        row['objective_rel_diff'] = abs(row['dec1']['objective']-row['block_K1']['objective'])/(1+abs(ref))
        rows.append(row); print(json.dumps(row))
(HERE/'k1_vs_dec1.json').write_text(json.dumps(rows, indent=1))
print('identical traces:', sum(r['same_counts'] for r in rows), '/', len(rows))
