#!/usr/bin/env python3
"""Recompute the numbers reported in the paper from the integrated CSV files of data/ alone,
and compare them with the published values. Run from the repository root: python data/verify_data.py
Exits with an error if any value differs."""
import csv, json, statistics as st, sys
from collections import defaultdict
from pathlib import Path

D = Path(__file__).resolve().parent
fails = []
def check(name, got, want):
    ok = got == want
    print(f"{'ok ' if ok else 'BAD'} {name}: {got}" + ('' if ok else f'  (paper: {want})'))
    if not ok: fails.append(name)
def rows(f): return list(csv.DictReader(open(D / f)))
def ft(t):
    return '--' if t is None else (f'{t:.3f}' if t < 0.1 else f'{t:.2f}' if t < 10 else f'{t:.1f}' if t < 100 else f'{t:.0f}')
def by_inst(R):
    g = defaultdict(dict)
    for r in R: g[r['instance_id']][r['method']] = r
    return g

# ---- Table 1 (60 LPs, 300 runs): solved, common, reuse faster, median CPU ratio
g = by_inst(rows('runs_60lp.csv'))
ok = lambda r: r is not None and r['success'] == '1'
ref = 'lp_feasible_reuse'
check('Table 1: LP-Feasible with reuse solved', sum(ok(v.get(ref)) for v in g.values()), 50)
want = {'persistent_affine': ('50/60', 50, 46, '0.682'), 'persistent_dual': ('50/60', 50, 1, '1.675'),
        'lp_newton': ('54/60', 48, 1, '2.916'), 'direct_highs': ('60/60', 50, 0, '52.836')}
for c, w in want.items():
    pr = [(float(v[ref]['cpu_s']), float(v[c]['cpu_s'])) for v in g.values() if ok(v.get(ref)) and ok(v.get(c))]
    got = (f"{sum(ok(v.get(c)) for v in g.values())}/60", len(pr), sum(a < b for a, b in pr), f"{st.median(a / b for a, b in pr):.3f}")
    check(f'Table 1 row {c}', got, w)
pa = [(float(v[ref]['cpu_s']), float(v['persistent_affine']['cpu_s'])) for v in g.values() if ok(v.get(ref)) and ok(v.get('persistent_affine'))]
check('Sec. 4.1: median CPU saving of dual reuse (%)', f"{100 * (1 - st.median(a / b for a, b in pa)):.1f}", '31.8')

# ---- Table 2 (250-LP study, four main families): solved/attempted and median wall time of solved runs
R = rows('runs_250lp.csv')
main = [r for r in R if r['family'] != 'r1draft']; pos = [r for r in R if r['family'] == 'r1draft']
T2 = {(100, 10): ['20/20 0.018', '20/20 0.016', '20/20 0.030', '20/20 0.083', '16/20 0.040', '20/20 0.006'],
      (100, 20): ['20/20 0.023', '20/20 0.024', '20/20 0.035', '20/20 0.21', '15/20 0.099', '20/20 0.007'],
      (250, 25): ['20/20 0.044', '20/20 0.043', '20/20 0.070', '20/20 0.54', '14/20 0.25', '20/20 0.011'],
      (250, 50): ['20/20 0.097', '20/20 0.094', '20/20 0.13', '20/20 3.65', '15/20 0.95', '20/20 0.019'],
      (500, 50): ['20/20 0.17', '20/20 0.16', '20/20 0.23', '20/20 6.90', '13/20 1.51', '20/20 0.035'],
      (500, 100): ['20/20 0.52', '20/20 0.53', '20/20 0.86', '20/20 137', '14/20 16.2', '20/20 0.084'],
      (1000, 100): ['20/20 1.02', '20/20 0.99', '20/20 2.09', '7/20 152', '12/20 25.3', '20/20 0.19'],
      (1000, 200): ['20/20 4.58', '20/20 4.56', '20/20 12.7', '0/20', '5/20 17.2', '20/20 0.76'],
      (2000, 200): ['20/20 10.6', '20/20 11.5', '20/20 25.3', '0/20', '4/20 42.9', '20/20 1.38'],
      (2000, 400): ['20/20 64.1', '20/20 63.7', '18/20 171', '0/20', '0/20', '20/20 6.90']}
METH = ['blf2', 'dual2', 'blf_Kh', 'blf_K1', 'lp_newton', 'highs']
for (n, m), want in T2.items():
    got = []
    for meth in METH:
        rr = [r for r in main if int(r['n']) == n and int(r['m']) == m and r['method'] == meth]
        s = [float(r['wall_s']) for r in rr if r['success'] == '1']
        got.append(f"{len(s)}/{len(rr)}" + (f" {ft(st.median(s))}" if s else ''))
    check(f'Table 2 row n={n} m={m}', got, want)

# ---- Section 4.2 statements
gm, gp = by_inst(main), by_inst(pos)
solved = lambda g, meth: sum(ok(v.get(meth)) for v in g.values())
check('BLF solved (main, Positive)', (solved(gm, 'blf2'), solved(gp, 'blf2')), (200, 50))
check('LP-Newton solved (main, Positive)', (solved(gm, 'lp_newton'), solved(gp, 'lp_newton')), (108, 27))
check('K=1 solved (main, Positive)', (solved(gm, 'blf_K1'), solved(gp, 'blf_K1')), (127, 35))
check('HiGHS solved', solved(gm, 'highs') + solved(gp, 'highs'), 250)
both = [(float(v['blf2']['wall_s']), float(v['lp_newton']['wall_s'])) for v in gm.values() if ok(v.get('blf2')) and ok(v.get('lp_newton'))]
check('main instances solved by BLF and LP-Newton', len(both), 108)
check('BLF faster than LP-Newton on', sum(a < b for a, b in both), 107)
check('median LP-Newton/BLF wall-time ratio', f"{st.median(b / a for a, b in both):.1f}", '10.3')
hb = defaultdict(list)
for g_ in (gm, gp):
    for v in g_.values():
        if ok(v.get('blf2')): hb[(int(v['blf2']['n']), int(v['blf2']['m']))].append(float(v['blf2']['wall_s']) / float(v['highs']['wall_s']))
check('HiGHS faster than BLF on every instance', all(q > 1 for x in hb.values() for q in x), True)
med_n = {n: st.median([q for (nn, m), x in hb.items() if nn == n for q in x]) for n in (100, 250, 500, 1000, 2000)}
check('median time ratio BLF/HiGHS for n = 100, 250, 500, 1000, 2000 (rounded)', [round(med_n[n]) for n in sorted(med_n)], [3, 5, 5, 6, 9])
check('largest BLF relative error (rounded)', f"{max(float(v['blf2']['rel_error']) for g in (gm, gp) for v in g.values()):.1e}", '1.4e-11')
k1 = [(float(v['blf_K1']['wall_s']), float(v['lp_newton']['wall_s'])) for g in (gm, gp) for v in g.values() if ok(v.get('blf_K1')) and ok(v.get('lp_newton'))]
check('K=1 vs LP-Newton: both solved, K=1 slower, median ratio', (len(k1), sum(a > b for a, b in k1), f"{st.median(a / b for a, b in k1):.1f}"), (119, 100, '2.3'))
check('solved by K=1 only / by LP-Newton only',
      (sum(ok(v.get('blf_K1')) and not ok(v.get('lp_newton')) for g in (gm, gp) for v in g.values()),
       sum(ok(v.get('lp_newton')) and not ok(v.get('blf_K1')) for g in (gm, gp) for v in g.values())), (43, 16))

# ---- Fig. 2 (performance profile without HiGHS, 200 main instances)
P = ['blf2', 'dual2', 'blf_Kh', 'blf_K1', 'lp_newton']
best = {i: min(float(v[p]['wall_s']) for p in P if ok(v.get(p))) for i, v in gm.items()}
within = lambda p, tau: sum(ok(v.get(p)) and float(v[p]['wall_s']) <= tau * best[i] for i, v in gm.items())
check('Fig. 2: BLF within 1.5x of fastest', within('blf2', 1.5), 197)
check('Fig. 2: LP-Newton within 10x of fastest', within('lp_newton', 10), 52)

# ---- Fig. 3 / Table S11 (structured study): W/T/L and median speed-up vs the fastest correct HiGHS setting
S = rows('runs_structured.csv')
H = ['highs_dual', 'highs_dual_np', 'highs_ipm', 'highs_ipm_np', 'highs_primal']
cfg = defaultdict(list)
for i, v in by_inst(S).items():
    r0 = next(iter(v.values())); cfg[(r0['family'], int(r0['m']), int(r0['n']))].append(v)
summary = json.load(open(D.parent / 'r2_block_lpf' / 'tables_final' / 'structured_summary.json'))
for (fam, m, n), L in sorted(cfg.items()):
    W = T = Lo = 0; ratios = []
    for v in L:
        hs = [float(v[h]['wall_s']) for h in H if ok(v.get(h))]
        b = v.get('blf_stall')
        if not hs or b is None: continue
        if not ok(b): Lo += 1; continue
        q = float(b['wall_s']) / min(hs); ratios.append(q)
        W += q < 0.9; T += 0.9 <= q <= 1.1; Lo += q > 1.1
    s = summary[f'{fam}_{m}_{n}']
    check(f'Fig. 3 {fam} m={m} n={n} W/T/L, median ratio',
          (W, T, Lo, round(st.median(ratios), 6) if ratios else None),
          (s['W'], s['T'], s['L'], round(s['med_ratio'], 6) if s['med_ratio'] is not None else None))

print('\nALL VALUES MATCH' if not fails else f'\n{len(fails)} MISMATCHES'); sys.exit(1 if fails else 0)
