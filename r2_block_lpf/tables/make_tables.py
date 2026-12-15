#!/usr/bin/env python3
"""Generate the paper's numerical tables and figure from the saved run records.

Reads (never writes) exp/, exp_v2/, exp_supp/, exp_supp_v2/ run records under
revision_dec10 and writes tab_*.tex, fig_profile.pdf and numbers.tex here.
Missing v2 records are shown as '--' so that the paper always compiles.
"""
import json, math, glob, os
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SETS = {'main': ['exp', 'exp_v2'], 'r1draft': ['exp_supp', 'exp_supp_v2']}
FAM_LABEL = {'fhyz': 'FHYZ', 'dense': 'dense', 'scaled': 'scaled', 'degen_block': 'degenerate', 'r1draft': 'R1-draft'}
FAMS = ['fhyz', 'dense', 'scaled', 'degen_block', 'r1draft']


def load(dirs):
    recs = []
    for d in dirs:
        for p in glob.glob(str(ROOT/d/'runs'/'*.json')):
            recs.append(json.loads(Path(p).read_text()))
    return recs


ALL = load(SETS['main']) + load(SETS['r1draft'])
SEED0 = 20261210


def med(v):
    v = sorted(v); k = len(v)
    return None if not k else (v[k//2] if k % 2 else .5*(v[k//2-1]+v[k//2]))


def ft(t):
    if t is None:
        return '--'
    if t < 0.1:
        return f'{t:.3f}'
    if t < 10:
        return f'{t:.2f}'
    if t < 100:
        return f'{t:.1f}'
    return f'{t:.0f}'


def by(recs, key):
    g = defaultdict(list)
    for r in recs:
        g[key(r)].append(r)
    return g


# ---------------------------------------------------------------- summary table
METH = [('blf2', r'BLF'), ('dual2', r'Dual'), ('blf_Kh', r'BLF$_{1}$'), ('blf_K1', r'$K{=}1$'),
        ('lp_newton', 'LP-Newton'), ('highs', 'HiGHS')]


def summary_table(recs, fname, caption, label):
    g = by(recs, lambda r: (r['n'], r['m'], r['method']))
    sizes = sorted({(r['n'], r['m']) for r in recs})
    L = [r'\begin{table}[t]\centering\footnotesize\setlength{\tabcolsep}{3pt}',
         r'\caption{' + caption + '}\\label{' + label + '}',
         r'\begin{tabular}{@{}rr' + 'r'*len(METH) + '@{}}', r'\toprule',
         r'$n$ & $m$ & ' + ' & '.join(l for _, l in METH) + r'\\', r'\midrule']
    for n, m in sizes:
        cells = []
        for meth, _ in METH:
            rs = g.get((n, m, meth), [])
            if not rs:
                cells.append('--'); continue
            ok = [r for r in rs if r['success']]
            cells.append(f"{len(ok)}/{len(rs)} {ft(med([r['wall_s'] for r in ok]))}" if ok else f"0/{len(rs)}")
        L.append(f'{n} & {m} & ' + ' & '.join(cells) + r'\\')
    L += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
    (HERE/fname).write_text('\n'.join(L)+'\n')


main = [r for r in ALL if r['family'] != 'r1draft']
supp = [r for r in ALL if r['family'] == 'r1draft']
summary_table(main, 'tab_summary.tex',
              r'Solved/attempted runs and median wall time (s) of the solved runs, over the four main families and five seeds '
              r'(20 instances per row; 300\,s limit; one thread). BLF: final Block LP-Feasible ($K=2m$); Dual: the same code with '
              r'dual pricing; BLF$_1$: first block version ($K=m/2$); $K{=}1$: unblocked method of the first revision. '
              r'Skipped runs (frozen skip rules) count as unsolved.', 'tab:summary')
summary_table(supp, 'tab_summary_r1draft.tex',
              r'As Table~\ref{tab:summary} for the R1-draft family (5 instances per row).', 'tab:summary-r1')

# ---------------------------------------------------------------- per-instance table (editor's columns)
def inst_rows(recs, seeds):
    g = by(recs, lambda r: (r['instance'], r['method']))
    insts = sorted({(FAMS.index(r['family']), r['n'], r['m'], r['seed'], r['instance']) for r in recs if r['seed'] in seeds})
    out = []
    for fi, n, m, s, iid in insts:
        b = g.get((iid, 'blf2'), [None])[0]
        nw = g.get((iid, 'lp_newton'), [None])[0]
        hs = g.get((iid, 'highs'), [None])[0]
        ref = (b or nw or hs or {}).get('reference_objective')

        def st(r):
            if r is None: return '--'
            if r['success']: return ft(r['wall_s'])
            return {'time_limit': 'T', 'numerical_failure': 'F', 'accuracy_failure': 'A', 'crashed': 'F'}.get(r['status'], 'S')
        if b is not None and b['success']:
            cols = [f"{b['objective']:.6g}", str(b['outer_iterations']), str(b['safeguard_calls']),
                    f"{b['max_support']}/{b['final_support']}", str(b['pool_size']), ft(b['cpu_s'])]
        else:
            cols = [f'{ref:.6g}' if ref is not None else '--'] + ['--']*4 + [st(b)]
        out.append([FAM_LABEL[r_fam(iid)], str(n), str(m), str(s-SEED0+1)] + cols + [st(nw), st(hs)])
    return out


def r_fam(iid):
    for f in sorted(FAMS, key=len, reverse=True):
        if iid.startswith(f+'_'):
            return f
    return iid.split('_')[0]


HDR = (r'Family & $n$ & $m$ & s & $c^Tx^*$ & It. & Safeg. & Supp. max/fin. & Pool & CPU (s) & LP-N & HiGHS\\')


def inst_table(rows, fname, long=False, caption='', label=''):
    if long:
        L = [r'\begin{scriptsize}\setlength{\tabcolsep}{2.5pt}', r'\begin{longtable}{@{}lrrr r rrrr r rr@{}}',
             r'\caption{' + caption + '}\\label{' + label + r'}\\', r'\toprule', HDR, r'\midrule\endfirsthead',
             r'\toprule', HDR, r'\midrule\endhead']
    else:
        L = [r'\begin{table}[p]\centering\scriptsize\setlength{\tabcolsep}{2.5pt}\renewcommand{\arraystretch}{0.86}',
             r'\caption{' + caption + '}\\label{' + label + '}',
             r'\begin{tabular}{@{}lrrr r rrrr r rr@{}}', r'\toprule', HDR, r'\midrule']
    for r in rows:
        L.append(' & '.join(r) + r'\\')
    L += [r'\bottomrule', r'\end{longtable}', r'\end{scriptsize}'] if long else [r'\bottomrule', r'\end{tabular}', r'\end{table}']
    (HERE/fname).write_text('\n'.join(L)+'\n')


CAP = (r'Per-instance results of the final Block LP-Feasible method (BLF, $K=2m$). $c^Tx^*$: optimal value returned '
       r'(agrees with HiGHS to relative error $\le10^{-7}$); It.: outer iterations (passes of Algorithm~\ref{alg:blf}); '
       r'Safeg.: calls of the dual safeguard (Algorithm~\ref{alg:safeguard}); Supp.: largest and final number of '
       r'positive master weights (working set); Pool: final number of stored block columns; CPU: CPU seconds including '
       r'phase~I. LP-N and HiGHS: wall seconds; T = time limit, F = numerical failure, A = accuracy failure, S = skipped by the '
       r'frozen rules.')
inst_table(inst_rows(ALL, {SEED0}), 'tab_instances_main.tex', False,
           CAP + r' One seed (s = 1) per configuration; all five seeds are in the supplement.', 'tab:instances')
inst_table(inst_rows(ALL, set(range(SEED0, SEED0+5))), 'tab_instances_full.tex', True, CAP, 'tab:instances-full')

# ---------------------------------------------------------------- performance profile
try:
    import numpy as np
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    PM = [('blf2', 'Block LP-Feasible ($K=2m$)', 'C3', '-'), ('dual2', 'dual pricing ($K=2m$)', 'C1', '--'),
          ('blf_Kh', 'Block LP-Feasible v1 ($K=m/2$)', 'C0', '-.'), ('blf_K1', 'unblocked ($K=1$)', 'C0', ':'),
          ('lp_newton', 'LP-Newton', 'C2', '-'), ('highs', 'HiGHS (reference)', 'k', '-')]
    times = defaultdict(dict)
    for r in main:
        times[r['instance']][r['method']] = r['wall_s'] if r['success'] else math.inf
    taus = np.logspace(0, 4, 500)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for ax, sub, title in ((axes[0], [p for p in PM], 'all methods'),
                           (axes[1], [p for p in PM if p[0] != 'highs'], 'HiGHS excluded')):
        keys = [p[0] for p in sub]
        for meth, lab, col, ls in sub:
            ratios = []
            for iid, t in times.items():
                best = min([v for k, v in t.items() if k in keys] or [math.inf])
                if not math.isfinite(best):
                    continue
                ratios.append(t.get(meth, math.inf)/best)
            ratios = np.array(ratios)
            if len(ratios):
                ax.step(taus, [(ratios <= x).mean() for x in taus], where='post', color=col, linestyle=ls, label=lab)
        ax.set_xscale('log'); ax.set_xlabel(r'$\tau$'); ax.set_ylim(0, 1.02); ax.grid(alpha=.3); ax.set_title(title, fontsize=9)
    axes[0].set_ylabel(r'fraction solved within $\tau\times$best')
    axes[1].legend(fontsize=7, loc='lower right')
    fig.tight_layout(); fig.savefig(HERE/'fig_profile.pdf')
except ImportError:
    pass

# ---------------------------------------------------------------- numbers used in the text
def cnt(recs, meth, cond=lambda r: True):
    rs = [r for r in recs if r['method'] == meth and cond(r)]
    return sum(r['success'] for r in rs), len(rs)


N = {}
MN = {'blf2': 'BLF', 'dual2': 'Dual', 'blf_Kh': 'Vone', 'blf_K1': 'Kone', 'lp_newton': 'Newton', 'highs': 'Highs'}
for meth in MN:
    s, a = cnt(main, meth); N[f'{MN[meth]}Solved'] = s; N[f'{MN[meth]}Att'] = a
    s, a = cnt(supp, meth); N[f'{MN[meth]}SolvedRone'] = s; N[f'{MN[meth]}AttRone'] = a
geo = defaultdict(lambda: [0, 0])
for r in main + supp:
    if r['method'] == 'blf2':
        geo[r['family']][0] += r.get('geometric_steps') or 0
        geo[r['family']][1] += r.get('geometric_differs_material') or 0
for f in FAMS:
    s, d = geo[f]
    N['diff'+{'fhyz': 'Fhyz', 'dense': 'Dense', 'scaled': 'Scaled', 'degen_block': 'Degen', 'r1draft': 'Rone'}[f]] = f'{100*d/s:.1f}' if s else '--'
b2 = [r for r in main + supp if r['method'] == 'blf2']
N['reuseHits'] = sum(r.get('reuse_hits') or 0 for r in b2)
N['geoSteps'] = sum(r.get('geometric_steps') or 0 for r in b2)
N['safeguardCalls'] = sum(r.get('safeguard_calls') or 0 for r in b2)
N['geoRejections'] = sum(r.get('geometric_rejections') or 0 for r in b2)
N['runsWithSafeguard'] = sum((r.get('safeguard_calls') or 0) > 0 for r in b2)
N['blfRuns'] = len(b2)
ok2 = [r for r in b2 if r['success']]
N['maxRelErr'] = f"{max([r['rel_error_vs_highs'] for r in ok2], default=0):.1e}"
gk = by(main, lambda r: (r['instance']))
spd = [gk[i] for i in gk]
pair = [(next(r for r in v if r['method'] == 'blf2'), next(r for r in v if r['method'] == 'lp_newton'))
        for v in spd if any(r['method'] == 'blf2' for r in v) and any(r['method'] == 'lp_newton' for r in v)]
both = [(a['wall_s'], b['wall_s']) for a, b in pair if a['success'] and b['success']]
N['commonNewton'] = len(both)
N['fasterThanNewton'] = sum(a < b for a, b in both)
N['medRatioNewton'] = f"{med([b/a for a, b in both]):.1f}" if both else '--'
pairh = [(next(r for r in v if r['method'] == 'blf2'), next(r for r in v if r['method'] == 'highs'))
         for v in spd if any(r['method'] == 'blf2' for r in v)]
bh = [(a['wall_s'], b['wall_s']) for a, b in pairh if a['success'] and b['success']]
N['medRatioHighs'] = f"{med([a/b for a, b in bh]):.0f}" if bh else '--'
pv = [(next(r for r in v if r['method'] == 'blf2'), next(r for r in v if r['method'] == 'blf_Kh'))
      for v in spd if any(r['method'] == 'blf2' for r in v) and any(r['method'] == 'blf_Kh' for r in v)]
bv = [(a['wall_s'], b['wall_s']) for a, b in pv if a['success'] and b['success']]
N['medRatioVone'] = f"{med([b/a for a, b in bv]):.2f}" if bv else '--'
L = ['% generated by make_tables.py'] + [f'\\newcommand{{\\num{k}}}{{{v}}}' for k, v in N.items()]
(HERE/'numbers.tex').write_text('\n'.join(L)+'\n')
print(json.dumps(N, indent=0))
