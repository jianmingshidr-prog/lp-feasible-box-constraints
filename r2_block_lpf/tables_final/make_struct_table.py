"""Table for the structured study (study B): medians and paired W/T/L vs the best HiGHS variant.
HiGHS records: studyB.jsonl (+ studyB_m2.jsonl); BLF records: studyB_blf_v3fix.jsonl (+ m2); greedy: studyB_greedy.jsonl."""
import json, collections, statistics as st, os
HERE = os.environ.get('STRUCT_DIR', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'structured'))
OUT = os.path.dirname(os.path.abspath(__file__))
def load(f):
    p = os.path.join(HERE, f)
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []
H = ['highs_dual', 'highs_dual_np', 'highs_ipm', 'highs_ipm_np', 'highs_primal']
FIXED = load('studyB_blf_v3fix.jsonl')
PROVISIONAL = not FIXED
recs = [r for r in load('studyB.jsonl') if r['method'] in H or (PROVISIONAL and r['method'].startswith('blf'))] + load('studyB_m2.jsonl') + FIXED
FLAG = set()
if os.path.exists(os.path.join(HERE, 'flagged_records.json')): FLAG = {tuple(x) for x in json.load(open(os.path.join(HERE, 'flagged_records.json')))}
recs = [r for r in recs if (r['instance'], r['method']) not in FLAG or r.get('note','').startswith('rerun')]
g = collections.defaultdict(dict)
for r in recs:
    if r['method'].startswith('blf') and r['instance'].startswith('knapsack_m2') and r['method'] in g[r['instance']]:
        continue
    g[r['instance']][r['method']] = r
greedy = {r['instance']: r for r in load('studyB_greedy.jsonl')}
def ok(r, ref):
    return (r is not None and r.get('status') == 'completed' and r.get('obj') is not None and abs(r['obj']-ref)/(1+abs(ref)) <= 1e-7
            and r.get('eq_residual') is not None and r['eq_residual'] <= 1e-7 and r.get('bound_violation') is not None and r['bound_violation'] <= 1e-7)
cfg = collections.defaultdict(list)
for i, v in g.items():
    hs = [v[h] for h in H if h in v and v[h].get('status') == 'completed' and v[h].get('obj') is not None]
    if not hs: continue
    ref = max(h['obj'] for h in hs); r0 = next(iter(v.values()))
    cfg[(r0['family'], r0['m'], r0['n'])].append((i, v, ref))
def med(xs): return f"{st.median(xs):.3g}" if xs else '--'
rows = []; summary = {}
for k in sorted(cfg, key=lambda k: (k[0] != 'knapsack', k[1], k[2])):
    fam, m, n = k; L = cfg[k]
    col = {}
    for meth in ['blf_dual', 'blf_stall'] + H:
        xs = [v[meth]['wall_s'] for i, v, ref in L if meth in v and ok(v[meth], ref)]
        col[meth] = (len(xs), med(xs))
    W = T = Lo = 0; ratios = []
    for i, v, ref in L:
        best = [v[h]['wall_s'] for h in H if h in v and ok(v[h], ref)]
        b = v.get('blf_stall')
        if not best or b is None: continue
        if not ok(b, ref): Lo += 1; continue
        q = b['wall_s']/min(best); ratios.append(q)
        W += q < 0.9; T += 0.9 <= q <= 1.1; Lo += q > 1.1
    gr = [greedy[i]['wall_s_min3'] for i, v, ref in L if i in greedy]
    summary[k] = dict(W=W, T=T, L=Lo, med_ratio=st.median(ratios) if ratios else None)
    nn = {10000: '$10^4$', 100000: '$10^5$', 1000000: '$10^6$'}[n]
    famlab = 'res.\\ alloc.' if fam == 'knapsack' else 'few rows'
    def c(meth): return col[meth][1] if col[meth][0] == len(L) else (f"{col[meth][1]} ({col[meth][0]}/{len(L)})" if col[meth][0] else '--')
    rows.append(f"{famlab} & {m} & {nn} & {c('blf_stall')} & {c('blf_dual')} & {c('highs_dual')} & {c('highs_dual_np')} & {c('highs_ipm')} & {c('highs_ipm_np')} & {med(gr) if gr else ''} & {f'{W}/{T}/{Lo}' if W+T+Lo else '--'}\\\\")
tex = [r'\begin{table}[ht]\centering\tiny\setlength{\tabcolsep}{1.6pt}',
       (r'\caption{\textbf{[BLF columns and W/T/L provisional, to be updated: runs before the Phase~I scaling fix; $n=10^6$ pending.]} ' if PROVISIONAL else r'\caption{')+r'Structured families (5 seeds each): median wall seconds of correct runs (one thread). BLF: Block LP-Feasible ($K=2m$, Phase I by the method itself), stall rule and dual pricing; HiGHS 1.12 dual simplex and IPM (with crossover), with presolve on and off (np); solver time with the model already passed. Greedy: exact ratio rule for $m=1$. W/T/L: BLF (stall) faster than / within 10\% of / slower than the fastest correct HiGHS variant on the same instance (a run that was not correct counts as a loss); counts in parentheses are correct runs when fewer than 5.}\label{tab:structured}',
       r'\begin{tabular}{@{}lrrrrrrrrrr@{}}', r'\toprule',
       r'Fam. & $m$ & $n$ & BLF & Dual & HiGHS ds & ds np & IPM & IPM np & Greedy & W/T/L\\', r'\midrule'] + rows + [r'\bottomrule', r'\end{tabular}', r'\end{table}']
open(os.path.join(OUT, 'tab_structured_full.tex'), 'w').write('\n'.join(tex)+'\n')
json.dump({f'{a}_{b}_{c}': v for (a, b, c), v in summary.items()}, open(os.path.join(OUT, 'structured_summary.json'), 'w'), indent=1)
print('\n'.join(rows))

# compact table for the main paper: BLF, best HiGHS setting per instance, greedy (m=1), W/T/L
crow = []
for k in sorted(cfg, key=lambda k: (k[0] != 'knapsack', k[1], k[2])):
    fam, m, n = k; L = cfg[k]
    bl = [v['blf_stall']['wall_s'] for i, v, ref in L if 'blf_stall' in v and ok(v['blf_stall'], ref)]
    hb = [min(v[h]['wall_s'] for h in H if h in v and ok(v[h], ref)) for i, v, ref in L if any(h in v and ok(v[h], ref) for h in H)]
    gr = [greedy[i]['wall_s_min3'] for i, v, ref in L if i in greedy]
    s = summary[k]; nn = {10000: '$10^4$', 100000: '$10^5$', 1000000: '$10^6$'}[n]
    famlab = 'resource allocation' if fam == 'knapsack' else 'few rows'
    crow.append(f"{famlab} & {m} & {nn} & {med(bl)} & {med(hb)} & {med(gr) if gr else '--'} & {s['W']}/{s['T']}/{s['L']}\\\\")
ctex = [r'\begin{table}[t]\centering\footnotesize\setlength{\tabcolsep}{4pt}',
        r'\caption{Structured families, 5 instances per row: median wall seconds of LP-Feasible with blocks ($K=2m$), of the fastest correct HiGHS setting per instance (dual or primal simplex, or interior point with crossover, each with and without presolve), and of the exact ratio rule for $m=1$. W/T/L: LP-Feasible faster than / within 10\% of / slower than that HiGHS time. Full results in Supplement Table~S15.}\label{tab:structuredmain}',
        r'\begin{tabular}{@{}lrrrrrr@{}}', r'\toprule', r'Family & $m$ & $n$ & LP-Feasible & best HiGHS & ratio rule & W/T/L\\', r'\midrule'] + crow + [r'\bottomrule', r'\end{tabular}', r'\end{table}']
open(os.path.join(OUT, 'tab_structured_main.tex'), 'w').write('\n'.join(ctex)+'\n')
print('\n'.join(crow))
