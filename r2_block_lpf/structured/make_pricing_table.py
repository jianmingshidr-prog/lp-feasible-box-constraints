"""Table for study A (paired pricing-rule test on held-out seeds)."""
import json, collections, statistics as st, os
HERE = os.path.dirname(os.path.abspath(__file__))
R = [json.loads(l) for l in open(os.path.join(HERE, 'studyA_test.jsonl'))]
g = collections.defaultdict(dict)
for r in R: g[(r['iid'], r['kmul'])][r['pricing']] = r
rows = []; out = {}
for other, lab in (('stall', 'stall rule'), ('geometric', 'geometric (Alg.~1)')):
    for km, klab in ((2.0, '$2m$'), (0.5, '$m/2$')):
        for fam, flab in (('other', 'FHYZ, dense, scaled'), ('degen_block', 'degenerate')):
            q = []; it = []; W = T = L = 0
            for (i, k), v in g.items():
                if k != km or (fam == 'degen_block') != i.startswith('degen'): continue
                a, d = v[other], v['dual']
                x = a['wall_s']/d['wall_s']; q.append(x); it.append(a['outer_iterations']/d['outer_iterations'])
                W += x < .9; T += .9 <= x <= 1.1; L += x > 1.1
            gm = st.geometric_mean(q)
            out[f'{other}_{km}_{fam}'] = dict(n=len(q), W=W, T=T, L=L, gm=gm, med_it=st.median(it))
            rows.append(f"{lab} & {klab} & {flab} & {len(q)} & {W}/{T}/{L} & {gm:.2f} & {st.median(it):.2f}\\\\")
tex = [r'\begin{table}[ht]\centering\small',
       r'\caption{Paired comparison with dual pricing (same code, $K$ and instances; seeds 2--5, $n\in\{250,500,1000\}$, both ratios; one run at a time on an idle machine). W/T/L: time ratio $<0.9$ / in $[0.9,1.1]$ / $>1.1$; GM: geometric mean of the time ratio; It.: median ratio of outer iterations. All 576 runs were solved.}\label{tab:pricing}',
       r'\begin{tabular}{@{}lllrrrr@{}}', r'\toprule', r'Rule & $K$ & Families & Pairs & W/T/L & GM & It.\\', r'\midrule'] + rows + [r'\bottomrule', r'\end{tabular}', r'\end{table}']
open(os.path.join(HERE, '..', 'paper', 'tab_pricing.tex'), 'w').write('\n'.join(tex)+'\n')
json.dump(out, open(os.path.join(HERE, 'pricing_summary.json'), 'w'), indent=1)
print('\n'.join(rows))
