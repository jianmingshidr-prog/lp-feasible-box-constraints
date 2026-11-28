from pathlib import Path
import sys,json,statistics,csv
root=Path(__file__).resolve().parent
records=json.loads((root/'results_full.json').read_text())
groups=sorted(set((r['family'],r['m'],r['n']) for r in records))
summary=[]
for family,m,n in groups:
    row={'family':family,'m':m,'n':n}
    for name in ['hybrid','lp_newton','highs_ds']:
        rs=[r for r in records if (r['family'],r['m'],r['n'],r['method'])==(family,m,n,name)]
        ok=[r for r in rs if r['status']=='ok']
        row[name+'_success']=len(ok); row[name+'_trials']=len(rs)
        row[name+'_failures']=[{'seed':r['seed'],'status':r['status'],'error':r.get('error',''),'wall_s':r.get('wall_s')} for r in rs if r['status']!='ok']
        if ok:
            row[name+'_cpu_mean']=statistics.mean(r['cpu_s'] for r in ok)
            row[name+'_cpu_sd']=statistics.stdev(r['cpu_s'] for r in ok) if len(ok)>1 else None
            row[name+'_cpu_median']=statistics.median(r['cpu_s'] for r in ok)
            row[name+'_max_error']=max(r['relative_objective_error'] for r in ok)
            row[name+'_max_residual']=max(r['scaled_equality_residual'] for r in ok)
            row[name+'_mean_iterations']=statistics.mean(r['iterations'] for r in ok)
            if name=='hybrid':
                for key in ['geometric_additions','dual_additions','zero_gain_additions','pool_size','initialization_cpu_s']:
                    row[key+'_mean']=statistics.mean(r.get(key,0) for r in ok)
    summary.append(row)
(root/'summary.json').write_text(json.dumps(summary,indent=2))
cols=list(dict.fromkeys(k for r in summary for k in r))
with (root/'summary.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=cols);w.writeheader();w.writerows(summary)
lines=[r'\begin{table}[htbp]',r'\centering',r'\caption{Completed runs and median CPU seconds among completed runs. Every prototype run has a 60-second wall limit; a dash means no run completed.}',r'\label{tab:new-benchmarks}',r'\small',r'\begin{tabular}{llrrrrr}',r'\toprule',r'Family & $(m,n)$ & F done & F seconds & N done & N seconds & H seconds \\',r'\midrule']
for row in summary:
    names={'fhyz2009':'FHYZ','dense_feasible':'Signed','degenerate':'Repeated','designed_degenerate':'Degenerate'}
    cells=[names[row['family']],f"$({row['m']},{row['n']})$",f"{row['hybrid_success']}/{row['hybrid_trials']}"]
    for name in ['hybrid','lp_newton','highs_ds']:
        if name=='lp_newton': cells.append(f"{row[name+'_success']}/{row[name+'_trials']}")
        cells.append('---' if row[name+'_success']==0 else f"{row[name+'_cpu_median']:.4f}")
    lines.append(' & '.join(cells)+r' \\')
lines.extend([r'\bottomrule',r'\end{tabular}',r'\end{table}'])
(root/'timing_table.tex').write_text('\n'.join(lines)+'\n')
if (root/'hardware.json').exists():
    env=json.loads((root/'environment.json').read_text()); env.update(json.loads((root/'hardware.json').read_text()))
    (root/'environment.json').write_text(json.dumps(env,indent=2))
print(json.dumps(summary,indent=2))
