from pathlib import Path
import sys,json,hashlib
root=Path(__file__).resolve().parent
if (root/'.deps').exists(): sys.path.insert(0,str(root/'.deps'))
import benchmark as B
import numpy as np
records=json.loads((root/'results_full.json').read_text())
history=json.loads((root/'histories_full.json').read_text())
env=json.loads((root/'environment.json').read_text())
assert len(records)==180,len(records)
groups=[('fhyz2009',10,200),('fhyz2009',50,350),('fhyz2009',100,500),('dense_feasible',10,40),('dense_feasible',20,80),('dense_feasible',30,120),('designed_degenerate',10,40),('designed_degenerate',20,80),('designed_degenerate',30,120)]
expected_instances={(f,m,n,20261128+i) for f,m,n in groups for i in range(10 if f=='fhyz2009' else 5)}
keys=[(r['family'],r['m'],r['n'],r['seed'],r['method']) for r in records]
assert len(set(keys))==180
assert set(keys)=={(*key,method) for key in expected_instances for method in ('hybrid','lp_newton','highs_ds')}
assert len(expected_instances)==60
if (root/'pre_interruption_results.json').exists():
    preserved=json.loads((root/'pre_interruption_results.json').read_text())
    assert records[:len(preserved)]==preserved
assert env['source_sha256']==hashlib.sha256((root/'benchmark.py').read_bytes()).hexdigest()
for method in ['hybrid','lp_newton','highs_ds']:
    assert len([r for r in records if r['method']==method])==60
    for r in records:
        if r['method']!=method or r['status']!='ok':continue
        for key in ['relative_objective_error','scaled_equality_residual','bound_violation']:
            assert np.isfinite(r[key]) and r[key]<=1e-7,(r,key)
        if method=='hybrid':
            assert r['max_iterate_residual']<=1e-7 and r['max_iterate_bound_violation']<=1e-7
for key,h in history.items():
    if key.endswith('_hybrid'):
        for step in h:
            assert step['gain']>=-1e-8*(1+abs(step['objective'])),(key,step)
manifest=[]
for family,m,n,seed in sorted(set((r['family'],r['m'],r['n'],r['seed']) for r in records)):
    name=f'{family}_m{m}_n{n}_s{seed}.npz'
    saved=np.load(root/'instances'/name)
    generated=B.generate(family,m,n,seed)
    assert all(np.array_equal(saved[k],v) for k,v in zip(('A','b','c','l','u'),generated))
    manifest.append({'family':family,'m':m,'n':n,'seed':seed,'file':'instances/'+name,'sha256':hashlib.sha256((root/'instances'/name).read_bytes()).hexdigest()})
(root/'instance_manifest.json').write_text(json.dumps(manifest,indent=2))
checks=[]
for r in records:
    if r['family']!='designed_degenerate' or r['status']!='ok':continue
    tag=f"{r['family']}_m{r['m']}_n{r['n']}_s{r['seed']}"
    data=np.load(root/'instances'/(tag+'.npz'))
    C=data['c'].reshape(-1,4)
    exact=float(np.sum(C[:,0]+C[:,2]+np.maximum(C[:,1],C[:,3])))
    error=abs(r['objective']-exact)/(1+abs(exact))
    assert error<=1e-7,(r,error)
    checks.append({'instance':tag,'method':r['method'],'closed_form_optimum':exact,'reported_objective':r['objective'],'relative_error':error})
output={'total_records':len(records),'instances':60,'source_hash_verified':True,'all_expected_unique_keys_verified':True,'all_saved_inputs_match_generators':True,'independent_closed_form_checks':checks,
        'max_closed_form_relative_error':max(r['relative_error'] for r in checks),'all_successful_runs_pass_1e_minus_7_checks':True,
        'available_hybrid_histories_have_nondecreasing_objectives_to_1e_minus_8':True,'history_files_available_for':len(history),'history_limitation_documented_in':'interruption.json',
        'status_counts':{method:{status:sum(r['method']==method and r['status']==status for r in records) for status in sorted(set(r['status'] for r in records))} for method in ['hybrid','lp_newton','highs_ds']}}
(root/'validation_report.json').write_text(json.dumps(output,indent=2))
print(json.dumps({k:v for k,v in output.items() if k!='independent_closed_form_checks'},indent=2))
