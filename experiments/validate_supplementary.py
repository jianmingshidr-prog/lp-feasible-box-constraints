#!/usr/bin/env python3
"""Validate both supplementary diagnostic series without changing timed data."""
from pathlib import Path
import collections,hashlib,json,runpy
from fractions import Fraction
import benchmark as B
np=B.np
P=Path(__file__).resolve().parent
runpy.run_path(str(P/'validate_supplementary_hybrid.py'),run_name='__main__')
hybrid=json.loads((P/'supplementary_hybrid.json').read_text())
hreport=json.loads((P/'supplementary_hybrid_validation.json').read_text())
newton=json.loads((P/'supplementary_newton.json').read_text())
nmeta=json.loads((P/'supplementary_newton_metadata.json').read_text())
manifest=json.loads((P/'instance_manifest.json').read_text())
key=lambda row:tuple(row[k] for k in ('family','m','n','seed'))
expected={key(row) for row in manifest}
assert len(newton)==60 and len({key(row) for row in newton})==60 and {key(row) for row in newton}==expected
assert hashlib.sha256((P/'benchmark.py').read_bytes()).hexdigest()==nmeta['benchmark_sha256']
assert hashlib.sha256((P/'replay_newton.py').read_bytes()).hexdigest()==nmeta['driver_sha256']
refs={key(r):r['reference_solution']['objective'] for r in hybrid}
errors=[];closed=[];available=0;feasible=0
for r in newton:
    f=P/r['input_file'];assert hashlib.sha256(f.read_bytes()).hexdigest()==r['input_sha256']
    a=np.load(f);A,b,c,l,u=(a[k] for k in ('A','b','c','l','u'))
    assert len(r['projection_history'])==r['completed_projections']
    assert r['newton_iterations_started']>=r['completed_projections']
    if r['status']=='ok':
        assert r['counters']['iterations']==r['newton_iterations_started']==r['completed_projections']
        for counter in ('wolfe_major','wolfe_minor','oracle_calls'):
            assert r['counters'][counter]==sum(t[counter] for t in r['projection_history'])
    sizes=[t['support_size'] for t in r['projection_history']]
    if sizes:
        assert min(sizes)>0
        assert r['projection_support_min']==min(sizes) and r['projection_support_max']==max(sizes) and r['projection_support_final']==sizes[-1]
    if r['x'] is None:
        assert r['status']!='ok';continue
    available+=1;x=np.asarray(r['x']);assert x.shape==(r['n'],) and np.all(np.isfinite(x))
    objective=float(c@x);eq=float(np.max(abs(A@x-b))/(1+np.max(abs(b))))
    bv=float(max(0,np.max(l-x),np.max(x-u)))
    gap=float(abs(objective-refs[key(r)])/(1+abs(refs[key(r)])))
    assert abs(objective-r['objective'])<=1e-12*(1+abs(objective))
    assert abs(eq-r['scaled_equality_residual'])<=1e-12 and abs(bv-r['bound_violation'])<=1e-12
    assert bv<=1e-7
    if eq<=1e-7:feasible+=1
    if r['status']=='ok':
        assert max(gap,eq,bv)<=1e-7 and r['passes_accuracy_checks'];errors.append(gap)
        assert r['point_role']=='returned_solution'
    else:assert r['point_role']!='returned_solution'
    if r['projection_history']:
        assert abs(r['projection_history'][-1]['objective']-objective)<=1e-12*(1+abs(objective))
    if r['family']=='designed_degenerate' and r['status']=='ok':
        C=c.reshape(-1,4);opt=float(np.sum(C[:,0]+C[:,2]+np.maximum(C[:,1],C[:,3])))
        err=abs(objective-opt)/(1+abs(opt));assert err<=1e-7;closed.append(err)
shard_report=None
if (P/'supplementary_hybrid_shard_metadata.json').exists():
    shard_meta=json.loads((P/'supplementary_hybrid_shard_metadata.json').read_text())
    assert hashlib.sha256((P/'replay_hybrid_m100_shard.py').read_bytes()).hexdigest()==shard_meta['shard_driver_sha256']
    assert hashlib.sha256((P/'supplementary_hybrid.py').read_bytes()).hexdigest()==shard_meta['guarded_solver_sha256']
    assert hashlib.sha256((P/'results_full.json').read_bytes()).hexdigest()==shard_meta['original_results_sha256']
    selected=[];alternates=[]
    for f in (P/'supplementary_hybrid_m100_shard').glob('*.json'):
        if f.name.endswith('.partial.json'):continue
        main=P/'supplementary_hybrid'/f.name
        assert main.exists()
        if f.read_bytes()==main.read_bytes():selected.append(f.stem)
        else:alternates.append(f.stem)
    shard_report={'selected_parallel_records':selected,'alternate_attempts_preserved':alternates,'source_hashes_verified':True,'comparative_timing_use':False}
stress=json.loads((P/'stress_independent_validation.json').read_text())
for field,name in [('this_script_sha256','stress_independent_check.py'),('saved_smoke_sha256','supplementary_hybrid_smoke.json'),('guarded_driver_sha256','supplementary_hybrid.py'),('frozen_benchmark_sha256','benchmark.py')]:
    assert hashlib.sha256((P/name).read_bytes()).hexdigest()==stress['source_hashes'][field]
raw=stress['generated_binary64_input'];F=Fraction
AA=[[F(x) for x in row] for row in raw['A']];bb=[F(x) for x in raw['b']];cc=[F(x) for x in raw['c']]
exact=stress['exact_rational_audit_of_generated_binary64_input'];xx=[F(x) for x in exact['optimal_x_rational']]
assert all(F(0)<=x<=F(1) for x in xx)
assert all(sum(a*x for a,x in zip(row,xx))==rhs for row,rhs in zip(AA,bb))
opt=sum(a*x for a,x in zip(cc,xx));assert opt==F(exact['optimal_value_rational'])
d=[AA[1][j]-AA[0][j] for j in range(4)]
assert d[0]==0 and d[1]>0
upper=cc[0]*bb[0]+(cc[1]-cc[0])*(bb[1]-bb[0])/d[1]
coef2=cc[2]-cc[0]-(cc[1]-cc[0])*d[2]/d[1]
coef3=cc[3]-cc[0]-(cc[1]-cc[0])*d[3]/d[1]
assert upper==opt and coef2<0 and coef3<0
bad=stress['original_saved_guarded_stress_result']
assert bad['passes_saved_standard_checks'] and not bad['passes_independent_objective_check']
assert abs(bad['objective']-float(opt))/(1+abs(float(opt)))>1e-7
for name in ('guarded_result_checked_against_original_input','direct_result_checked_against_original_input'):
    row=stress['preconditioned_variant'][name]
    assert abs(row['objective']-float(opt))/(1+abs(float(opt)))<=1e-7
    assert row['normalized_second_equation_residual']<=1e-7
report={'instances_in_each_series':60,'hybrid_and_reference':hreport,
        'newton':{'status_counts':dict(collections.Counter(r['status'] for r in newton)),
                  'saved_vectors':available,'vectors_satisfying_scaled_equalities':feasible,
                  'all_saved_vectors_satisfy_box_bounds':True,'successful_outputs_pass_accuracy_checks':True,
                  'projection_supports_and_counters_validated':True,
                  'max_successful_relative_objective_error':max(errors) if errors else None,
                  'independent_closed_form_checks':len(closed),
                  'max_closed_form_relative_error':max(closed) if closed else None},
        'parallel_shard':shard_report,
        'independent_stress_audit':{'exact_binary64_optimum_verified_rationally':str(opt),'original_near_dependent_stress_independently_accurate':False,'shared_reference_agreement_is_not_independent_accuracy':True,'original_relative_objective_error':bad['independent_relative_objective_error'],'separate_preconditioned_variant_recovers_optimum':True},
        'interpretation':'These are separately executed diagnostic replays. Guarded hybrid trajectories may differ from the frozen timed solver. No replay elapsed times replace the original timing comparisons.'}
(P/'supplementary_validation_report.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
