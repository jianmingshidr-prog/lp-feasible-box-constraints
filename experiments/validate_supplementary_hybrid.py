#!/usr/bin/env python3
"""Validate diagnostic replay vectors, actual counters and set-size traces."""
from pathlib import Path
import collections,hashlib,json
import benchmark as B
import numpy as np
P=Path(__file__).resolve().parent
meta=json.loads((P/'supplementary_hybrid_metadata.json').read_text())
records=json.loads((P/'supplementary_hybrid.json').read_text())
manifest=json.loads((P/'instance_manifest.json').read_text())
assert hashlib.sha256((P/'benchmark.py').read_bytes()).hexdigest()==meta['frozen_benchmark_sha256']
assert hashlib.sha256((P/'results_full.json').read_bytes()).hexdigest()==meta['original_results_sha256']
assert hashlib.sha256((P/'supplementary_hybrid.py').read_bytes()).hexdigest()==meta['supplementary_driver_sha256']
keys=[(r['family'],r['m'],r['n'],r['seed']) for r in records]
expected={(r['family'],r['m'],r['n'],r['seed']) for r in manifest}
assert len(records)==60 and len(set(keys))==60 and set(keys)==expected
errors=[];closed_form=[];all_guard_counts=collections.Counter()
for r in records:
    z=np.load(P/'instances'/(r['instance_id']+'.npz'));A,b,c,l,u=(z[k] for k in ('A','b','c','l','u'))
    sv=np.linalg.svd(A,compute_uv=False);tol=max(A.shape)*np.finfo(float).eps*sv[0]
    assert r['coefficient_rank']==int(np.sum(sv>tol))
    assert r['constraint_nullity']==r['n']-r['coefficient_rank']
    for name in ('reference_solution','hybrid_solution'):
        point=r[name]
        if point is None:
            assert name=='hybrid_solution' and r['status']!='completed' and not r['hybrid_point_feasible']
            continue
        x=np.asarray(point['x']);assert x.shape==(r['n'],) and np.all(np.isfinite(x))
        objective=float(c@x);eq=float(np.max(abs(A@x-b))/(1+np.max(abs(b))))
        bv=float(max(0,np.max(l-x),np.max(x-u)))
        assert abs(objective-point['objective'])<=1e-12*(1+abs(objective))
        assert abs(eq-point['scaled_equality_residual'])<1e-12
        assert abs(bv-point['bound_violation'])<1e-12
        if name=='reference_solution' or r['hybrid_point_feasible']:assert eq<=1e-7 and bv<=1e-7
        if name=='hybrid_solution' and r['status']=='completed':
            gap=abs(objective-r['reference_solution']['objective'])/(1+abs(r['reference_solution']['objective']))
            assert gap<=1e-7 and r['hybrid_optimality_certified']
            errors.append(gap)
    assert r['algorithm3_iterations']==len(r['support_trace'])
    assert r['algorithm4_calls']==len(r['safeguard_trace'])
    assert r['master_solves_completed']==len(r['master_trace'])
    assert r['master_solves_attempted']>=r['master_solves_completed']
    assert r['initial_pool_size']+r['geometric_additions']+r['dual_additions']==r['current_pool_size']
    count=collections.Counter(g for e in r['support_trace'] for g in e['guards_triggered'])
    assert dict(count)==r['guard_activations'];all_guard_counts.update(count)
    prev=None
    for e in r['master_trace']:
        assert e['scaled_equality_residual']<=1e-7 and e['bound_violation']<=1e-7
        assert 0<e['positive_weight_support_size']<=e['cumulative_pool_size']
        if prev is not None:
            assert e['cumulative_pool_size']>=prev['cumulative_pool_size']
            assert e['objective']>=prev['objective']-1e-8*(1+abs(prev['objective']))
        prev=e
    if r['family']=='designed_degenerate':
        C=c.reshape(-1,4);opt=float(np.sum(C[:,0]+C[:,2]+np.maximum(C[:,1],C[:,3])))
        for name in ('reference_solution','hybrid_solution'):
            if name=='hybrid_solution' and r['status']!='completed':continue
            err=abs(r[name]['objective']-opt)/(1+abs(opt));assert err<=1e-7
            closed_form.append(err)
report={'instances':60,'original_timing_records_unchanged':True,'frozen_source_unchanged':True,
        'all_reference_vectors_validated':True,'all_incumbent_vectors_and_roles_validated':True,
        'iteration_safeguard_and_working_set_counts_validated':True,
        'status_counts':dict(collections.Counter(r['status'] for r in records)),
        'feasible_terminal_points':sum(r['hybrid_point_feasible'] for r in records),
        'max_completed_relative_objective_error':max(errors) if errors else None,
        'total_algorithm4_calls':sum(r['algorithm4_calls'] for r in records),
        'guard_activation_totals':dict(all_guard_counts),
        'closed_form_checks':len(closed_form),'max_closed_form_relative_error':max(closed_form)}
(P/'supplementary_hybrid_validation.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
