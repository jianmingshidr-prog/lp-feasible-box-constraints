#!/usr/bin/env python3
"""Validate saved conditioning results and generate compact publication tables.

Never executes a solver or rewrites source records. Independent references
are exact primal/dual certificates for the saved binary64 arrays.
"""
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import conditioning_study as C

HERE=C.HERE
METHODS=C.METHODS
LABELS={'guarded_hybrid':'Guarded hybrid','pure_dual':'Pure dual','lp_newton':'LP-Newton'}


def main():
    manifest=json.loads((HERE/'instance_manifest.json').read_text())
    metadata=json.loads((HERE/'run_metadata.json').read_text())
    assert metadata['conditioning_script_sha256']==C.sha(HERE/'conditioning_study.py')
    assert metadata['driver_sha256']==C.sha(C.EXP/'matched_v2/matched_driver.py')
    assert metadata['protocol_sha256']==C.sha(HERE/'protocol.json')
    assert metadata['manifest_sha256']==C.sha(HERE/'instance_manifest.json')
    records=[]; rows=[]; certificates=0
    for case in manifest:
        assert C.sha(HERE/case['input'])==case['input_sha256']
        assert C.sha(HERE/case['certificate'])==case['certificate_sha256']
        arrays=C.np.load(HERE/case['input']);data=tuple(arrays[k] for k in ('A','b','c','l','u'))
        cert=json.loads((HERE/case['certificate']).read_text());C.verify_certificate(data,cert);certificates+=1
        for method in METHODS:
            path=HERE/'records'/(case['case_id']+'__'+method+'.json')
            r=json.loads(path.read_text());assert r['case_id']==case['case_id'] and r['method']==method
            assert r['wall_limit_s']==C.LIMIT
            p=r.get('terminal_point');x=None if p is None else p.get('x')
            checked=C.assess(x,data,cert)
            assert checked==r['independent_check'],case['case_id']+'/'+method
            assert r['reference_objective']==cert['optimal_value']
            declared=r['solver_status']=='completed'
            bad=declared and not checked['independently_accurate']
            assert r['solver_declared_completion_but_independent_failure']==bad
            if method=='pure_dual':
                assert r['metrics']['geometry_calls']==0
                assert r['hybrid_state']['geometric_additions']==0
            records.append(r)
            rows.append({'case_id':case['case_id'],'family':case['family'],'exponent':case['exponent'],
                         'm':case['m'],'n':case['n'],'exact_rank':case['exact_row_rank'],
                         'numeric_rank':case['numeric_row_rank'],'row_condition_number':case['row_condition_number'],
                         'method':method,'solver_status':r['solver_status'],'standard_status':r['status'],
                         'independent_success':declared and checked['independently_accurate'],
                         'normal_return_fails_independent_checks':bad,
                         'standard_acceptance_misses_independent_failure':r['status']=='completed' and not checked['independently_accurate'],
                         'independent_optimum':cert['optimal_value'],
                         'returned_objective':None if p is None else p.get('objective'),
                         'independent_relative_objective_error':checked.get('independent_relative_objective_error'),
                         'raw_global_equality_residual':checked.get('original_scaled_equality_residual_exactly_evaluated'),
                         'max_row_norm_scaled_equality_residual':checked.get('max_row_norm_scaled_residual'),
                         'max_canonical_scaled_equality_residual':checked.get('max_canonical_scaled_equality_residual'),
                         'bound_violation':checked.get('bound_violation_exactly_evaluated'),
                         'wall_seconds_diagnostic_only':r['wall_s'],
                         'guard_events':json.dumps((r.get('hybrid_state') or {}).get('guard_activations',{}),sort_keys=True)})
    assert len(records)==len(rows)==135 and certificates==45
    C.atomic(HERE/'results.json',records)
    with (HERE/'per_instance.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    summaries=[]; groups={}
    for family,exponent in [('canonical',None)]+[('near',k) for k in C.NEAR_POWERS]+[('scale',e) for e in C.SCALE_POWERS]+[('redundant',None)]:
        subset=[r for r in rows if r['family']==family and r['exponent']==exponent]
        conditions=[r['row_condition_number'] for r in subset if r['row_condition_number'] is not None]
        entry={'family':family,'exponent':exponent,'cases_per_method':3,
               'condition_number_min':min(conditions) if conditions else None,
               'condition_number_max':max(conditions) if conditions else None,'methods':{}}
        for method in METHODS:
            rs=[r for r in subset if r['method']==method]
            assert len(rs)==3
            entry['methods'][method]={
                'independent_success':sum(r['independent_success'] for r in rs),
                'solver_completed':sum(r['solver_status']=='completed' for r in rs),
                'standard_accepted':sum(r['standard_status']=='completed' for r in rs),
                'normal_returns_failing_independent_checks':sum(r['normal_return_fails_independent_checks'] for r in rs),
                'standard_acceptance_misses_independent_failure':sum(r['standard_acceptance_misses_independent_failure'] for r in rs),
                'solver_statuses':dict(Counter(r['solver_status'] for r in rs)),
                'max_independent_relative_objective_error':max([r['independent_relative_objective_error'] for r in rs if r['independent_relative_objective_error'] is not None],default=None),
                'max_canonical_scaled_equality_residual':max([r['max_canonical_scaled_equality_residual'] for r in rs if r['max_canonical_scaled_equality_residual'] is not None],default=None)}
        summaries.append(entry)
    overall={}
    for method in METHODS:
        rs=[r for r in rows if r['method']==method]
        guard_counts=Counter()
        for r in records:
            if r['method']==method:guard_counts.update((r.get('hybrid_state') or {}).get('guard_activations',{}))
        overall[method]={
            'instances':45,'solver_statuses':dict(Counter(r['solver_status'] for r in rs)),
            'standard_statuses':dict(Counter(r['standard_status'] for r in rs)),
            'independent_successes':sum(r['independent_success'] for r in rs),
            'normal_returns_failing_independent_checks':sum(r['normal_return_fails_independent_checks'] for r in rs),
            'standard_acceptance_misses_independent_failure':sum(r['standard_acceptance_misses_independent_failure'] for r in rs),
            'guard_events':dict(guard_counts)}
    summary={'cases':45,'records':135,'overall':overall,'by_transformation':summaries,
             'definitions':{'independent_success':'Normal solver completion and all independent objective/canonical equality/bound checks <=1e-7.',
                            'solver_completed':'The algorithm returned normally before independent postchecks.',
                            'standard_accepted':'Matched-driver checks use the known exact optimum but the original globally scaled equality residual.',
                            'normal_returns_failing_independent_checks':'Normal algorithm return, but independent objective, canonical equality or bounds fail.',
                            'standard_acceptance_misses_independent_failure':'A point accepted by the matched-driver standard postchecks fails at least one exact independently evaluated objective, canonical equality or bound check.',
                            'diagnostic_wall_seconds':'Recorded for provenance only; not used for comparative timing conclusions.'}}
    C.atomic(HERE/'summary.json',summary)
    table=[r'\begin{table}[t]',r'\centering',r'\caption{Independent conditioning diagnostics. Each row contains three dimensions ($n=4,16,40$). Entries are $a\,(u)$ out of three runs: $a$ normal returns passing all independent checks, and $u$ normal returns failing at least one independent check. Other outcomes are failures or time limits.}',r'\label{tab:conditioning}',r'\begin{tabular}{llrrr}',r'\toprule',r'Transformation & Parameter & Guarded & Dual & Newton\\',r'\midrule']
    for g in summaries:
        name={'canonical':'Canonical','near':'Near-dependent','scale':'Row-scaled','redundant':'Redundant'}[g['family']]
        parameter='--' if g['exponent'] is None else ('$k='+str(g['exponent'])+'$' if g['family']=='near' else '$e='+str(g['exponent'])+'$')
        values=[f"{g['methods'][m]['independent_success']} ({g['methods'][m]['normal_returns_failing_independent_checks']})" for m in METHODS]
        table.append(' & '.join([name,parameter]+values)+r'\\')
    table += [r'\bottomrule',r'\end{tabular}',r'\end{table}']
    (HERE/'manuscript_table.tex').write_text('\n'.join(table)+'\n')
    narrative=['CONTROLLED CONDITIONING STUDY: SAVED RESULTS','',
        '45 exact-certificate inputs, three methods, 135 runs. The 10-second limit is diagnostic; elapsed times are not used for speed claims.',
        'No additional row preprocessing or known recovery transformation was applied to raw inputs; solver-internal processing was unchanged. Canonical controls are separate equivalent formulations, not automatic repairs.',
        'All optimum references and primal/dual identities were checked as exact Fractions of the actual binary64 arrays.',
        'Independent successful completion requires a normal return plus objective, canonical-coordinate equality, and box errors at most 1e-7.','']
    for m in METHODS:
        a=overall[m]
        narrative += [LABELS[m]+': '+str(a['independent_successes'])+'/45 independent successes; solver statuses '+str(a['solver_statuses'])+'; normal returns failing independent checks '+str(a['normal_returns_failing_independent_checks'])+'.',
                      'Standard-check acceptances failing an independent check: '+str(a['standard_acceptance_misses_independent_failure'])+'. Guard events: '+str(a['guard_events'])+'.']
    narrative += ['','The family is deliberately structured and small. It establishes sensitivity to equivalent row representations and makes false numerical accuracy detectable; it does not certify general numerical robustness or application-scale performance.','']
    (HERE/'results_summary.txt').write_text('\n'.join(narrative))
    C.atomic(HERE/'validation.json',{'validation':'PASS','cases':45,'method_case_records':135,
       'exact_primal_dual_certificates_verified':certificates,'actual_binary64_certification':True,
       'all_saved_point_checks_recomputed':True,'all_input_and_certificate_hashes_match':True,
       'pure_dual_geometry_calls_zero':True,'driver_sha256':metadata['driver_sha256'],
       'conditioning_script_sha256':metadata['conditioning_script_sha256'],
       'summary_sha256':C.sha(HERE/'summary.json'),'new_solver_runs_during_validation':False})
    print(json.dumps(summary['overall'],indent=2))


if __name__=='__main__':main()
