#!/usr/bin/env python3
"""Validate saved matched runs and summarize completed/failed outcomes.

No solver is run. All time summaries explicitly identify their conditioning
set. Paired H/D ratios use common successes; repeat ranges are descriptive,
not confidence intervals. The complete 225-record study is required unless
--allow-partial is explicitly supplied for progress inspection.
"""
from pathlib import Path
from collections import Counter,defaultdict
import argparse
import csv
import hashlib
import json
import math
import statistics
import sys

HERE=Path(__file__).resolve().parent
EXP=HERE.parent
sys.path.insert(0,str(HERE))
import matched_driver as M
np=M.np
METHODS=M.METHODS
FAMILY_ORDER={'fhyz2009':0,'dense_feasible':1,'designed_degenerate':2}


def require(condition,message):
    if not condition: raise ValueError(message)


def median(values):
    values=list(values)
    return float(statistics.median(values)) if values else None


def span(values):
    values=list(values)
    return {'count':len(values),'min':float(min(values)) if values else None,
            'median':median(values),'max':float(max(values)) if values else None}


def groupkey(r): return tuple(r[k] for k in ('family','m','n'))
def casekey(r): return tuple(r[k] for k in ('family','m','n','seed'))
def group_order(k): return (FAMILY_ORDER[k[0]],k[1],k[2])
def relclose(a,b,tol=2e-12): return abs(a-b)<=tol*(1+abs(b))


def dump_csv(name,rows):
    if not rows: return
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with (HERE/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)


def validate_record(r,job,data,protocol_hash,source_hashes):
    label=job['run_id']
    require(r['run_id']==label,'Run identifier differs')
    require(all(r[k]==job[k] for k in ('method','stage','trial','instance_id','family','m','n','seed','order_position','method_order')),'Schedule mismatch '+label)
    require(r['input_sha256']==job['sha256'],'Input hash differs '+label)
    require(r['protocol_sha256']==protocol_hash and r['source_sha256']==source_hashes,'Provenance differs '+label)
    require(r['wall_limit_s']==job['limit_s'],'Budget differs '+label)
    require(r['wall_s']>=0 and r['cpu_s']>=0,'Negative measured time '+label)
    require(r['successful']==(r['status']=='completed'),'Success/status mismatch '+label)
    require(r['solver_status'] in ('completed','time_limit','numerical_failure'),'Unknown solver status '+label)
    require(r['status'] in ('completed','accuracy_failure','time_limit','numerical_failure'),'Unknown final status '+label)
    point=r['terminal_point'];A,b,c,l,u=data
    if point and point['all_finite']:
        x=np.asarray(point['x']);require(x.shape==(job['n'],) and np.all(np.isfinite(x)),'Invalid vector '+label)
        computed=M.point_record(x,data,r['reference_objective'])
        for field in ('objective','scaled_equality_residual','bound_violation','relative_reference_gap'):
            require(relclose(point[field],computed[field]),'Terminal metric differs '+label+'/'+field)
        feasible=max(computed['scaled_equality_residual'],computed['bound_violation'])<=M.ACCURACY_TOL
        accurate=feasible and computed['relative_reference_gap']<=M.ACCURACY_TOL
        require(r['passes_primal_checks']==feasible and r['passes_accuracy_checks']==accurate,'Acceptance mismatch '+label)
        if r['successful']:require(accurate and r['solver_status']=='completed','False success '+label)
    else:
        require(not r['successful'] and not r['passes_primal_checks'],'Missing/nonfinite successful point '+label)
    metrics=r['metrics']
    require(metrics['lp_calls_attempted']==len(r['lp_trace']),'LP attempt trace mismatch '+label)
    require(metrics['lp_calls_completed']==sum(t['completed'] for t in r['lp_trace']),'Completed LP mismatch '+label)
    require(metrics['box_oracle_calls']==sum(metrics['box_oracle_calls_by_context'].values()),'Oracle count mismatch '+label)
    require(metrics['box_oracle_calls_by_context'].get('other',0)==0,'Unclassified oracle '+label)
    require(metrics['completed_projections']==len(r['projection_trace']),'Projection count mismatch '+label)
    require(metrics['newton_iterations_started']==len(r['newton_target_trace']),'Newton count mismatch '+label)
    if r['method']!='lp_newton':
        s=r['hybrid_state']
        require(s is not None,'Missing hybrid state '+label)
        require(s['algorithm4_calls']==len(s['safeguard_trace']),'Safeguard count mismatch '+label)
        require(s['master_solves_completed']==len(s['master_trace']),'Master count mismatch '+label)
        require(s['master_solves_attempted']==max(0,metrics['lp_calls_attempted']-1),'Master attempt mismatch '+label)
        require(s['geometric_additions']+s['dual_additions']==(s['current_pool_size']-s['initial_pool_size']) if s['initial_pool_size'] is not None else True,'Pool/addition mismatch '+label)
        if r['method']=='pure_dual':
            require(metrics['geometry_calls']==0 and not s['support_trace'] and not s['guard_activations'],'Geometry executed in pure dual '+label)
            require(s['geometry_skipped_iterations']==s['algorithm3_iterations'],'Pure-dual outer count mismatch '+label)
            require(all(t['reason']=='geometry_disabled' for t in s['safeguard_trace']),'Incorrect pure-dual safeguard reason '+label)
        else:
            require(metrics['geometry_calls']==len(s['support_trace'])==s['algorithm3_iterations'],'Geometry count mismatch '+label)
        support=r['final_master_support']
        if support is not None:
            V=np.asarray(support['vertices']).T;w=np.asarray(support['weights'])
            require(V.shape==(job['n'],len(w)),'Support dimensions differ '+label)
            require(abs(w.sum()-1)<=1e-7 and np.min(w)>=0,'Invalid saved support weights '+label)
            require(np.max(abs(V@w-np.asarray(point['x'])))<=2e-7,'Master support does not reconstruct terminal vector '+label)
            require(support['pool_size']==s['last_solved_pool_size'],'Master support pool differs '+label)
            require(all(np.all((v==l)|(v==u)) for v in V.T),'Saved master support is not box vertices '+label)
    for t in r['projection_trace']:
        V=np.asarray(t['support_vertices']).T;w=np.asarray(t['support_weights']);x=np.asarray(t['x'])
        require(V.shape==(job['n'],len(w)) and len(w)==t['support_size'],'Projection dimensions differ '+label)
        require(abs(w.sum()-1)<=1e-7 and np.min(w)>=0,'Projection weights invalid '+label)
        require(np.max(abs(V@w-x))<=2e-7,'Projection support reconstruction failed '+label)
    if 'independent_analytic_check' in r:
        v=r['independent_analytic_check']
        blocks=c.reshape(-1,4);opt=float(np.sum(blocks[:,0]+blocks[:,2]+np.maximum(blocks[:,1],blocks[:,3])))
        require(relclose(v['optimum'],opt),'Analytic objective differs '+label)
        if point and point['all_finite']:
            err=abs(point['objective']-opt)/(1+abs(opt));require(relclose(v['relative_objective_error'],err),'Analytic gap differs '+label)
            require(v['passes']==(err<=M.ACCURACY_TOL and r['passes_primal_checks']),'Analytic status differs '+label)
        if r['successful']:require(v['passes'],'Successful result fails independent analytic check '+label)


def summarize(rows):
    primary=[r for r in rows if r['stage']=='primary'];groups=[];paired=[];flat=[]
    for r in rows:
        p=r['terminal_point'] or {};s=r['hybrid_state'] or {};m=r['metrics']
        flat.append({k:r[k] for k in ('run_id','stage','trial','family','m','n','seed','method','status','solver_status','wall_limit_s','wall_s','cpu_s')}|{
            'objective':p.get('objective'),'reference_objective':r['reference_objective'],
            'relative_reference_gap':p.get('relative_reference_gap'),'scaled_equality_residual':p.get('scaled_equality_residual'),
            'bound_violation':p.get('bound_violation'),'master_solves_completed':s.get('master_solves_completed'),
            'outer_passes':s.get('algorithm3_iterations'),'algorithm4_calls':s.get('algorithm4_calls'),
            'geometric_additions':s.get('geometric_additions'),'dual_additions':s.get('dual_additions'),
            'initial_pool':s.get('initial_pool_size'),'final_pool':s.get('current_pool_size'),
            'oracle_calls':m['box_oracle_calls'],'geometry_calls':m['geometry_calls'],
            'geometry_wall_s':m['geometry_wall_s'],'lp_wall_s':m['lp_wall_s'],
            'phase_i_lp_wall_s':m['phase_i_lp_wall_s'],'master_lp_wall_s':m['master_lp_wall_s'],
            'newton_passes_started':m['newton_iterations_started'],'completed_projections':m['completed_projections'],
            'error':r['error']})
    for group in sorted(set(map(groupkey,primary)),key=group_order):
        for method in METHODS:
            batch=[r for r in primary if groupkey(r)==group and r['method']==method]
            ok=[r for r in batch if r['successful']]
            groups.append({'family':group[0],'m':group[1],'n':group[2],'method':method,'attempts':len(batch),
                'successes':len(ok),'time_limits':sum(r['status']=='time_limit' for r in batch),
                'numerical_failures':sum(r['status']=='numerical_failure' for r in batch),
                'accuracy_failures':sum(r['status']=='accuracy_failure' for r in batch),
                'successful_wall_median_s':median(r['wall_s'] for r in ok),
                'successful_cpu_median_s':median(r['cpu_s'] for r in ok),
                'all_attempt_wall_total_s':sum(r['wall_s'] for r in batch),
                'successful_master_solves_median':median(r['hybrid_state']['master_solves_completed'] for r in ok if r['hybrid_state']),
                'successful_oracle_calls_median':median(r['metrics']['box_oracle_calls'] for r in ok),
                'successful_final_pool_median':median(r['hybrid_state']['current_pool_size'] for r in ok if r['hybrid_state']),
                'successful_geometry_fraction_median':median(r['metrics']['geometry_wall_s']/r['wall_s'] for r in ok),
                'all_attempt_geometry_wall_total_s':sum(r['metrics']['geometry_wall_s'] for r in batch),
                'all_attempt_lp_wall_total_s':sum(r['metrics']['lp_wall_s'] for r in batch)})
        cases=sorted(set(casekey(r) for r in primary if groupkey(r)==group))
        pairs=[]
        for key in cases:
            h=next((r for r in primary if casekey(r)==key and r['method']=='guarded_hybrid'),None)
            d=next((r for r in primary if casekey(r)==key and r['method']=='pure_dual'),None)
            if h and d and h['successful'] and d['successful']:
                pairs.append({'seed':key[-1],'wall_ratio_H_over_D':h['wall_s']/d['wall_s'],
                    'cpu_ratio_H_over_D':h['cpu_s']/d['cpu_s'],
                    'master_ratio_H_over_D':h['hybrid_state']['master_solves_completed']/d['hybrid_state']['master_solves_completed'],
                    'oracle_ratio_H_over_D':h['metrics']['box_oracle_calls']/d['metrics']['box_oracle_calls'],
                    'pool_ratio_H_over_D':h['hybrid_state']['current_pool_size']/d['hybrid_state']['current_pool_size'],
                    'geometry_wall_fraction_H':h['metrics']['geometry_wall_s']/h['wall_s'],
                    'same_master_count':h['hybrid_state']['master_solves_completed']==d['hybrid_state']['master_solves_completed'],
                    'same_final_pool_size':h['hybrid_state']['current_pool_size']==d['hybrid_state']['current_pool_size']})
        paired.append({'family':group[0],'m':group[1],'n':group[2],'common_successes':len(pairs),
            'wall_ratio_median_H_over_D':median(p['wall_ratio_H_over_D'] for p in pairs),
            'cpu_ratio_median_H_over_D':median(p['cpu_ratio_H_over_D'] for p in pairs),
            'hybrid_faster_wall_cases':sum(p['wall_ratio_H_over_D']<1 for p in pairs),
            'dual_faster_wall_cases':sum(p['wall_ratio_H_over_D']>1 for p in pairs),
            'hybrid_faster_cpu_cases':sum(p['cpu_ratio_H_over_D']<1 for p in pairs),
            'dual_faster_cpu_cases':sum(p['cpu_ratio_H_over_D']>1 for p in pairs),
            'same_master_count_cases':sum(p['same_master_count'] for p in pairs),
            'same_final_pool_size_cases':sum(p['same_final_pool_size'] for p in pairs),
            'geometry_fraction_median_H':median(p['geometry_wall_fraction_H'] for p in pairs),
            'master_ratio_median_H_over_D':median(p['master_ratio_H_over_D'] for p in pairs),
            'oracle_ratio_median_H_over_D':median(p['oracle_ratio_H_over_D'] for p in pairs),
            'pool_ratio_median_H_over_D':median(p['pool_ratio_H_over_D'] for p in pairs),'pairs':pairs})
    repeats=[]
    repeat_cases=sorted(set(casekey(r) for r in rows if r['stage']=='repeat'),key=lambda k:(*group_order(k[:3]),k[-1]))
    for key in repeat_cases:
        for method in METHODS:
            batch=sorted([r for r in rows if casekey(r)==key and r['method']==method and r['stage'] in ('primary','repeat')],key=lambda r:r['trial'])
            ok=[r for r in batch if r['successful']]
            repeats.append({'family':key[0],'m':key[1],'n':key[2],'seed':key[3],'method':method,
                'trials':len(batch),'successes':len(ok),'statuses':[r['status'] for r in batch],
                'order_positions':[r['order_position'] for r in batch],
                'successful_cpu_s':span(r['cpu_s'] for r in ok),'successful_wall_s':span(r['wall_s'] for r in ok),
                'all_cpu_s':[r['cpu_s'] for r in batch],'all_wall_s':[r['wall_s'] for r in batch]})
    sensitivity=[]
    for r in rows:
        if r['stage']!='sensitivity':continue
        base=next((b for b in primary if casekey(b)==casekey(r) and b['method']==r['method']),None)
        p=r['terminal_point'] or {};bp=(base['terminal_point'] or {}) if base else {}
        sensitivity.append({k:r[k] for k in ('family','m','n','seed','method')}|{
            'status_60':base['status'] if base else None,'status_180':r['status'],
            'cpu_s_60':base['cpu_s'] if base else None,'cpu_s_180':r['cpu_s'],
            'wall_s_60':base['wall_s'] if base else None,'wall_s_180':r['wall_s'],
            'reference_gap_60':bp.get('relative_reference_gap'),'reference_gap_180':p.get('relative_reference_gap'),
            'objective_60':bp.get('objective'),'objective_180':p.get('objective'),
            'master_solves_60':(base['hybrid_state'] or {}).get('master_solves_completed') if base else None,
            'master_solves_180':(r['hybrid_state'] or {}).get('master_solves_completed'),
            'error_60':base['error'] if base else None,'error_180':r['error']})
    all_pairs=[pair for group in paired for pair in group['pairs']]
    overall_pair={'common_successes':len(all_pairs),
        'cpu_ratio_median_H_over_D':median(p['cpu_ratio_H_over_D'] for p in all_pairs),
        'wall_ratio_median_H_over_D':median(p['wall_ratio_H_over_D'] for p in all_pairs),
        'hybrid_faster_cpu_cases':sum(p['cpu_ratio_H_over_D']<1 for p in all_pairs),
        'dual_faster_cpu_cases':sum(p['cpu_ratio_H_over_D']>1 for p in all_pairs),
        'hybrid_faster_wall_cases':sum(p['wall_ratio_H_over_D']<1 for p in all_pairs),
        'dual_faster_wall_cases':sum(p['wall_ratio_H_over_D']>1 for p in all_pairs),
        'same_master_count_cases':sum(p['same_master_count'] for p in all_pairs),
        'same_final_pool_size_cases':sum(p['same_final_pool_size'] for p in all_pairs),
        'master_ratio_median_H_over_D':median(p['master_ratio_H_over_D'] for p in all_pairs),
        'oracle_ratio_median_H_over_D':median(p['oracle_ratio_H_over_D'] for p in all_pairs),
        'pool_ratio_median_H_over_D':median(p['pool_ratio_H_over_D'] for p in all_pairs),
        'geometry_fraction_median_H':median(p['geometry_wall_fraction_H'] for p in all_pairs)}
    accuracy={}
    for method in METHODS:
        ok=[r for r in primary if r['method']==method and r['successful']]
        accuracy[method]={'accepted_outputs':len(ok)}
        for field in ('relative_reference_gap','scaled_equality_residual','bound_violation'):
            accuracy[method]['maximum_'+field]=max((r['terminal_point'][field] for r in ok),default=None)
        analytic=[r['independent_analytic_check'] for r in ok if 'independent_analytic_check' in r]
        accuracy[method]['independently_checked_degenerate_successes']=len(analytic)
        accuracy[method]['maximum_independent_degenerate_error']=max((r['relative_objective_error'] for r in analytic),default=None)
    return {'completed_records':len(rows),'primary_records':len(primary),
            'primary_method_statuses':{m:dict(Counter(r['status'] for r in primary if r['method']==m)) for m in METHODS},
            'primary_success_accuracy':accuracy,'overall_paired_ablation':overall_pair,
            'group_summary':groups,'paired_geometry_ablation':paired,'repeated_timings':repeats,
            'cutoff_sensitivity':sensitivity,'all_run_summary':flat,
            'interpretation':{'conditional_times':'Median times use successful runs only; never compare these as a paired ratio if the successful subsets differ.',
                'paired_ratios':'H/D ratios use exactly the cases accepted for both methods; values above one favor pure dual.',
                'component_times':'Component durations are nested (oracle within projection etc.) and must not be summed indiscriminately.',
                'repeats':'Six cases selected a priori, three observations each including primary; min/median/max are descriptive ranges, not confidence intervals.',
                'sensitivity':'Three a priori cases rerun at 180 seconds; these do not determine eventual behavior of every timeout.',
                'references':'Primary validation uses shared HiGHS reference values, with an additional independent analytic objective check for the designed family; conditioning study has separate exact certificates.'}}


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--allow-partial',action='store_true');args=parser.parse_args()
    protocol=json.loads((HERE/'protocol.json').read_text());ph=M.digest(HERE/'protocol.json')
    require(protocol['source_sha256']==M.source_hashes(),'Frozen driver/solver source changed')
    require(M.digest(EXP/'instance_manifest.json')==protocol['instance_manifest_sha256'],'Input manifest changed')
    rows=[];missing=[];input_cache={}
    for job in protocol['schedule']:
        path=HERE/'runs'/(job['run_id']+'.json')
        if not path.exists():missing.append(job['run_id']);continue
        r=json.loads(path.read_text())
        if job['file'] not in input_cache:
            p=EXP/job['file'];require(M.digest(p)==job['sha256'],'Input changed '+job['file'])
            with np.load(p) as arr:input_cache[job['file']]=tuple(arr[k].copy() for k in ('A','b','c','l','u'))
        validate_record(r,job,input_cache[job['file']],ph,protocol['source_sha256']);rows.append(r)
    require(args.allow_partial or not missing,f'{len(missing)} prespecified runs still missing')
    require(len(rows)+len(missing)==225,'Schedule size changed')
    known={j['run_id']+'.json' for j in protocol['schedule']}
    require(all(p.name in known for p in (HERE/'runs').glob('*.json')),'Unexpected run file')
    summary=summarize(rows)
    prefix='partial_' if missing else ''
    M.save_json(HERE/(prefix+'summary.json'),summary)
    M.save_json(HERE/(prefix+'validation.json'),{'validation':'PARTIAL_PASS' if missing else 'PASS',
        'validated_records':len(rows),'expected_records':225,'missing_runs':missing,
        'input_files_verified':len(input_cache),'source_sha256':protocol['source_sha256'],
        'protocol_sha256':ph,'terminal_vectors_recomputed':True,'support_reconstructions_checked':True,
        'all_counts_and_statuses_checked':True,'no_solver_reruns':True})
    dump_csv(prefix+'group_summary.csv',summary['group_summary'])
    dump_csv(prefix+'paired_ablation.csv',[{k:v for k,v in r.items() if k!='pairs'} for r in summary['paired_geometry_ablation']])
    dump_csv(prefix+'all_run_summary.csv',summary['all_run_summary'])
    dump_csv(prefix+'cutoff_sensitivity.csv',summary['cutoff_sensitivity'])
    reps=[]
    for r in summary['repeated_timings']:
        q={k:v for k,v in r.items() if not isinstance(v,(list,dict))}
        q['statuses']=';'.join(r['statuses']);q['order_positions']=';'.join(map(str,r['order_positions']))
        for unit in ('cpu','wall'):
            q.update({f'{unit}_{k}':v for k,v in r['successful_'+unit+'_s'].items()})
        reps.append(q)
    dump_csv(prefix+'repeated_timings.csv',reps)
    lines=['MATCHED COMPARISON: SAVED RESULTS SUMMARY','',f'Validated records: {len(rows)}/225.','',
        'Primary outcomes (60 input cases per method):']
    for method,counts in summary['primary_method_statuses'].items():lines.append(f'  {method}: {counts}')
    lines += ['','Primary group table: successful count; conditional median CPU / wall seconds.']
    for r in summary['group_summary']:
        lines.append(f"  {r['family']} ({r['m']},{r['n']}) {r['method']}: {r['successes']}/{r['attempts']}; {r['successful_cpu_median_s']} / {r['successful_wall_median_s']}")
    lines += ['','Paired geometry ablation: only common successes; H/D >1 favors pure dual.']
    for r in summary['paired_geometry_ablation']:
        lines.append(f"  {r['family']} ({r['m']},{r['n']}): {r['common_successes']} pairs; median CPU ratio {r['cpu_ratio_median_H_over_D']}; wall ratio {r['wall_ratio_median_H_over_D']}; geometric fraction {r['geometry_fraction_median_H']}")
    lines += ['','Repeated observations: successful CPU and wall min/median/max are in repeated_timings.csv.',
              'Sensitivity: paired original 60-second and new 180-second outcomes are in cutoff_sensitivity.csv.',
              'All records, failures, vectors and traces are retained in runs/. No failed run is removed.',
              'CPU and wall time both include instrumentation; serialization and reference validation are excluded.',
              'A shared direct solver reference is not an independent conditioning certificate.',
              'The separate conditioning_v2 study supplies independently certified optima.']
    (HERE/(prefix+'Results_summary.txt')).write_text('\n'.join(lines)+'\n')
    print(json.dumps({'validation':'PARTIAL_PASS' if missing else 'PASS','records':len(rows),
                      'primary_outcomes':summary['primary_method_statuses']},indent=2))


if __name__=='__main__':main()
