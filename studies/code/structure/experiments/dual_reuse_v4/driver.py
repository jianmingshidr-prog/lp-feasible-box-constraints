#!/usr/bin/env python3
"""Frozen, serial master-dual-reuse experiment; never overwrite prior studies."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import csv
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import random
import sys
import time
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
EXP = HERE.parent
import fastpath as F
P, B, np = F.P, F.P.B, F.np
sys.path.insert(0, str(EXP/'matched_v2'))
import matched_driver as M
spec = importlib.util.spec_from_file_location('persistent_driver_v3', EXP/'persistent_v3/driver.py')
V3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(V3)

METHODS = ('lp_feasible_reuse', 'persistent_affine', 'persistent_dual', 'lp_newton', 'direct_highs')
LABELS = {'lp_feasible_reuse':'LP-Feasible with dual reuse', 'persistent_affine':'Previous LP-Feasible',
          'persistent_dual':'Dual-guided baseline', 'lp_newton':'LP-Newton', 'direct_highs':'Direct HiGHS'}
SOURCE_PATHS = (HERE/'fastpath.py', HERE/'driver.py', HERE/'check.py', HERE/'validate.py',
                EXP/'persistent_v3/persistent.py', EXP/'persistent_v3/driver.py',
                EXP/'benchmark.py', EXP/'supplementary_hybrid.py', EXP/'matched_v2/matched_driver.py')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def utc():
    return datetime.now(timezone.utc).isoformat()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(M.json_safe(value), indent=2, allow_nan=False)+'\n')
    tmp.replace(path)


def source_hashes():
    return {p.relative_to(EXP).as_posix():sha(p) for p in SOURCE_PATHS}


def prepare():
    target = HERE/'protocol.json'
    if target.exists() or list((HERE/'runs').glob('*.json')):
        raise RuntimeError('Do not replace a frozen protocol or measured observations')
    manifest = json.loads((EXP/'instance_manifest.json').read_text())
    order = {'fhyz2009':0, 'dense_feasible':1, 'designed_degenerate':2}
    cases = sorted(manifest, key=lambda r:(order[r['family']],r['m'],r['n'],r['seed']))
    first = {}
    for case in cases:
        first.setdefault((case['family'],case['m'],case['n']),case)
    repeats = list(first.values())
    chosen = {('fhyz2009',50,350), ('fhyz2009',100,500), ('designed_degenerate',30,120)}
    sensitivity = [c for c in repeats if (c['family'],c['m'],c['n']) in chosen]
    primary_order = list(cases)
    random.Random(20261130).shuffle(primary_order)
    primary_position = {(c['family'],c['m'],c['n'],c['seed']):i for i,c in enumerate(primary_order)}
    schedule = []
    block = 0
    for stage, trial, items, limit in [('primary',1,primary_order,60.), ('repeat',2,repeats,60.),
                                      ('repeat',3,repeats,60.), ('sensitivity',1,sensitivity,180.)]:
        for case in items:
            shift = block % len(METHODS)
            if stage == 'repeat':
                shift = (primary_position[(case['family'],case['m'],case['n'],case['seed'])]+trial-1) % len(METHODS)
            method_order = METHODS[shift:]+METHODS[:shift]
            identity = f"{case['family']}_m{case['m']}_n{case['n']}_s{case['seed']}"
            for position, method in enumerate(method_order):
                schedule.append({**case, 'instance_id':identity, 'stage':stage, 'trial':trial,
                                 'method':method, 'limit_s':limit, 'order_position':position,
                                 'method_order':method_order, 'block':block,
                                 'run_id':f'{stage}_t{trial}__{identity}__{method}'})
            block += 1
    assert len(cases)==60 and len(repeats)==9 and len(sensitivity)==3 and len(schedule)==405
    positions = {}
    for method in METHODS:
        positions[method] = dict(Counter(j['order_position'] for j in schedule if j['stage']=='primary' and j['method']==method))
        assert set(positions[method].values())=={12}
    checks = json.loads((HERE/'checks.json').read_text())
    if not checks.get('passed'):
        raise RuntimeError('Correctness checks must pass before protocol freeze')
    for name in ('fastpath.py','check.py'):
        if checks['source_sha256'].get(name) != sha(HERE/name):
            raise RuntimeError('Correctness evidence is stale for '+name)
    protocol = {
        'study':'full_support_master_dual_reuse_v4', 'created_utc':utc(),
        'frozen_before_first_measured_run':True, 'methods':METHODS, 'method_labels':LABELS,
        'schedule':schedule, 'source_sha256':source_hashes(),
        'checks_sha256':sha(HERE/'checks.json'), 'prior_preservation_sha256':sha(HERE/'prior_preservation.json'),
        'instance_manifest_sha256':sha(EXP/'instance_manifest.json'),
        'references_sha256':sha(EXP/'results_full.json'), 'master_options':P.MASTER_OPTIONS,
        'expected_attempts':405, 'stage_attempts':{'primary':300,'repeat':90,'sensitivity':15},
        'study_design':'Fresh runs of all five methods: 60 primary inputs, two extra repeats on the first seed in each of nine groups, and three historical longer-budget cases.',
        'primary_order_positions':positions,
        'repeat_selection':'First seed in each of the nine family/dimension groups, fixed without new outcomes. Combine primary trial 1 with repeat trials 2 and 3.',
        'repeat_analysis':'Per-input medians/ranges over three trials; paired median-time ratios only if both methods succeed in all three trials. Repeats are not independent inputs.',
        'order_policy':'Primary inputs shuffled with fixed seed 20261130, with cyclic method rotation and exactly balanced positions. Repeat orders rotate each selected input\'s primary order by one/two positions, giving three distinct positions per method/input; aggregate repeat positions are approximately balanced.',
        'input_order_seed':20261130,
        'sensitivity_selection':'The same three first-seed cases chosen for difficulty in earlier studies; prespecified for this extension, not a random sample.',
        'timing_includes':['phase I where required','model setup','all master solves and vertex selection','dual-reuse eligibility and numerical guards for the improved method','in-memory traces'],
        'timing_excludes':['input loading','external accuracy checks','JSON serialization'],
        'thread_policy':'Serial methods; one HiGHS/BLAS thread; no concurrent experiment workers.',
        'accuracy_tolerance':1e-7,
        'reference_policy':'Unchanged saved direct-HiGHS objective; independent analytic objective also checked for the designed family.',
        'limitations':['Existing synthetic inputs, not unseen generalization data','Single machine; primary attempts have one trial except the prespecified repeated subset','Basis validity is numerical, not exact rational certification','Floating-point paths may differ despite exact same-state vertex-selection equivalence','Failures remain in completion denominators and are excluded from successful timing ratios','Unchanged baselines do not pay for the new eligibility instrumentation','Private SciPy HiGHS API version recorded','No historical result or source is overwritten']}
    save(target, protocol)
    print(json.dumps({'protocol':str(target),'sha256':sha(target),'attempts':len(schedule)}),flush=True)


def observe(data, method, limit, reference):
    if method=='lp_feasible_reuse':
        result = F.run_method(data, limit, reference)
    elif method in ('persistent_affine','persistent_dual'):
        result = P.run_method(data, method.removeprefix('persistent_'), limit, reference)
    elif method=='lp_newton':
        result = M._run_method_unlocked(data, method, limit, reference)
    elif method=='direct_highs':
        result = V3.direct_highs(data, limit, reference)
    else:
        raise ValueError(method)
    result['method'] = method
    return result


def run(stage='all', max_attempts=None, max_wall=None):
    protocol = json.loads((HERE/'protocol.json').read_text())
    protocol_hash = sha(HERE/'protocol.json')
    if source_hashes()!=protocol['source_sha256']:
        raise RuntimeError('Source changed after protocol freeze')
    for key,name in [('instance_manifest_sha256','instance_manifest.json'),('references_sha256','results_full.json')]:
        if sha(EXP/name)!=protocol[key]: raise RuntimeError('Frozen input/reference changed')
    references = {(r['family'],r['m'],r['n'],r['seed']):r['objective']
                  for r in json.loads((EXP/'results_full.json').read_text()) if r['method']=='highs_ds'}
    (HERE/'runs').mkdir(exist_ok=True)
    start = time.perf_counter()
    attempted = 0
    with (HERE/'serial_execution.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        tiny=(np.array([[1.,-2.]]),np.zeros(1),np.array([2.,1.]),np.zeros(2),np.ones(2))
        warmup=[observe(tiny,m,5.,2.5) for m in METHODS]
        if not all(r['successful'] for r in warmup): raise RuntimeError('Fixed warmup failed')
        env={'started_utc':utc(),'python':sys.version,'executable':sys.executable,
             'numpy':np.__version__,'scipy':B.scipy.__version__,'highs':P.H._Highs().version(),
             'platform':platform.platform(),'machine':platform.machine(),'logical_cpus':os.cpu_count(),
             'thread_environment':{k:os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS')},
             'protocol_sha256':protocol_hash,'source_sha256':source_hashes(),
             'warmup':[{'method':r['method'],'status':r['status']} for r in warmup],
             'thread_policy':protocol['thread_policy']}
        try:
            from threadpoolctl import threadpool_info
            env['threadpool_info']=threadpool_info()
        except ImportError:
            env['threadpool_info']='threadpoolctl unavailable; environment and solver options recorded'
        session_id=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        session_path=HERE/'sessions'/(session_id+'.json')
        save(session_path,env)
        for item in protocol['schedule']:
            if stage!='all' and item['stage']!=stage: continue
            path=HERE/'runs'/(item['run_id']+'.json')
            if path.exists():
                if json.loads(path.read_text())['protocol_sha256']!=protocol_hash:
                    raise RuntimeError('Existing observation belongs to another protocol')
                continue
            if max_attempts is not None and attempted>=max_attempts: break
            if max_wall is not None and time.perf_counter()-start>=max_wall: break
            input_path=EXP/item['file']
            if sha(input_path)!=item['sha256']: raise RuntimeError('Input hash mismatch')
            with np.load(input_path) as z:
                data=tuple(z[k].copy() for k in ('A','b','c','l','u'))
            reference=references[(item['family'],item['m'],item['n'],item['seed'])]
            started=utc()
            event={'event':'start','run_id':item['run_id'],'utc':started}
            with (HERE/'attempts.jsonl').open('a') as log: log.write(json.dumps(event)+'\n')
            print(json.dumps(event),flush=True)
            result=observe(data,item['method'],item['limit_s'],reference)
            if item['family']=='designed_degenerate' and result.get('terminal_point'):
                C=data[2].reshape(-1,4)
                analytic=float(np.sum(C[:,0]+C[:,2]+np.maximum(C[:,1],C[:,3])))
                objective=result['terminal_point']['objective']
                gap=None if objective is None else abs(objective-analytic)/(1+abs(analytic))
                result.update(analytic_objective=analytic,analytic_relative_gap=gap)
                if result['successful'] and (gap is None or gap>1e-7): result.update(status='accuracy_failure',successful=False)
            record={**result,**item,'started_utc':started,'finished_utc':utc(),
                    'protocol_sha256':protocol_hash,'session_id':session_id,
                    'input_file':item['file'],'input_sha256':item['sha256']}
            save(path,record)
            attempted+=1
            event={'event':'finish','run_id':item['run_id'],'status':result['status'],
                   'cpu_s':result['cpu_s'],'wall_s':result['wall_s']}
            with (HERE/'attempts.jsonl').open('a') as log: log.write(json.dumps(event)+'\n')
            print(json.dumps(event),flush=True)
        env['finished_utc']=utc(); env['attempts_this_session']=attempted
        save(session_path,env)
        if source_hashes()!=protocol['source_sha256']: raise RuntimeError('Source changed during run')
        fcntl.flock(lock.fileno(),fcntl.LOCK_UN)
    summarize()


def csv_write(name,rows):
    if not rows: return
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with (HERE/name).open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields); writer.writeheader(); writer.writerows(rows)


def median(values):
    return float(np.median(values)) if values else None


def summarize():
    protocol=json.loads((HERE/'protocol.json').read_text())
    records=[json.loads(p.read_text()) for p in sorted((HERE/'runs').glob('*.json'))]
    rows=[]
    for r in records:
        point=r.get('terminal_point') or {}; state=r.get('hybrid_state') or {}
        solves=r.get('master_solve_trace',[])
        rows.append({**{k:r.get(k) for k in ('run_id','stage','trial','instance_id','method','family','m','n','seed','status','cpu_s','wall_s')},
                     **{k:point.get(k) for k in ('objective','relative_reference_gap','scaled_equality_residual','bound_violation')},
                     'master_solves':state.get('master_solves_completed'),
                     'master_simplex_iterations':sum(s['simplex_iterations'] for s in solves) if solves else None,
                     'geometry_wall_s':state.get('geometry_wall_s'),
                     **{k:v for k,v in state.items() if k.startswith('dual_reuse_') and not isinstance(v,(dict,list))},
                     'error':r.get('error')})
    csv_write('all_run_summary.csv',rows)
    primary=[r for r in records if r['stage']=='primary']
    status={m:dict(Counter(r['status'] for r in primary if r['method']==m)) for m in METHODS}
    groups=[]
    for family,m,n in sorted({(r['family'],r['m'],r['n']) for r in primary}):
        for method in METHODS:
            items=[r for r in primary if (r['family'],r['m'],r['n'],r['method'])==(family,m,n,method)]
            good=[r for r in items if r['successful']]
            groups.append({'family':family,'m':m,'n':n,'method':method,'attempted':len(items),'successful':len(good),
                           'median_cpu_s_successful':median([r['cpu_s'] for r in good]),
                           'median_wall_s_successful':median([r['wall_s'] for r in good])})
    csv_write('group_summary.csv',groups)
    paired=[]
    lhs={r['instance_id']:r for r in primary if r['method']=='lp_feasible_reuse' and r['successful']}
    for method in METHODS[1:]:
        rhs={r['instance_id']:r for r in primary if r['method']==method and r['successful']}
        common=sorted(lhs.keys()&rhs.keys())
        ratios=[lhs[k]['cpu_s']/rhs[k]['cpu_s'] for k in common]
        paired.append({'numerator':'lp_feasible_reuse','denominator':method,'common_successes':len(common),
                       'median_paired_cpu_ratio':median(ratios),'reuse_faster':sum(q<1 for q in ratios),
                       'reuse_slower':sum(q>1 for q in ratios)})
    csv_write('paired_comparison.csv',paired)
    selected={j['instance_id'] for j in protocol['schedule'] if j['stage']=='repeat'}
    repeated=[]
    for identity in sorted(selected):
        for method in METHODS:
            items=sorted([r for r in records if r['instance_id']==identity and r['method']==method and r['stage'] in ('primary','repeat')],key=lambda r:r['trial'])
            good=[r for r in items if r['successful']]
            cpu=[r['cpu_s'] for r in good]
            repeated.append({'instance_id':identity,'method':method,'attempted':len(items),'successful':len(good),
                             'all_three_successful':len(items)==3 and len(good)==3,
                             'median_cpu_s_successful':median(cpu),'min_cpu_s_successful':min(cpu) if cpu else None,
                             'max_cpu_s_successful':max(cpu) if cpu else None})
    csv_write('repeated_timings.csv',repeated)
    repeated_lookup={(r['instance_id'],r['method']):r for r in repeated}
    repeated_pairs=[]
    for identity in sorted(selected):
        a=repeated_lookup[(identity,'lp_feasible_reuse')]
        for method in METHODS[1:]:
            b=repeated_lookup[(identity,method)]
            comparable=a['all_three_successful'] and b['all_three_successful']
            repeated_pairs.append({'instance_id':identity,'denominator':method,'all_three_comparable':comparable,
                                   'ratio_of_median_cpu':a['median_cpu_s_successful']/b['median_cpu_s_successful'] if comparable else None})
    csv_write('repeated_pairs.csv',repeated_pairs)
    csv_write('sensitivity_summary.csv',[r for r in rows if r['stage']=='sensitivity'])
    reuse=[r for r in records if r['method']=='lp_feasible_reuse']
    counters=defaultdict(float)
    for r in reuse:
        for k,v in (r.get('hybrid_state') or {}).items():
            if k.startswith('dual_reuse_') and isinstance(v,(int,float)) and not isinstance(v,bool): counters[k]+=v
    complete=len(records)==len(protocol['schedule'])
    summary={'complete':complete,'attempts_saved':len(records),'expected_attempts':len(protocol['schedule']),
             'stage_attempts_saved':dict(Counter(r['stage'] for r in records)),
             'primary_status_counts':status,'paired_cpu':paired,'groups':groups,
             'repeated_input_count':len(selected),'repeated_pairs':repeated_pairs,
             'reuse_counters_all_attempts':dict(counters),'source_sha256':source_hashes(),
             'protocol_sha256':sha(HERE/'protocol.json')}
    save(HERE/'summary.json',summary)
    lines=['FULL-SUPPORT MASTER-DUAL REUSE: MATCHED COMPARISON',
           'COMPLETE' if complete else 'INCOMPLETE: do not treat partial results as final',
           f"Saved attempts: {len(records)}/{len(protocol['schedule'])}",
           'All timings below are observed CPU seconds; failures remain in completion counts.',
           'Primary outcomes:']
    for method in METHODS: lines.append(f"  {LABELS[method]}: {status[method]}")
    lines.append('Paired primary CPU ratios (new LP-Feasible / comparator; common successful inputs only):')
    for row in paired: lines.append('  '+json.dumps(row))
    lines.append('Group summaries (successful/attempted; conditional median CPU seconds):')
    for row in groups: lines.append(f"  {row['family']} ({row['m']},{row['n']}) {LABELS[row['method']]}: {row['successful']}/{row['attempted']}; {row['median_cpu_s_successful']}")
    lines += ['Repeated timings: three trials on each of nine predefined inputs; see repeated_timings.csv and repeated_pairs.csv.',
              'Sensitivity: the three historically difficult cases use fresh 180-second attempts; see sensitivity_summary.csv.',
              'This shortcut removes redundant work in the full-positive-basis case. It does not establish a new vertex-selection rule or general runtime advantage.',
              'Prior sources and observations remain unchanged. All raw terminal points, supports and available traces are in runs/.']
    (HERE/'Results_summary.txt').write_text('\n'.join(lines)+'\n')
    print(json.dumps({'complete':complete,'attempts_saved':len(records),'primary_status_counts':status,'paired_cpu':paired}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=('prepare','run','summarize'))
    parser.add_argument('--stage',choices=('all','primary','repeat','sensitivity'),default='all')
    parser.add_argument('--max-attempts',type=int)
    parser.add_argument('--max-wall',type=float)
    args=parser.parse_args()
    if args.action=='prepare': prepare()
    elif args.action=='run': run(args.stage,args.max_attempts,args.max_wall)
    else: summarize()
