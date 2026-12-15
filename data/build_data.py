#!/usr/bin/env python3
"""Build the integrated run tables of data/ from the original run records.

Run from the repository root:  python data/build_data.py
Reads only (never changes) the original records:
  studies/matched/all_run_summary.csv               60-LP study (Table 1)
  r2_block_lpf/exp*/runs/*.json                      250-LP study (Table 2, Fig. 2, Tables S8-S10)
  r2_block_lpf/structured/*.jsonl                    structured study (Fig. 3, Tables S9, S11)
Writes data/runs_60lp.csv, data/runs_250lp.csv, data/runs_structured.csv and data/instances.csv.
Numbers are copied unchanged (full float precision); nothing is recomputed.
"""
import csv, glob, json, os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'data'
COLS = ['study', 'instance_id', 'family', 'family_label', 'n', 'm', 'seed', 'method', 'method_label', 'K',
        'status', 'success', 'objective', 'reference_objective', 'rel_error', 'eq_residual', 'bound_violation',
        'wall_s', 'cpu_s', 'time_limit_s', 'outer_iterations', 'safeguard_calls', 'pool_size', 'source_record']
FAMILY_LABEL = {'fhyz': 'FHYZ', 'dense': 'Dense', 'scaled': 'Scaled', 'degen_block': 'Degenerate',
                'r1draft': 'Positive', 'fewrows': 'Few rows', 'knapsack': 'Resource allocation',
                'fhyz2009': 'FHYZ', 'dense_feasible': 'Signed dense', 'designed_degenerate': 'Block-degenerate'}
LABEL_250 = {'blf2': 'BLF (block LP-Feasible, K=2m)', 'dual2': 'Dual (same code, dual pricing, K=2m)',
             'blf_Kh': 'BLF1 (simpler block variant, K=m/2)', 'blf_Kq': 'block variant, K=m/4',
             'blf_K1': 'K=1 (unblocked LP-Feasible)', 'dual_Kh': 'dual pricing, K=m/2', 'dual_Kq': 'dual pricing, K=m/4',
             'dual_K1': 'dual pricing, K=1', 'lp_newton': 'LP-Newton (Wolfe, linear-optimization insertion)',
             'highs': 'HiGHS 1.12 dual simplex'}
LABEL_60 = {'lp_feasible_reuse': 'LP-Feasible with dual reuse', 'persistent_affine': 'LP-Feasible, no reuse',
            'persistent_dual': 'Dual-guided baseline', 'lp_newton': 'LP-Newton', 'direct_highs': 'Direct HiGHS'}
LABEL_ST = {'blf_stall': 'BLF (block LP-Feasible, K=2m, own Phase I)', 'blf_dual': 'BLF with dual pricing only',
            'highs_dual': 'HiGHS dual simplex', 'highs_dual_np': 'HiGHS dual simplex, no presolve',
            'highs_primal': 'HiGHS primal simplex', 'highs_ipm': 'HiGHS IPM + crossover',
            'highs_ipm_np': 'HiGHS IPM + crossover, no presolve', 'greedy': 'exact ratio rule (m=1)'}
TOL = 1e-7


def fnum(x):
    return '' if x is None or x == '' else repr(float(x))


def write(name, rows):
    with open(OUT / name, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=COLS, lineterminator='\n'); w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, '') for k in COLS})
    print(name, len(rows))


# ---------------------------------------------------------------- 60-LP study
rows = []
src = 'studies/matched/all_run_summary.csv'
for r in csv.DictReader(open(ROOT / src)):
    ok = (r['status'] == 'completed' and r['relative_reference_gap'] != '' and float(r['relative_reference_gap']) <= TOL
          and float(r['scaled_equality_residual']) <= TOL and float(r['bound_violation']) <= TOL)
    rows.append(dict(study='60lp', instance_id=r['instance_id'], family=r['family'], family_label=FAMILY_LABEL.get(r['family'], r['family']),
                     n=r['n'], m=r['m'], seed=r['seed'], method=r['method'], method_label=LABEL_60[r['method']],
                     status=r['status'], success=int(ok), objective=fnum(r['objective']), rel_error=fnum(r['relative_reference_gap']),
                     eq_residual=fnum(r['scaled_equality_residual']), bound_violation=fnum(r['bound_violation']),
                     wall_s=fnum(r['wall_s']), cpu_s=fnum(r['cpu_s']), time_limit_s='60',
                     source_record=f"{src}#{r['run_id']}"))
write('runs_60lp.csv', sorted(rows, key=lambda r: (r['instance_id'], r['method'])))

# ---------------------------------------------------------------- 250-LP study
rows = []
for d in ['exp', 'exp_v2', 'exp_supp', 'exp_supp_v2']:
    for p in sorted(glob.glob(str(ROOT / 'r2_block_lpf' / d / 'runs' / '*.json'))):
        r = json.loads(Path(p).read_text())
        rows.append(dict(study='250lp', instance_id=r['instance'], family=r['family'], family_label=FAMILY_LABEL[r['family']],
                         n=r['n'], m=r['m'], seed=r['seed'], method=r['method'], method_label=LABEL_250.get(r['method'], r['method']),
                         K=r.get('K', ''), status=r['status'], success=int(bool(r.get('success'))), objective=fnum(r.get('objective')),
                         reference_objective=fnum(r.get('reference_objective')), rel_error=fnum(r.get('rel_error_vs_highs')),
                         eq_residual=fnum(r.get('eq_residual')), bound_violation=fnum(r.get('bound_violation')),
                         wall_s=fnum(r.get('wall_s')), cpu_s=fnum(r.get('cpu_s')), time_limit_s=fnum(r.get('limit_s')),
                         outer_iterations=r.get('outer_iterations', ''), safeguard_calls=r.get('safeguard_calls', ''),
                         pool_size=r.get('pool_size', ''), source_record=os.path.relpath(p, ROOT)))
write('runs_250lp.csv', sorted(rows, key=lambda r: (r['instance_id'], r['method'])))

# ---------------------------------------------------------------- structured study
# Same record selection as r2_block_lpf/tables_final/make_struct_table.py (the script behind Fig. 3 and Table S11).
S = ROOT / 'r2_block_lpf' / 'structured'
def load(f):
    return [dict(json.loads(l), _src=f'r2_block_lpf/structured/{f}#line{i+1}') for i, l in enumerate(open(S / f))]
H = ['highs_dual', 'highs_dual_np', 'highs_ipm', 'highs_ipm_np', 'highs_primal']
recs = [r for r in load('studyB.jsonl') if r['method'] in H] + load('studyB_m2.jsonl') + load('studyB_blf_v3fix.jsonl')
FLAG = {tuple(x) for x in json.load(open(S / 'flagged_records.json'))}
recs = [r for r in recs if (r['instance'], r['method']) not in FLAG or r.get('note', '').startswith('rerun')]
g = {}
for r in recs:
    if r['method'].startswith('blf') and r['instance'].startswith('knapsack_m2') and (r['instance'], r['method']) in g:
        continue
    g[(r['instance'], r['method'])] = r
inst = {r['instance']: r for r in g.values()}
best = {}
for (i, meth), r in g.items():
    if meth in H and r.get('status') == 'completed' and r.get('obj') is not None:
        best[i] = max(best.get(i, -float('inf')), r['obj'])
rows = []
for (i, meth), r in sorted(g.items()):
    ref = best.get(i)
    ok = (ref is not None and r.get('status') == 'completed' and r.get('obj') is not None and abs(r['obj'] - ref) / (1 + abs(ref)) <= TOL
          and r.get('eq_residual') is not None and r['eq_residual'] <= TOL and r.get('bound_violation') is not None and r['bound_violation'] <= TOL)
    rows.append(dict(study='structured', instance_id=i, family=r['family'], family_label=FAMILY_LABEL[r['family']], n=r['n'], m=r['m'],
                     seed=r['seed'], method=meth, method_label=LABEL_ST[meth], K=2 * r['m'] if meth.startswith('blf') else '',
                     status=r['status'], success=int(ok), objective=fnum(r.get('obj')), reference_objective=fnum(ref),
                     rel_error=fnum(abs(r['obj'] - ref) / (1 + abs(ref)) if ok or (ref is not None and r.get('obj') is not None) else None),
                     eq_residual=fnum(r.get('eq_residual')), bound_violation=fnum(r.get('bound_violation')), wall_s=fnum(r.get('wall_s')),
                     time_limit_s='300', outer_iterations=r.get('outer_iterations', ''), pool_size=r.get('pool_size', ''),
                     source_record=r['_src']))
for r in load('studyB_greedy.jsonl'):
    b = inst[r['instance']]; ref = best.get(r['instance'])
    rows.append(dict(study='structured', instance_id=r['instance'], family=b['family'], family_label=FAMILY_LABEL[b['family']], n=b['n'], m=b['m'],
                     seed=b['seed'], method='greedy', method_label=LABEL_ST['greedy'], status='completed',
                     success=int(abs(r['obj'] - ref) / (1 + abs(ref)) <= TOL), objective=fnum(r['obj']), reference_objective=fnum(ref),
                     rel_error=fnum(abs(r['obj'] - ref) / (1 + abs(ref))), eq_residual=fnum(r.get('eq_residual')),
                     wall_s=fnum(r['wall_s_min3']), source_record=r['_src']))
write('runs_structured.csv', rows)

# ---------------------------------------------------------------- instance index
IC = ['study', 'instance_id', 'family', 'family_label', 'n', 'm', 'seed', 'file', 'sha256', 'generator']
irows = []
for i in json.load(open(ROOT / 'experiments' / 'instance_manifest.json')):
    iid = Path(i['file']).stem
    irows.append(dict(study='60lp', instance_id=iid, family=i['family'], family_label=FAMILY_LABEL.get(i['family'], i['family']),
                      n=i['n'], m=i['m'], seed=i['seed'], file='experiments/' + i['file'], sha256=i['sha256'],
                      generator='experiments/benchmark.py'))
for d, gen in [('exp', 'r2_block_lpf/exp/generate.py'), ('exp_supp', 'r2_block_lpf/exp_supp/generate.py')]:
    for i in json.load(open(ROOT / 'r2_block_lpf' / d / 'instance_manifest.json')):
        irows.append(dict(study='250lp', instance_id=i['id'], family=i['family'], family_label=FAMILY_LABEL[i['family']], n=i['n'], m=i['m'],
                          seed=i['seed'], file=f"r2_block_lpf/instances/{d}/{i['file']}", sha256=i['sha256'], generator=gen))
for i, b in sorted(inst.items()):
    irows.append(dict(study='structured', instance_id=i, family=b['family'], family_label=FAMILY_LABEL[b['family']], n=b['n'], m=b['m'],
                      seed=b['seed'], file='(regenerated from the seed)', sha256=b.get('data_sha256', ''),
                      generator='r2_block_lpf/structured/run_struct_gen.py'))
with open(OUT / 'instances.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=IC, lineterminator='\n'); w.writeheader()
    for r in irows: w.writerow({k: r.get(k, '') for k in IC})
print('instances.csv', len(irows))
