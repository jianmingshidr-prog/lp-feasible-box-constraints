"""Run once in a fresh directory, or verify the saved points with --verify."""
from pathlib import Path
import sys,platform,json,random,csv,time,hashlib
from fractions import Fraction
root=Path(__file__).resolve().parent
E=root/'experiments'
D=E/'conditioning_v2'
sys.path[:0]=[str(E/'dual_reuse_v4'),str(D)]
import fastpath as F, conditioning_study as C
import numpy as np,scipy
assert __debug__
load=lambda p:json.loads(p.read_text())
def dump(p,d):
    tmp=p.with_suffix('.temp')
    tmp.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
    tmp.replace(p)
def now(): return time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())
cases=load(D/'instance_manifest.json')
assert len(set(c['case_id'] for c in cases))==len(cases)==45
random.Random(270045).shuffle(cases)
methods=['reuse','affine']
plan=[(c,m) for i,c in enumerate(cases) for m in methods[::1-2*(i%2)]]
spec=dict(order=[(c['case_id'],m) for c,m in plan],wall_limit_s=60,seed=270045,threads=1,
          source_hashes={str(p.relative_to(root)):C.sha(p) for p in [Path(__file__).resolve(),D/'instance_manifest.json',*sorted(E.rglob('*.py'))]},
          acceptance='Retain driver status. For every saved point check canonical and bound feasibility and relative objective at 1e-7 using exact fractions. No preprocessing or repair.')
out=root/'results'
verify=sys.argv[1:]==['--verify']
assert verify or len(sys.argv)==1
if not verify:
    assert (np.__version__,scipy.__version__)==('2.3.5','1.18.1')
    (out/'records').mkdir(parents=True)
    dump(out/'plan.json',spec)
    dump(out/'host.json',dict(start=now(),system=platform.system(),macOS=platform.mac_ver()[0],machine=platform.machine(),python=sys.version,numpy=np.__version__,scipy=scipy.__version__,highs=F.H._Highs().version(),plan_sha256=C.sha(out/'plan.json')))
assert load(out/'plan.json')==json.loads(json.dumps(spec))
assert C.sha(out/'plan.json')==load(out/'host.json')['plan_sha256']
rows=[]
for i,(c,m) in enumerate(plan):
    for k in ['input','certificate']: assert C.sha(D/c[k])==c[k+'_sha256']
    with np.load(D/c['input']) as z:data=tuple(z[k] for k in 'Abclu')
    cert=load(D/c['certificate'])
    C.verify_certificate(data,cert)
    ref=float(Fraction(cert['optimal_value_rational']))
    path=out/'records'/(c['case_id']+'_'+m+'.json')
    if not verify:
        r=F.run_method(data,60.,ref) if m=='reuse' else F.P.run_method(data,'affine',60.,ref)
        a=C.assess((r['terminal_point'] or {}).get('x'),data,cert)
        dump(path,dict(case=c,variant=m,order=i+1,finished=now(),run=r,assessment=a))
        print(i+1,path.stem,r['status'],flush=True)
    record=load(path)
    assert record['case']==c and record['variant']==m and record['order']==i+1
    r=record['run']
    assert r['method']==('dual_reuse_affine' if m=='reuse' else 'persistent_affine')
    a=C.assess((r['terminal_point'] or {}).get('x'),data,cert)
    assert a==record['assessment'] and r['reference_objective']==ref
    state=r['hybrid_state'] or {}
    row={k:c[k] for k in ['case_id','family','n','exponent']}
    row.update(variant=m,order=i+1,file=str(path.relative_to(out)),sha256=C.sha(path))
    row.update({k:r[k] for k in ['solver_status','status','error','successful','passes_accuracy_checks','terminal_role']})
    row.update({k:a.get(k) for k in ['available','finite','independently_accurate','original_scaled_equality_residual_exactly_evaluated','max_row_norm_scaled_residual','max_canonical_scaled_equality_residual','bound_violation_exactly_evaluated','independent_relative_objective_error']})
    row.update(false_success=r['successful'] and not a['independently_accurate'])
    for k in ('attempts','hits','fallbacks','numerical_rejections','fallback_reasons'):
        row[k]=state.get('dual_reuse_'+k)
    row.update({k:state.get(k) for k in ['guard_activations','algorithm3_iterations','algorithm4_calls']})
    rows.append(row)
import io
s=io.StringIO()
w=csv.DictWriter(s,fieldnames=rows[0],lineterminator='\n')
w.writeheader()
w.writerows(rows)
assert len(list((out/'records').glob('*.json')))==90
if not verify:(out/'index.csv').write_text(s.getvalue())
assert (out/'index.csv').read_text()==s.getvalue()
print('Checked all 90 records.')
