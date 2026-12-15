"""Offline audit and paired summaries. No optimization or timing calls."""
from fractions import Fraction as Q
from statistics import median
from collections import Counter,defaultdict
import csv,json
from compare import ROOT, np, digest, sources, generate, METHODS, REPEATS, save

assert __debug__
protocol=ROOT/'protocol.json'
plan=json.loads(protocol.read_text())
assert plan['source_sha256']==sources()
assert len(plan['cases'])==8 and len(plan['schedule'])==96
assert {f.stem for f in (ROOT/'runs').glob('*.json')}=={s['id'] for s in plan['schedule']}
def write(name,items):
    with (ROOT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(items[0]))
        w.writeheader()
        w.writerows(items)
def label(r):
    return 'win' if r<.95 else 'loss' if r>1.05 else 'close'
proofs={}
instances={}
for k,case in plan['cases'].items():
    f=ROOT/'inputs'/(k+'.npz')
    assert digest(f)==case['sha256']
    with np.load(f) as z:
        data=tuple(z[n] for n in 'Abclu')
    assert all(np.array_equal(a,b) for a,b in zip(data,generate(case['family'],case['seed'])))
    A,b,c,l,u=data
    assert np.all((A==0)|(A==1)) and np.all(A.sum(axis=0)==1)
    assert np.all(l==0) and np.all(u==1) and np.all(A.sum(axis=1)==2*b)
    assert len(set(c))==len(c)
    group=A.argmax(axis=0)
    order=np.zeros(len(c))
    for i,kmax in enumerate(b):
        ix=np.flatnonzero(group==i)
        order[ix[np.argsort(c[ix])[-int(kmax):]]]=1
    opt=sum(Q(float(t)) for t in c[order==1])
    cq=[Q(float(t)) for t in c]
    sizes=list(map(int,A.sum(axis=1)))
    denom=sum(v*v for v in sizes)
    pi=[s*sum(cq)/denom for s in sizes]
    potential=np.array([float(v>pi[g]) for v,g in zip(cq,group)])
    violated=(A@potential-b)
    is_feasible=bool(np.all(violated==0))
    if is_feasible:assert np.array_equal(potential,order)
    proofs[k]=dict(optimum_exact=str(opt),candidate_feasible=is_feasible,
                   group_sizes=sizes,quota_error=violated.tolist(),
                   exact_candidate_equals_sorted_optimum=bool(np.array_equal(potential,order)))
    instances[k]=(data,group,order,opt,cq)
for kind,pair in [('swap_272001','equal_272001'),('shuffle_272002','equal_272002')]:
    a,b=instances[kind][0],instances[pair][0]
    assert all(np.array_equal(a[k],b[k]) for k in (0,1,3,4))
    assert np.array_equal(np.sort(a[2]),np.sort(b[2]))
    if kind.startswith('swap'):assert np.sum(a[2]!=b[2])==2
checks=[]
trials=defaultdict(list)
for i,t in enumerate(plan['schedule'],1):
    f=ROOT/'runs'/(t['id']+'.json')
    r=json.loads(f.read_text())
    assert all(r[k]==v for k,v in t.items()) and r['order']==i
    assert r['protocol_sha256']==digest(protocol) and r['input_sha256']==plan['cases'][t['case']]['sha256']
    key=t['case']
    (A,b,c,l,u),groups,xopt,opt,cq=instances[key]
    assert r['status']=='completed' and 0<r['wall_ns']<=plan['wall_limit_s']*1e9 and r['cpu_ns']>0
    x=np.asarray(r['x'])
    assert np.isfinite(x).all() and len(x)==len(c)
    err=float(max(abs(A@x-b))/(1+max(abs(b))))
    violation=float(max(0,max(x-u),max(l-x)))
    exact_match=bool(np.array_equal(x,xopt))
    # The identical sorted vertex has the exact objective already computed.
    obj=opt if exact_match else sum(Q(float(v))*p for v,p in zip(x,cq))
    gap=float(abs(obj-opt)/(1+abs(opt)))
    assert max(err,violation,gap,abs(float(obj)-r['value'])/(1+abs(float(opt))))<=1e-7
    cert=r.get('vertex_dual')
    if cert is not None:
        pi=[Q(float(v)) for v in cert]
        # Evaluate the arbitrary multiplier's box upper bound exactly.
        bound=sum(int(t)*v for t,v in zip(b,pi))+sum(max(Q(),v-pi[g]) for v,g in zip(cq,groups))
        assert bound==obj==opt and exact_match
    if t['method']=='formula':
        assert (r['certificate']=='initial_affine_vertex')==proofs[key]['candidate_feasible']
    if t['method']=='native':
        assert 0<r['native_run_cpu_ns']<=r['cpu_ns'] and 0<r['native_run_wall_ns']<=r['wall_ns']
    checks.append(dict(**t,cpu_ms=r['cpu_ns']/1e6,wall_ms=r['wall_ns']/1e6,
        native_run_cpu_ms=r.get('native_run_cpu_ns',0)/1e6 if t['method']=='native' else None,
        native_run_wall_ms=r.get('native_run_wall_ns',0)/1e6 if t['method']=='native' else None,
        objective=r['value'],reference=float(opt),scaled_residual=err,bound_violation=violation,
        relative_gap=gap,exact_sorted_vertex=exact_match,certificate=r.get('certificate'),
        exact_vertex_check=cert is not None,master_solves=r.get('master_solves'),file_sha256=digest(f)))
    trials[key,t['method']].append(r)

summary=[]
for key,case in plan['cases'].items():
    row=dict(case=key,family=case['family'],m=case['shape'][0],n=case['shape'][1],
             first_candidate_feasible=proofs[key]['candidate_feasible'])
    for clock in ('cpu','wall'):
        for method in (*METHODS,'native_run'):
            data=trials[key,'native' if method=='native_run' else method]
            assert sorted(x['trial'] for x in data)==list(range(1,REPEATS+1))
            field=('native_run_' if method=='native_run' else '')+clock+'_ns'
            row[method+'_'+clock+'_ms']=median(x[field] for x in data)/1e6
        for method in ('formula','master'):
            for compare in ('native','native_run','scipy'):
                v=row[f'{method}_{clock}_ms']/row[f'{compare}_{clock}_ms']
                row[f'{method}_vs_{compare}_{clock}']=label(v)
                row[f'{compare}_over_{method}_{clock}']=1/v
    summary.append(row)
    print(key,*[round(row[m+'_cpu_ms'],4) for m in ['formula','master','native','native_run','scipy']],
          round(row['native_over_formula_cpu'],2),round(row['native_run_over_formula_cpu'],2),row['master_vs_native_cpu'])
write('checks.csv',checks)
write('per_input.csv',summary)
save(ROOT/'certificates.json',proofs)
stats=dict(verified=True,unique_cases=len(summary),observations=len(checks),
           exact_vertex_matches=sum(x['exact_sorted_vertex'] for x in checks),
           exact_dual_proofs=sum(x['exact_vertex_check'] for x in checks),
           max_scaled_residual=max(r['scaled_residual'] for r in checks),
           max_bound_violation=max(r['bound_violation'] for r in checks),
           max_objective_error=max(r['relative_gap'] for r in checks),
           results={k:dict(Counter(r[k] for r in summary)) for k in summary[0] if '_vs_' in k},
           protocol=digest(protocol),tables={n:digest(ROOT/n) for n in ('checks.csv','per_input.csv','certificates.json')})
save(ROOT/'validation.json',stats)
print(stats)
