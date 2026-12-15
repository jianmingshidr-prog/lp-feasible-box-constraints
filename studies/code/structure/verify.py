"""Recheck saved inputs, every milestone vector, work counts and paired outcomes. No solver calls."""
from pathlib import Path
from statistics import median
from collections import Counter
import csv, gzip, json
import pilot as p
from pilot import ROOT, F, G, N, H, np, sha, TOL

assert __debug__
plan = json.loads((ROOT/'protocol.json').read_text())
assert p.sources()==plan['source_sha256']
schedule=plan['schedule']
cases={r['name']:r for r in plan['cases']}
assert len(cases)==12 and len(schedule)==60
files={f.name for f in (ROOT/'records').iterdir() if not f.name.startswith('.')}
assert files=={j['run_id']+s for j in schedule for s in ['.json.gz','.npz']}
targets=dict(pct1=.01,pct0_1=.001,pct0_01=.0001)
read=lambda f: json.loads(gzip.decompress(f.read_bytes()))
def write(name,rows):
    with (ROOT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def mid(xs):
    return median(xs) if xs else None
def check_points(X,data,ref):
    A,b,c,l,u=data
    eq=np.max(abs(X@A.T-b),axis=1)/(1+max(abs(b)))
    bv=np.maximum(0,np.maximum(np.max(l-X,axis=1),np.max(X-u,axis=1)))
    gap=abs(X@c-ref)/abs(ref)
    return eq,bv,gap

inputs={}
for name,case in cases.items():
    path=ROOT/'inputs'/(name+'.npz')
    assert sha(path)==case['sha256']
    with np.load(path) as z:
        data=tuple(z[k] for k in 'Abclu')
        A,b,c,l,u=data
        x,pi,ref=z['reference'],z['dual'],float(z['optimum'])
        assert tuple(case['shape'])==A.shape
        assert all(np.allclose(a,o,atol=1e-10,rtol=1e-13) for a,o in zip(data,p.generate(case['family'],case['seed'])))
        d=c-A.T@pi
        ub=float(pi@b+np.maximum(l*d,u*d).sum())
        assert abs(ub-ref)<=abs(ref)*1e-8
        assert max(float(v[0]) for v in check_points(x[None,:],data,ref))<=1e-8
        if case['family'] in p.GROUPS:
            assert np.all(A@np.full(c.size,.5)==b)
            assert abs(np.sort(c.reshape(12,80),axis=1)[:,40:].sum()-ref)<1e-9
        inputs[name]=(data,ref)
for seed in p.SEEDS:
    a,b=[inputs[f'{f}_{seed}'][0] for f in p.GROUPS]
    assert all(np.array_equal(a[k],b[k]) for k in [0,1,3,4])
    assert np.array_equal(np.sort(a[2]),np.sort(b[2]))

rows=[]
checks=[]
milestones=[]
for idx,job in enumerate(schedule,1):
    f=ROOT/'records'/(job['run_id']+'.json.gz')
    row=read(f)
    assert row['sequence']==idx and all(row[k]==v for k,v in job.items())
    assert row['plan_sha256']==sha(ROOT/'protocol.json')
    name=job['name']
    data,ref=inputs[name]
    A,b,c,l,u=data
    m=job['method']
    r=row['result']
    assert r['method']==m and r['reference_objective']==ref
    assert row['input_sha256']==cases[name]['sha256']
    trace=ROOT/'records'/(job['run_id']+'.npz')
    assert row['trace_sha256']==sha(trace)
    with np.load(trace) as t:
        X=t['x']
        kinds=t['kind']
        cpu,wall=t['cpu'],t['wall']
    assert len(X)==len(kinds)==len(cpu)==len(wall)
    assert X.shape[1]==len(c) and np.isfinite(X).all()
    for v,label in [(cpu,'cpu_s'),(wall,'wall_s')]:
        assert np.all(np.diff(v)>=0) and np.all(v>=0) and np.all(v<=r[label]+1e-6)
    eq,bv,gap=check_points(X,data,ref)
    feasible=(eq<=TOL)&(bv<=TOL)&(wall<=plan['wall_limit_s'])
    h=r.get('hybrid_state') or {}
    metrics=r.get('metrics',{})
    if m in (F,G):
        assert np.sum(kinds=='master')==h['master_solves_completed']
        assert np.all(eq<=TOL) and np.all(bv<=TOL)
        assert np.allclose(X[kinds=='master']@c,[a['objective'] for a in h['master_trace']],rtol=1e-9,atol=1e-8)
        if job['start']=='supplied':
            assert np.all(X[0]==.5) and gap[0]>.01
        if m==F:
            assert h['dual_reuse_hits']+h['dual_reuse_fallbacks']==h['dual_reuse_attempts']
    if m==N:
        assert len(X)==metrics['completed_projections']
        assert all(np.array_equal(x,e['x']) for x,e in zip(X,r['projection_trace']))
    if m==H:assert len(X)<=1
    point=r['terminal_point']
    if point:
        xv=np.asarray(point['x'])
        te,tb,tg=[float(v[0]) for v in check_points(xv[None,:],data,ref)]
        accurate=max(te,tb,tg*abs(ref)/(1+abs(ref)))<=TOL
        if r['successful']:
            assert np.allclose(X[-1],xv,rtol=0,atol=1e-10)
    else:
        te=tb=tg=None
        accurate=False
    assert r['successful']==(r['solver_status']=='completed' and accurate)
    rec=dict(instance=name,family=cases[name]['family'],method=m,start=job['start'],status=r['status'],
             success=r['successful'],cpu_s=r['cpu_s'],wall_s=r['wall_s'],objective=point and point['objective'],
             optimum=ref,scaled_eq=te,bound_error=tb,relative_error=tg,observations=len(X),
             masters=h.get('master_solves_completed'),safeguards=h.get('algorithm4_calls'),
             reuse_hits=h.get('dual_reuse_hits'),fallbacks=h.get('dual_reuse_fallbacks'),
             projections=metrics.get('completed_projections'),wolfe_major=metrics.get('completed_wolfe_major'),
             wolfe_minor=metrics.get('completed_wolfe_minor'),projection_wall_s=metrics.get('projection_wall_s'),
             error=r['error'])
    for label,tol in targets.items():
        hits=np.flatnonzero(feasible & (gap<=tol))
        j=int(hits[0]) if len(hits) else None
        rec[label+'_cpu_s']=float(cpu[j]) if j is not None else None
        rec[label+'_wall_s']=float(wall[j]) if j is not None else None
        rec[label+'_index']=j
        if j is not None:
            milestones.append(dict(run_id=job['run_id'],target=tol,point_index=j,point_kind=kinds[j],
                actual_gap=gap[j],scaled_eq=eq[j],bound_error=bv[j],cpu_s=cpu[j],wall_s=wall[j]))
    if r['successful']:assert rec['pct0_01_cpu_s'] is not None
    rows.append(rec)
    if job['start']=='supplied' and m==F:
        # With a uniform half start the initial active box vertices are 0 and 1.
        # Equal row lengths make the minimum-norm equality multiplier mean(c) in every row.
        pi=np.full(len(b),float(np.mean(c)))
        d=c-A.T@pi
        candidate=(d>0).astype(float)
        excess=float(max(abs(A@candidate-b)))
        bound=float(pi@b+np.maximum(d,0).sum())
        exact_first=excess==0 and abs(bound-c@candidate)<1e-8 and abs(bound-ref)<1e-8
        observed=np.max(abs(X[2]-candidate))<1e-8
        assert h['initial_pool_size']==2 and h['support_trace'][0]['dual_reuse']['used'] is False
        assert r['column_append_trace'][0]['kind']=='geometric'
        if exact_first:assert observed
        checks.append(dict(instance=name,mean_cost=c.mean(),max_quota_error=excess,
            candidate_objective=float(candidate@c),box_dual_upper=bound,certified_optimum=ref,
            first_candidate_feasible_and_optimal=exact_first,second_master_equals_candidate=observed,
            master_count=h['master_solves_completed'],first_optimal_master=next((k+1 for k,v in enumerate(gap[kinds=='master']) if v<=1e-9),None),
            first_optimal_cpu_s=next((float(cpu[j]) for j in np.flatnonzero(feasible & (gap<=1e-9))),None)))
write('per_run.csv',rows)
write('milestones.csv',milestones)
write('quota_check.csv',checks)
bykey={(r['instance'],r['method'],r['start']):r for r in rows}
pairs=[]
for family in p.FAMILIES:
    jobs=[(F,'standard',m,'standard') for m in (G,N,H)]
    if family in p.GROUPS:
        jobs += [(F,'supplied',G,'supplied'),(F,'supplied',F,'standard'),
                 (G,'supplied',G,'standard'),(F,'supplied',N,'standard'),(F,'supplied',H,'standard')]
    for a,ia,b,ib in jobs:
        ab=[(bykey[k,a,ia],bykey[k,b,ib]) for k in sorted(cases) if cases[k]['family']==family]
        for endpoint in [*targets,'final']:
            if b==H and endpoint!='final':continue
            entry=dict(family=family,method=a,start=ia,comparator=b,other_start=ib,endpoint=endpoint)
            for clock in ['cpu_s','wall_s']:
                def value(q):
                    if endpoint=='final':return q[clock] if q['success'] else None
                    return q[endpoint+'_'+clock]
                times=[(value(i),value(j)) for i,j in ab]
                ratios=[x/y for x,y in times if x is not None and y is not None]
                entry.update(attempts=len(ab),hits=sum(x is not None for x,y in times),
                             other_hits=sum(y is not None for x,y in times),common=len(ratios))
                entry[clock+'_wins']=sum(q<1 for q in ratios)
                entry[clock+'_ratio']=mid(ratios)
                entry[clock+'_median']=mid([x for x,y in times if x is not None])
                entry['other_'+clock+'_median']=mid([y for x,y in times if y is not None])
            pairs.append(entry)
write('paired.csv',pairs)
summary=dict(verified=True,run_count=len(rows),lp_count=len(cases),checked_points=sum(r['observations'] for r in rows),
    statuses=dict(Counter(r['status'] for r in rows)),protocol_sha256=sha(ROOT/'protocol.json'),
    outputs={n:sha(ROOT/n) for n in ('per_run.csv','milestones.csv','paired.csv','quota_check.csv')})
print(summary)
p.D.save(ROOT/'verification.json',summary)
