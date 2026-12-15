"""Fresh, serial comparison. Run 'prepare', 'run', then verify.py."""
from pathlib import Path
import sys, json, random, time, platform, hashlib, os
ROOT=Path(__file__).resolve().parent
sys.dont_write_bytecode=True
sys.path.insert(0,str(ROOT/'experiments/dual_reuse_v4'))
import fastpath as F
P,B,H,np=F.P,F.P.B,F.H,F.np
from scipy.sparse import csc_matrix
from vertex_test import certificate
LIMIT=60.
REPEATS=3
METHODS=('formula','master','native','scipy')
CASES=[(f,i) for f in ('equal','unequal') for i in (272001,272002,272003)]
CASES += [('swap',272001),('shuffle',272002)]

def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()

def sources():
    return {str(p.relative_to(ROOT)):digest(p) for p in
            [ROOT/'compare.py',*sorted((ROOT/'experiments').rglob('*.py'))]}

def save(path,obj):
    tmp=path.with_suffix('.pending')
    tmp.write_text(json.dumps(B_safe(obj),indent=2,allow_nan=False)+'\n')
    tmp.replace(path)

def B_safe(obj):
    if isinstance(obj,np.ndarray):return obj.tolist()
    if isinstance(obj,np.generic):return obj.item()
    if isinstance(obj,dict):return {k:B_safe(v) for k,v in obj.items()}
    if isinstance(obj,(tuple,list)):return [B_safe(v) for v in obj]
    return obj

def generate(family,seed):
    rng=np.random.default_rng(seed)
    sizes=(np.arange(68,92,2)*4 if family=='unequal' else np.full(12,80))
    A=np.repeat(np.eye(len(sizes)),sizes,axis=1)
    c=np.concatenate([rng.permutation(np.r_[rng.uniform(.25,.75,k//2),
                           rng.uniform(1.25,1.75,k//2)]) for k in sizes])
    if family=='swap':
        i=np.flatnonzero((A[0]==1)&(c>1))[0]
        j=np.flatnonzero((A[1]==1)&(c<1))[0]
        c[i],c[j]=c[j],c[i]
    if family=='shuffle':c=rng.permutation(c)
    return A,sizes/2,c,np.zeros(c.size),np.ones(c.size)

def prepare():
    assert not (ROOT/'protocol.json').exists() and not (ROOT/'runs').exists()
    (ROOT/'inputs').mkdir(exist_ok=True)
    cases={}
    for family,seed in CASES:
        key=f'{family}_{seed}'
        data=generate(family,seed)
        file=ROOT/'inputs'/(key+'.npz')
        np.savez_compressed(file,**dict(zip('Abclu',data)))
        cases[key]=dict(family=family,seed=seed,shape=data[0].shape,sha256=digest(file))
    rng=random.Random(272014)
    tasks=[]
    for trial in range(1,REPEATS+1):
        names=list(cases)
        rng.shuffle(names)
        for key in names:
            i=(list(cases).index(key)+trial-1)%len(METHODS)
            for method in METHODS[i:]+METHODS[:i]:
                tasks.append(dict(case=key,trial=trial,method=method,id=f'{key}_{trial}_{method}'))
    assert len(tasks)==len(set(t['id'] for t in tasks))==96
    plan=dict(prepared_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),source_sha256=sources(),
       cases=cases,schedule=tasks,wall_limit_s=LIMIT,threads=1,clock='process_time_ns primary, perf_counter_ns secondary',
       design='Prospective targeted test after a 12-LP exploratory study. Three fresh seeds per balanced shape and two paired controls. Repeats do not increase the number of LPs.',
       criterion='Median of three full CPU times per LP for each method. Compare those medians. Less than 0.95 wins, 0.95 through 1.05 counts as close, over 1.05 loses. Also report wall and native run-only.',
       checks='Require normal return, independent feasibility and objective at 1e-7. Verify any early certificate using exact arithmetic after timing.',
       formula='Automatic midpoint and closed-form initial two-column affine direction. Exact sufficient vertex test. Continue to checked master method otherwise.',
       master='Automatic midpoint, ordinary persistent restricted master, checked box candidates on geometric and dual paths. Phase I if midpoint is infeasible.',
       native='SciPy bundled HiGHS, fresh solver, one thread, default solver/presolve, feasibility tolerances 1e-9, prebuilt sparse HighsLp. Include options, passModel, run, extracting full x and objective. Also time run alone.',
       scipy_method='Same highs-ds call and options as paper. Include bounds packaging and result extraction.',
       hardware=platform.platform(),python=sys.version,numpy=np.__version__,scipy=B.scipy.__version__,
       highs=H._Highs().version(),thread_env={k:os.getenv(k) for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS')})
    save(ROOT/'protocol.json',plan)
    print('Plan',digest(ROOT/'protocol.json'),len(tasks),plan['hardware'],plan['highs'])

def native_model(data):
    A,b,c,l,u=data
    matrix=csc_matrix(A)
    lp=H.HighsLp()
    lp.num_row_,lp.num_col_=A.shape
    lp.col_cost_,lp.col_lower_,lp.col_upper_=-c,l,u
    lp.row_lower_,lp.row_upper_=b,b
    lp.a_matrix_.format_=H.MatrixFormat.kColwise
    lp.a_matrix_.start_=matrix.indptr
    lp.a_matrix_.index_=matrix.indices
    lp.a_matrix_.value_=matrix.data
    return lp

def native(lp):
    h=H._Highs()
    for name,val in dict(output_flag=False,threads=1,parallel='off',time_limit=LIMIT,
                         primal_feasibility_tolerance=1e-9,dual_feasibility_tolerance=1e-9).items():
        P.require_ok(h.setOptionValue(name,val),name)
    P.require_ok(h.passModel(lp),'passModel')
    w=time.perf_counter_ns()
    t=time.process_time_ns()
    code=h.run()
    cpu=time.process_time_ns()-t
    wall=time.perf_counter_ns()-w
    P.require_ok(code,'native solve')
    if h.getModelStatus()!=H.HighsModelStatus.kOptimal:raise RuntimeError(str(h.getModelStatus()))
    sol=h.getSolution()
    if not sol.value_valid:raise RuntimeError('invalid HiGHS point')
    x=np.asarray(sol.col_value)
    return x,-h.getObjectiveValue(),dict(native_run_cpu_ns=cpu,native_run_wall_ns=wall)

def feasible(data,use_formula):
    A,b,c,l,u=data
    mid=l+(u-l)*0.5
    mid_ok=bool(np.array_equal(A@mid,b))
    if use_formula and mid_ok:
        width=u-l
        h=A@width
        norm2=h@h
        if np.isfinite(norm2) and norm2>0:
            pi=((c@width)/norm2)*h
            v=B.box_vertex(c-A.T@pi,l,u)
            proof=certificate(A,b,c,l,u,pi,v)
            if proof is not None:
                return v,float(c@v),dict(certificate='initial_affine_vertex',vertex_dual=proof,
                                         midpoint=True,master_solves=0)
    rec=P.Recorder(data,None)
    old=P.PersistentMaster,P.G.geometric_direction,P.SUPPLIED_FEASIBLE_START
    P.PersistentMaster,P.G.geometric_direction=F.BasisMaster,F.fast_geometry
    P.SUPPLIED_FEASIBLE_START=mid if mid_ok else None
    try:
        x=P.solve(data,rec,'affine',check_vertex=True)
        s=rec.state
        return x,float(c@x),dict(certificate=s['certificate'],vertex_dual=s.get('vertex_dual'),
                                  midpoint=mid_ok,master_solves=s['master_solves_completed'],
                                  safeguards=s['algorithm4_calls'],reuse_hits=s.get('dual_reuse_hits',0))
    finally:
        P.PersistentMaster,P.G.geometric_direction,P.SUPPLIED_FEASIBLE_START=old

def observe(method,data,lp):
    x=value=None
    extra={}
    status='completed'
    error=''
    old=B.DEADLINE
    w=time.perf_counter_ns()
    t=time.process_time_ns()
    B.DEADLINE=w*1e-9+LIMIT
    try:
        if method in ('master','formula'):
            x,value,extra=feasible(data,method=='formula')
        elif method=='native':
            x,value,extra=native(lp)
        elif method=='scipy':
            A,b,c,l,u=data
            r=B.lp(-c,A,b,list(zip(l,u)))
            x,value=r.x,-r.fun
        else:raise ValueError(method)
    except Exception as exc:
        status='failure'
        error=str(exc)
    finally:
        cpu=time.process_time_ns()-t
        wall=time.perf_counter_ns()-w
        B.DEADLINE=old
    if wall>LIMIT*1e9:status='time_limit'
    return dict(status=status,error=error,cpu_ns=cpu,wall_ns=wall,x=x,value=value,**extra)

def run():
    path=ROOT/'protocol.json'
    plan=json.loads(path.read_text())
    assert sources()==plan['source_sha256']
    out=ROOT/'runs'
    out.mkdir(exist_ok=True)
    # Tiny warm-ups exercise both the early return and ordinary fallback.
    for data in [(np.array([[1.,1.,1.,1.]]),np.array([2.]),np.array([.1,.2,1.4,1.5]),np.zeros(4),np.ones(4)),
                 (np.array([[1.,-2.]]),np.zeros(1),np.array([2.,1.]),np.zeros(2),np.ones(2))]:
        for method in METHODS:
            r=observe(method,data,native_model(data))
            if r['status']!='completed' or abs(r['value']-(2.9 if len(data[2])==4 else 2.5))>1e-8:
                raise RuntimeError((method,r))
    for i,task in enumerate(plan['schedule'],1):
        target=out/(task['id']+'.json')
        if target.exists():
            assert json.loads(target.read_text())['protocol_sha256']==digest(path)
            continue
        f=ROOT/'inputs'/(task['case']+'.npz')
        assert digest(f)==plan['cases'][task['case']]['sha256']
        with np.load(f) as z:data=tuple(z[k] for k in 'Abclu')
        lp=native_model(data) if task['method']=='native' else None
        r=observe(task['method'],data,lp)
        save(target,dict(**task,order=i,protocol_sha256=digest(path),input_sha256=digest(f),**r))
        print(i,task['id'],r['status'],round(r['cpu_ns']/1e6,3),r.get('certificate',''),r['error'],flush=True)

if __name__=='__main__':
    if sys.argv[1:]==['prepare']:prepare()
    elif sys.argv[1:]==['run']:run()
    else:raise SystemExit('Use prepare or run.')
