"""Serial exploratory study. Run prepare once, then run and verify in this folder."""
import gzip
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import sys
import time

ROOT = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT/'experiments/dual_reuse_v4'))
import driver as D
B, P, np = D.B, D.P, D.np
F, G, N, H = 'lp_feasible_reuse', 'persistent_dual', 'lp_newton', 'direct_highs'
LIMIT = 60.
SEEDS = [271401, 271402, 271403]
FAMILIES = ['wide', 'medium', 'balanced', 'shuffled']
GROUPS = ['balanced', 'shuffled']
TARGETS = [0.01, 0.001, 0.0001]
TOL = 1e-7


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sources():
    files = [ROOT/'pilot.py', *sorted((ROOT/'experiments').rglob('*.py'))]
    return {str(f.relative_to(ROOT)): sha(f) for f in files}


def generate(family, seed):
    if family in ('wide', 'medium'):
        m, n = (5, 500) if family == 'wide' else (50, 350)
        return B.generate('fhyz2009', m, n, seed + (100 if family == 'medium' else 0))
    m, width = 12, 80
    rng = np.random.default_rng(seed)
    A = np.repeat(np.eye(m), width, axis=1)
    c = np.vstack([rng.permutation(np.r_[rng.uniform(.25, .75, width//2),
                                          rng.uniform(1.25, 1.75, width//2)]) for _ in range(m)]).ravel()
    if family == 'shuffled':
        c = rng.permutation(c)
    return A, np.full(m, width/2), c, np.zeros(c.size), np.ones(c.size)


def certificate(data, family):
    A, b, c, l, u = data
    if family in GROUPS:
        costs = c.reshape(len(b), -1)
        ordered = np.sort(costs, axis=1)
        k = costs.shape[1]//2
        pi = (ordered[:, k-1]+ordered[:, k])/2
        x = (costs > pi[:, None]).astype(float).ravel()
        source = 'group order statistics'
    else:
        r = B.linprog(-c, A_eq=A, b_eq=b, bounds=list(zip(l, u)), method='highs-ipm',
                      options=dict(B.LP_OPTIONS, ipm_optimality_tolerance=1e-10))
        assert r.success
        pi, x = -r.eqlin.marginals, r.x
        source = 'untimed IPM with primal and box-dual checks'
    d = c-A.T@pi
    upper = pi@b + d@np.where(d>0, u, l)
    obj = c@x
    assert abs(obj)>1 and abs(upper-obj) <= 1e-8*abs(obj)
    assert max(abs(A@x-b))/(1+max(abs(b))) < 1e-8
    assert max(max(l-x),max(x-u)) <= 1e-8
    return dict(reference=x, dual=pi, optimum=obj, upper=upper), source


def prepare():
    if (ROOT/'protocol.json').exists() or (ROOT/'records').exists():
        raise RuntimeError('Use a fresh copy for a new study')
    (ROOT/'inputs').mkdir(exist_ok=True)
    cases = []
    for family in FAMILIES:
        for seed in SEEDS:
            data = generate(family, seed)
            proof, source = certificate(data, family)
            name = f'{family}_{seed}'
            path = ROOT/'inputs'/(name+'.npz')
            np.savez_compressed(path, **dict(zip('Abclu', data)), **proof)
            cases.append(dict(name=name, family=family, seed=seed, shape=data[0].shape,
                              generator_seed=seed+(100 if family=='medium' else 0),
                              sha256=sha(path), reference=source))
    random.Random(271214).shuffle(cases)
    schedule = []
    group_no = 0
    for i, case in enumerate(cases):
        methods = [F, G, N, H]
        methods = methods[i%4:]+methods[:i%4]
        tasks = [(m, 'standard') for m in methods]
        if case['family'] in GROUPS:
            extra = [(m,'supplied') for m in ([F,G] if group_no%2==0 else [G,F])]
            tasks = extra+tasks if group_no%4 in (0,3) else tasks+extra
            group_no += 1
        for method, start in tasks:
            schedule.append(dict(name=case['name'], method=method, start=start,
                                 run_id=case['name']+'__'+start+'__'+method))
    assert len(schedule)==len(set(j['run_id'] for j in schedule))==60
    meta = dict(frozen_utc=D.utc(), study='exploratory, one observation per method and start per LP',
                cases=cases, schedule=schedule, source_sha256=sources(), wall_limit_s=LIMIT,
                families=dict(wide='FHYZ m=5 n=500', medium='FHYZ m=50 n=350',
                    balanced='12 groups of 80, select 40 per group, 40 low and 40 high profits in each',
                    shuffled='same constraints and profit multiset, uniformly permuted across groups'),
                supplied_start='All coordinates 0.5, verified and decomposed by both persistent methods. Standard methods retain their usual initialization.',
                order='Shuffle case blocks using seed 271214. Rotate four standard methods. Alternate supplied-start pairs.',
                endpoints='Final normal accurate return and first observed feasible point at each relative objective gap. CPU primary and wall secondary. Failed solves remain in denominators.',
                target_gaps=TARGETS, target_denominator='absolute optimum', feasibility_tol=TOL,
                final_gap='absolute error/(1+absolute optimum) <= 1e-7',
                observation='After phase I or supplied-start checks, accepted masters, and completed Newton projections. Direct HiGHS final return only. No gap feedback to solvers.',
                analysis='By family and start, report paired median time ratios among joint hits, wins and misses. Compare supplied with standard for each persistent method. Record Wolfe work and guard counts.',
                environment=dict(system=platform.platform(), python=sys.version, numpy=np.__version__,
                                 scipy=B.scipy.__version__, highs=P.H._Highs().version(),
                                 threads={k:os.environ.get(k) for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS')}))
    D.save(ROOT/'protocol.json', meta)
    print(meta['environment'], sha(ROOT/'protocol.json'), len(schedule), flush=True)


def observe(data, method, start, ref):
    samples = []
    master, decompose, project = P.Recorder.master, B.decompose, B.wolfe_project
    def sample(kind, x):
        wall, cpu = time.perf_counter(), time.process_time()
        samples.append((kind, wall-(B.DEADLINE-LIMIT), cpu-B.PILOT_CPU_START, x.copy()))
    def initial(x,l,u):
        sample('initial',x)
        return decompose(x,l,u)
    def accepted(self,x,weights,V,gamma):
        master(self,x,weights,V,gamma)
        sample('master',x)
    def projected(*args,**kwargs):
        result = project(*args,**kwargs)
        sample('projection',result[0])
        return result
    P.SUPPLIED_FEASIBLE_START = np.full(len(data[2]), .5) if start=='supplied' else None
    B.decompose, P.Recorder.master, B.wolfe_project = initial, accepted, projected
    try:
        r = D.observe(data, method, LIMIT, ref)
    finally:
        B.decompose, P.Recorder.master, B.wolfe_project = decompose, master, project
        P.SUPPLIED_FEASIBLE_START = None
    if method==H and r['terminal_point']:
        samples.append(('return', r['wall_s'], r['cpu_s'],np.array(r['terminal_point']['x'])))
    if method in (F,G):
        assert sum(s[0]=='master' for s in samples)==r['hybrid_state']['master_solves_completed']
    if method==N:
        assert len(samples)==r['metrics']['completed_projections']
    return r, samples


def run():
    path = ROOT/'protocol.json'
    plan = json.loads(path.read_text())
    assert sources()==plan['source_sha256']
    cases = {r['name']:r for r in plan['cases']}
    out = ROOT/'records'
    out.mkdir(exist_ok=True)
    tiny = (np.array([[1., -2.]]),np.zeros(1),np.array([2.,1.]),np.zeros(2),np.ones(2))
    for method in (F,G,N,H):
        r, _ = observe(tiny,method,'standard',2.5)
        assert r['successful']
    for i, job in enumerate(plan['schedule'],1):
        dest = out/(job['run_id']+'.json.gz')
        trace = out/(job['run_id']+'.npz')
        if dest.exists():
            row=json.loads(gzip.decompress(dest.read_bytes()))
            assert row['plan_sha256']==sha(path) and row['trace_sha256']==sha(trace)
            continue
        input_path = ROOT/'inputs'/(job['name']+'.npz')
        assert sha(input_path)==cases[job['name']]['sha256']
        with np.load(input_path) as z:
            data=tuple(z[k] for k in 'Abclu')
            ref=float(z['optimum'])
        started=D.utc()
        r,samples=observe(data,job['method'],job['start'],ref)
        ended=D.utc()
        np.savez_compressed(trace,kind=np.array([s[0] for s in samples]),wall=np.array([s[1] for s in samples]),
                            cpu=np.array([s[2] for s in samples]),x=np.array([s[3] for s in samples]).reshape(-1,len(data[2])))
        row=dict(**job,sequence=i,plan_sha256=sha(path),trace_sha256=sha(trace),
                 input_sha256=sha(input_path),started=started,ended=ended,result=r)
        tmp=dest.with_suffix('.tmp')
        tmp.write_bytes(gzip.compress(json.dumps(D.M.json_safe(row),allow_nan=False).encode(),compresslevel=4))
        tmp.replace(dest)
        print(i, job['run_id'], r['status'], round(r['cpu_s'],5),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['prepare']: prepare()
    elif sys.argv[1:]==['run']: run()
    else: raise SystemExit('Use prepare or run')
