#!/usr/bin/env python3
"""Reproducible prototypes for the Block LP-Feasible studies; no MATLAB prototype timings reused."""
from pathlib import Path
import os, sys
HERE=Path(__file__).resolve().parent
if (HERE/'.deps').exists(): sys.path.insert(0,str(HERE/'.deps'))
# Set before numpy import. HiGHS receives its own single-thread option below.
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[name]='1'
import argparse, csv, hashlib, json, platform, time, warnings
import numpy as np
import scipy
from scipy.optimize import linprog
from scipy.linalg import null_space
warnings.filterwarnings('ignore', message='Unrecognized options detected')
DEADLINE=None
TIME_LIMIT_S=60.0
def check_deadline():
    if DEADLINE is not None and time.perf_counter()>=DEADLINE: raise TimeoutError('60-second wall time limit')

LP_OPTIONS={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9,'threads':1}


def lp(c,A,b,bounds):
    check_deadline()
    opts=dict(LP_OPTIONS)
    if DEADLINE is not None: opts['time_limit']=max(.001,DEADLINE-time.perf_counter())
    r=linprog(c,A_eq=A,b_eq=b,bounds=bounds,method='highs-ds',options=opts)
    check_deadline()
    if not r.success: raise RuntimeError(f'LP status {r.status}: {r.message}')
    return r


def box_vertex(d,l,u,minimize=False):
    return np.where(d<0,u,l) if minimize else np.where(d>0,u,l)


def decompose(x,l,u):
    """Threshold decomposition; at most n+1 box vertices, deterministic ties."""
    t=np.divide(x-l,u-l,out=np.zeros_like(x),where=u>l)
    t=np.clip(t,0,1)
    levels=np.unique(np.r_[0.,t,1.])
    vertices=[]; weights=[]
    for a,b in zip(levels[:-1],levels[1:]):
        if b>a:
            vertices.append(np.where(t>=(a+b)/2,u,l)); weights.append(b-a)
    V=np.column_stack(vertices); w=np.array(weights)
    assert np.max(np.abs(V@w-x))<1e-7
    return V,w


def affine_min(P):
    if P.shape[1]==1: return P[:,0].copy(),np.ones(1)
    D=P[:,1:]-P[:,[0]]
    coeff=np.linalg.lstsq(D,-P[:,0],rcond=1e-12)[0]
    lam=np.r_[1-coeff.sum(),coeff]
    return P@lam,lam


def compress(V,w,A,c):
    """Reduce optimal support on [AV;1]; complementary slackness preserves cost."""
    ix=np.flatnonzero(w>1e-11)
    W=V[:,ix].copy(); z=w[ix].copy(); z/=z.sum()
    while True:
        H=np.vstack((A@W,np.ones(W.shape[1])))
        N=null_space(H,rcond=1e-11)
        if N.shape[1]==0: break
        h=N[:,0]
        if not np.any(h>1e-12): h=-h
        positive=h>1e-12
        theta=np.min(z[positive]/h[positive]); z-=theta*h
        keep=z>1e-10; W=W[:,keep]; z=z[keep]; z/=z.sum()
    return W,z


def hybrid(A,b,c,l,u,maxiter=10000,use_geometry=True):
    m,n=A.shape; start=time.process_time()
    # A generic phase I LP is included in all reported Hybrid times.
    phase=lp(np.r_[np.zeros(n),np.ones(2*m)],np.hstack((A,np.eye(m),-np.eye(m))),b,list(zip(l,u))+[(0,None)]*(2*m))
    if phase.fun>1e-8*(1+np.linalg.norm(b,1)): raise RuntimeError('positive phase I residual')
    x0=phase.x[:n]
    V,weights=decompose(x0,l,u)
    init_time=time.process_time()-start
    seen={v.tobytes() for v in V.T}
    M=np.vstack((A,c)); U=float(c@box_vertex(c,l,u))+1.; q=np.r_[b,U]
    counts={'geometric_additions':0,'dual_additions':0,'zero_gain_additions':0,
            'master_solves':0,'max_iterate_residual':0.,'max_iterate_bound_violation':0.,'initial_pool':V.shape[1],'initialization_cpu_s':init_time}
    history=[]
    def solve():
        counts['master_solves']+=1
        r=lp(-(c@V),np.vstack((A@V,np.ones(V.shape[1]))),np.r_[b,1.],(0,None))
        x=V@r.x
        err=float(np.max(abs(A@x-b))/(1+np.max(abs(b))))
        bound=float(max(0,np.max(l-x),np.max(x-u)))
        counts['max_iterate_residual']=max(counts['max_iterate_residual'],err)
        counts['max_iterate_bound_violation']=max(counts['max_iterate_bound_violation'],bound)
        if err>1e-7 or bound>1e-7: raise RuntimeError('restricted solution feasibility failure')
        return r
    res=solve(); gamma=-res.fun
    for iteration in range(maxiter):
        check_deadline()
        S,w=compress(V,res.x,A,c)
        P=M@S-q[:,None]
        v,_=affine_min(P)
        cand=box_vertex(M.T@v,l,u,minimize=True)
        gap=float(v@v-v@(M@cand-q))
        scale=1.+float(v@v)
        # A geometric certificate requires the correct orientation on L.
        geometric_bound=float('inf')
        if v[-1]<-1e-12:
            pi_geom=-v[:-1]/v[-1]; d_geom=c-A.T@pi_geom
            geometric_bound=float(pi_geom@b+d_geom@box_vertex(d_geom,l,u))
        if use_geometry and geometric_bound-gamma<=1e-8*(1+abs(gamma)):
            counts.update(iterations=iteration+1,pool_size=V.shape[1],certificate='geometric',certified_objective_gap=max(0,geometric_bound-gamma))
            return V@res.x,counts,history
        oldgamma=gamma
        if use_geometry and cand.tobytes() not in seen:
            V=np.column_stack((V,cand)); seen.add(cand.tobytes()); counts['geometric_additions']+=1
            res=solve(); gamma=-res.fun
            gain=gamma-oldgamma
            counts['zero_gain_additions']+=int(gain<=1e-9*(1+abs(gamma)))
            history.append({'kind':'geometric','objective':gamma,'gain':gain,'pool':V.shape[1]})
            if gain>1e-9*(1+abs(gamma)): continue
        # Safeguard uses the full retained pool and never discards priced columns.
        while True:
            dual=-np.asarray(res.eqlin.marginals)
            pi,alpha=dual[:-1],dual[-1]
            d=c-A.T@pi; cand=box_vertex(d,l,u)
            rc=float(d@cand-alpha)
            upper=float(pi@b+d@cand)
            if upper-gamma<=1e-8*(1+abs(gamma)):
                counts.update(iterations=iteration+1,pool_size=V.shape[1],certificate='dual',certified_objective_gap=max(0,upper-gamma))
                return V@res.x,counts,history
            if cand.tobytes() in seen: raise RuntimeError(f'dual repeated column, reduced cost {rc}')
            V=np.column_stack((V,cand)); seen.add(cand.tobytes()); counts['dual_additions']+=1
            before=gamma; res=solve(); gamma=-res.fun; gain=gamma-before
            counts['zero_gain_additions']+=int(gain<=1e-9*(1+abs(gamma)))
            history.append({'kind':'dual','objective':gamma,'gain':gain,'pool':V.shape[1]})
            if gamma>oldgamma+1e-9*(1+abs(gamma)): break
            if counts['master_solves']>=maxiter: raise RuntimeError('hybrid master iteration limit')
    raise RuntimeError('hybrid outer iteration limit')


def wolfe_project(M,q,l,u,V=None,weights=None,maxiter=20000):
    if V is None:
        V=box_vertex(M.T@(-q),l,u,minimize=True)[:,None]; weights=np.ones(1)
    else:
        V=V.copy(); weights=weights.copy()
    minor=0; calls=0
    # Stabilize any warm-start support for the new projection center.
    for major in range(maxiter):
        check_deadline()
        while True:
            check_deadline()
            P=M@V-q[:,None]
            y,a=affine_min(P)
            if np.min(a)>=-1e-12:
                weights=np.maximum(a,0); weights/=weights.sum()
                keep=weights>1e-13; V=V[:,keep]; weights=weights[keep]; weights/=weights.sum()
                z=(M@V-q[:,None])@weights
                break
            neg=a<0
            theta=np.min(weights[neg]/(weights[neg]-a[neg]))
            weights=(1-theta)*weights+theta*a
            keep=weights>1e-12
            if not np.any(keep): raise RuntimeError('Wolfe empty support')
            V=V[:,keep]; weights=weights[keep]; weights/=weights.sum(); minor+=1
            if minor>maxiter: raise RuntimeError('Wolfe minor iteration limit')
        x=box_vertex(M.T@z,l,u,minimize=True); p=M@x-q; calls+=1
        gap=float(z@z-z@p)
        roundoff=100*np.finfo(float).eps*(1+np.linalg.norm(z))*(1+np.linalg.norm(p)+np.linalg.norm(q)+np.linalg.norm(M,ord='fro')*np.linalg.norm(V@weights))
        gap_tolerance=max(1e-10*(1+float(z@z)),roundoff)
        if np.linalg.norm(z,np.inf)<=1e-10*(1+np.linalg.norm(q,np.inf)) or gap<=gap_tolerance:
            return V@weights,V,weights,{'wolfe_major':major+1,'wolfe_minor':minor,'oracle_calls':calls,'projection_gap':gap}
        if any(np.array_equal(x,t) for t in V.T):
            # Return a numerical failure rather than silently claiming a certificate.
            raise RuntimeError(f'Wolfe repeated oracle column, gap={gap:.3g}')
        V=np.column_stack((V,x)); weights=np.r_[weights,0.]
    raise RuntimeError('Wolfe major iteration limit')


def lp_newton(A,b,c,l,u,maxiter=1000):
    M=np.vstack((A,c)); gamma=float(c@box_vertex(c,l,u)); V=None; weights=None
    counts={'wolfe_major':0,'wolfe_minor':0,'oracle_calls':0}
    history=[]
    for k in range(maxiter):
        check_deadline()
        q=np.r_[b,gamma]
        x,V,weights,stat=wolfe_project(M,q,l,u,V,weights)
        for key in counts: counts[key]+=stat[key]
        residual=M@x-q
        history.append({'iteration':k,'gamma':gamma,'projection_norm':float(np.linalg.norm(residual))})
        if np.linalg.norm(residual,np.inf)<=1e-8*(1+np.linalg.norm(q,np.inf)):
            counts.update(iterations=k+1,pool_size=V.shape[1],certificate='projection')
            return x,counts,history
        delta=gamma-float(c@x)
        if delta<=0: raise RuntimeError('Newton nonpositive denominator')
        pi=residual[:-1]/delta
        d=c-A.T@pi
        gamma_new=float(pi@b+d@box_vertex(d,l,u))
        if gamma_new>=gamma-1e-12*(1+abs(gamma)): raise RuntimeError('Newton numerical stagnation')
        gamma=gamma_new
    raise RuntimeError('Newton iteration limit')


def generate(family,m,n,seed):
    rng=np.random.default_rng(seed)
    if family=='fhyz2009':
        A=rng.uniform(0,1,(m,n)); c=rng.uniform(-.5,.5,n); x=rng.uniform(0,10,n)
        b=A@x; l=np.zeros(n); u=np.full(n,10.)
    elif family=='dense_feasible':
        A=rng.uniform(-1,1,(m,n)); c=rng.uniform(-1,1,n); x=rng.uniform(-1,1,n)
        b=A@x; l=-np.ones(n); u=np.ones(n)
    elif family=='designed_degenerate':
        assert n==4*m
        A=np.zeros((m,n))
        for i in range(m): A[i,4*i:4*i+4]=[1,-2,1,-2]
        c=rng.uniform(.5,1.5,n); b=np.zeros(m); l=np.zeros(n); u=np.ones(n)
    elif family=='degenerate':
        # Repeated columns and integer right-hand side induce structural degeneracy.
        half=(n+1)//2
        core=rng.integers(-2,3,(m,half)).astype(float)
        A=np.column_stack((core,core))[:,:n]
        c=rng.integers(-2,3,n).astype(float)
        l=np.zeros(n); u=np.ones(n)
        b=A@rng.integers(0,2,n)
    else: raise ValueError(family)
    return A,b,c,l,u


def measure(method,data):
    global DEADLINE
    t=time.perf_counter(); cpu=time.process_time(); DEADLINE=t+TIME_LIMIT_S
    try:
        x,counts,history=method(*data)
        return x,counts,history,time.process_time()-cpu,time.perf_counter()-t,''
    except Exception as exc:
        return None,{},[],time.process_time()-cpu,time.perf_counter()-t,str(exc)
    finally:
        DEADLINE=None


def verify_small():
    cases=[]
    # R1 worked example; optimum (0,1), value 2.
    cases.append((np.array([[1.,1.]]),np.array([1.]),np.array([1.,2.]),-np.ones(2),np.ones(2)))
    # Zero cost, redundant equalities, fixed variables, and singleton feasibility.
    cases.append((np.array([[1.,1.,0.],[2.,2.,0.]]),np.array([1.,2.]),np.zeros(3),np.zeros(3),np.array([1.,1.,0.])))
    cases.append((np.array([[1.,-2.]]),np.array([0.]),np.array([2.,1.]),np.zeros(2),np.ones(2)))
    cases.append((np.array([[1.,1.]]),np.array([3.]),np.array([2.,-1.]),np.array([1.,2.]),np.array([1.,2.])))
    cases.append((np.eye(3),np.array([0.,1.,.5]),np.array([3.,-1.,2.]),np.zeros(3),np.ones(3)))
    for seed in range(20): cases.append(generate('degenerate',3,8,seed))
    try:
        hybrid(np.array([[1.]]),np.array([2.]),np.array([1.]),np.array([0.]),np.array([1.]))
    except RuntimeError as exc:
        assert 'phase I' in str(exc)
    else: raise AssertionError('infeasible Phase I not detected')
    output=[]
    for i,data in enumerate(cases):
        A,b,c,l,u=data; ref=lp(-c,A,b,list(zip(l,u)))
        for name,fun in [('hybrid',hybrid),('lp_newton',lp_newton)]:
            x,counts,h,cpu,wall,err=measure(fun,data)
            if err: raise AssertionError((i,name,err))
            gap=abs(c@x+ref.fun)/(1+abs(ref.fun)); feas=np.max(abs(A@x-b))/(1+np.max(abs(b)))
            bound=max(0,np.max(l-x),np.max(x-u))
            assert gap<1e-7 and feas<1e-7 and bound<1e-7,(i,name,gap,feas,bound)
            output.append({'case':i,'method':name,'relative_objective_error':gap,'scaled_equality_residual':feas,**counts})
    (HERE/'verification.json').write_text(json.dumps(output,indent=2))
    print('Verification:',len(output),'method-case checks passed',flush=True)


def run(suite):
    verify_small()
    if suite=='smoke': groups=[('dense_feasible',5,20),('designed_degenerate',5,20),('fhyz2009',10,50)]; seeds=range(2)
    else:
        groups=[('fhyz2009',10,200),('fhyz2009',50,350),('fhyz2009',100,500),
                ('dense_feasible',10,40),('dense_feasible',20,80),('dense_feasible',30,120),
                ('designed_degenerate',10,40),('designed_degenerate',20,80),('designed_degenerate',30,120)]
        seeds=range(5)
    records=[]; histories={}
    data_dir=HERE/'instances'; data_dir.mkdir(exist_ok=True)
    for family,m,n in groups:
        for idx in (range(10) if suite=='full' and family=='fhyz2009' else seeds):
            seed=20261128+idx; data=generate(family,m,n,seed); A,b,c,l,u=data
            tag=f'{family}_m{m}_n{n}_s{seed}'
            np.savez_compressed(data_dir/(tag+'.npz'),A=A,b=b,c=c,l=l,u=u)
            cpu=time.process_time(); wall=time.perf_counter()
            try: reference=lp(-c,A,b,list(zip(l,u)))
            except RuntimeError as exc:
                records.append(dict(family=family,m=m,n=n,seed=seed,method='reference',status='infeasible',error=str(exc)))
                print(tag,'reference',exc,flush=True); continue
            ref_cpu=time.process_time()-cpu; ref_wall=time.perf_counter()-wall
            records.append(dict(family=family,m=m,n=n,seed=seed,method='highs_ds',status='ok',cpu_s=ref_cpu,wall_s=ref_wall,objective=-reference.fun,relative_objective_error=0.,scaled_equality_residual=float(np.max(abs(A@reference.x-b))/(1+np.max(abs(b)))),bound_violation=float(max(0,np.max(l-reference.x),np.max(reference.x-u))),iterations=reference.nit))
            order=[('hybrid',hybrid),('lp_newton',lp_newton)]
            if idx%2: order.reverse()
            for name,fun in order:
                x,counts,h,cpu,wall,error=measure(fun,data)
                record=dict(family=family,m=m,n=n,seed=seed,method=name,status='failed' if error else 'ok',cpu_s=cpu,wall_s=wall,error=error,**counts)
                if x is not None:
                    record.update(objective=float(c@x),relative_objective_error=float(abs(c@x+reference.fun)/(1+abs(reference.fun))),scaled_equality_residual=float(np.max(abs(A@x-b))/(1+np.max(abs(b)))),bound_violation=float(max(0,np.max(l-x),np.max(x-u))))
                    if max(record['relative_objective_error'],record['scaled_equality_residual'],record['bound_violation'])>1e-7: record['status']='accuracy_failed'
                records.append(record); histories[tag+'_'+name]=h
                print(tag,name,record['status'],f'{cpu:.4f}s',error,flush=True)
            (HERE/f'results_{suite}.json').write_text(json.dumps(records,indent=2))
    columns=sorted(set().union(*(r.keys() for r in records)))
    with (HERE/f'results_{suite}.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=columns); writer.writeheader(); writer.writerows(records)
    (HERE/f'histories_{suite}.json').write_text(json.dumps(histories,indent=2))
    env={'python':sys.version,'numpy':np.__version__,'scipy':scipy.__version__,'platform':platform.platform(),'machine':platform.machine(),'processor':platform.processor(),'logical_cpus':os.cpu_count(),'date_local':'2026-11-28','timing':'time.process_time and time.perf_counter; one measured run per method per instance; verification warmup; alternating algorithm order; instance generation excluded; phase I included','lp_method':'scipy.optimize.linprog highs-ds','lp_options':LP_OPTIONS,'per_run_wall_limit_s':TIME_LIMIT_S,'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'thread_environment':{k:os.environ[k] for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS')}}
    (HERE/'environment.json').write_text(json.dumps(env,indent=2))
    print('Saved',len(records),'records',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--suite',choices=['smoke','full'],default='full'); args=parser.parse_args(); run(args.suite)
