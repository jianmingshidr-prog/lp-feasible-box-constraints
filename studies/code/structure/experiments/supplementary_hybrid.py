#!/usr/bin/env python3
"""Supplementary instrumented, guarded replay; NEVER replaces timing results.

This is a new diagnostic implementation of the revised feasible method. The
frozen benchmark.py supplies unchanged Phase I/LP/oracle/compression helpers.
Additional geometric validity guards may change trajectories. Replay outputs
are explicitly separated from the original timed runs.
"""
from pathlib import Path
import argparse,csv,hashlib,json,sys,time,traceback
import benchmark as B  # Sets single-thread environments before NumPy import.
import numpy as np
HERE=Path(__file__).resolve().parent
GUARDS={'weight_sum':1e-10,'negative_weight':1e-12,'compressed_equality':1e-8,
        'compressed_objective':1e-8,'rank_relative':1e-11,'lstsq_rcond':1e-12,
        'orthogonality':1e-8,'zero_direction':1e-12,'orientation':1e-12,
        'objective_stopping':1e-8,'strict_improvement':1e-9}


def atomic_json(path,value):
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,indent=2,allow_nan=False));temp.replace(path)


def json_safe(value):
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,np.generic):return value.item()
    if isinstance(value,dict):return {k:json_safe(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [json_safe(x) for x in value]
    if isinstance(value,float) and not np.isfinite(value):return None
    return value


def point_record(x,A,b,c,l,u,reference_value):
    if x is None:return None
    return {'x':x.tolist(),'objective':float(c@x),
            'scaled_equality_residual':float(np.max(abs(A@x-b))/(1+np.max(abs(b)))),
            'bound_violation':float(max(0,np.max(l-x),np.max(x-u))),
            'relative_reference_gap':float(abs(c@x-reference_value)/(1+abs(reference_value)))}


class Recorder:
    def __init__(self,data,reference,path=None):
        self.A,self.b,self.c,self.l,self.u=data;self.reference=reference;self.path=path
        self.start=time.perf_counter();self.last_checkpoint=self.start
        self.latest_x=None
        self.state={'algorithm3_iterations':0,'algorithm4_calls':0,'master_solves_attempted':0,
                    'master_solves_completed':0,'geometric_additions':0,'dual_additions':0,
                    'zero_gain_additions':0,'guard_activations':{},'master_trace':[],
                    'support_trace':[],'safeguard_trace':[],'rejected_master_trace':[],'initial_pool_size':None,
                    'current_pool_size':None,'last_solved_pool_size':None,
                    'max_iterate_scaled_equality_residual':0.,'max_iterate_bound_violation':0.}

    def checkpoint(self,force=False,status='running',error=''):
        now=time.perf_counter()
        if self.path is not None and (force or now-self.last_checkpoint>=5):
            payload={'record_kind':'supplementary_guarded_replay','status':status,'error':error,
                     'elapsed_wall_seconds_diagnostic_only':now-self.start,
                     'incumbent':point_record(self.latest_x,self.A,self.b,self.c,self.l,self.u,self.reference),
                     **self.state}
            atomic_json(self.path,json_safe(payload));self.last_checkpoint=now

    def guard(self,name,event):
        self.state['guard_activations'][name]=self.state['guard_activations'].get(name,0)+1
        event['guards_triggered'].append(name)

    def master(self,x,weights,V,gamma):
        s=self.state
        eq=float(np.max(abs(self.A@x-self.b))/(1+np.max(abs(self.b))))
        bv=float(max(0,np.max(self.l-x),np.max(x-self.u)))
        if eq>1e-7 or bv>1e-7:
            s['rejected_master_trace'].append({'attempt':s['master_solves_attempted'],'pool_size':int(V.shape[1]),'objective':float(gamma),'scaled_equality_residual':eq,'bound_violation':bv})
            raise RuntimeError('restricted solution feasibility failure; previous feasible incumbent retained')
        self.latest_x=x.copy()
        s['master_solves_completed']+=1;s['last_solved_pool_size']=int(V.shape[1]);s['current_pool_size']=int(V.shape[1])
        s['max_iterate_scaled_equality_residual']=max(s['max_iterate_scaled_equality_residual'],eq)
        s['max_iterate_bound_violation']=max(s['max_iterate_bound_violation'],bv)
        s['master_trace'].append({'master_solve':s['master_solves_completed'],'outer_iteration':s['algorithm3_iterations'],
            'algorithm4_calls_so_far':s['algorithm4_calls'],'cumulative_pool_size':int(V.shape[1]),
            'positive_weight_support_size':int(np.sum(weights>1e-11)),'objective':float(gamma),
            'scaled_equality_residual':eq,'bound_violation':bv})
        self.checkpoint()


def geometric_direction(V,res,A,b,c,q,gamma,rec,iteration):
    event={'outer_iteration':iteration,'cumulative_pool_size':int(V.shape[1]),
           'positive_weight_support_size':int(np.sum(res.x>1e-11)),
           'compressed_support_size':None,'guards_triggered':[]}
    rec.state['support_trace'].append(event)
    try:
        S,w=B.compress(V,res.x,A,c)
        event['compressed_support_size']=int(S.shape[1])
        y=S@w
        mass=float(abs(np.sum(w)-1));negative=float(max(0,-np.min(w)))
        eq=float(np.max(abs(A@y-b))/(1+np.max(abs(b))))
        obj=float(abs(c@y-gamma)/(1+abs(gamma)))
        event.update(weight_sum_error=mass,negative_weight_violation=negative,
                     compressed_equality_residual=eq,compressed_objective_error=obj)
        if not all(np.all(np.isfinite(x)) for x in (S,w,y)):
            rec.guard('nonfinite_compressed_support',event);return None,event
        if mass>GUARDS['weight_sum'] or negative>GUARDS['negative_weight']:
            rec.guard('compressed_weights_invalid',event);return None,event
        if eq>GUARDS['compressed_equality'] or obj>GUARDS['compressed_objective']:
            rec.guard('compressed_point_not_preserved',event);return None,event
        F=np.vstack((A@S,np.ones(S.shape[1])))
        scale=np.maximum(1.,np.max(np.abs(F),axis=1));scaled=F/scale[:,None]
        sv=np.linalg.svd(scaled,compute_uv=False)
        event['scaled_support_sigma_max']=float(sv[0]);event['scaled_support_sigma_min']=float(sv[-1])
        if S.shape[1]>F.shape[0] or sv[-1]<=GUARDS['rank_relative']*sv[0]:
            rec.guard('numerical_affine_rank_loss',event);return None,event
        M=np.vstack((A,c));p0=M@S[:,0]-q
        if S.shape[1]==1:v=p0.copy();H=np.empty((len(q),0))
        else:
            # Form differences before applying M so the fixed q cancels exactly.
            H=M@(S[:,1:]-S[:,[0]])
            coeff=np.linalg.lstsq(H,-p0,rcond=GUARDS['lstsq_rcond'])[0]
            v=p0+H@coeff
        if not np.all(np.isfinite(v)):
            rec.guard('nonfinite_affine_direction',event);return None,event
        normv=float(np.linalg.norm(v));P=M@S-q[:,None]
        colscale=float(np.max(np.linalg.norm(P,axis=0)))
        orth=float(np.max(np.abs(H.T@v))) if H.shape[1] else 0.
        orthscale=(1+float(np.linalg.norm(H,ord='fro')))*(1+normv)
        event.update(direction_norm=normv,direction_last_coordinate=float(v[-1]),
                     scaled_affine_orthogonality_error=orth/orthscale)
        if orth>GUARDS['orthogonality']*orthscale:
            rec.guard('affine_orthogonality_failure',event);return None,event
        if normv<=GUARDS['zero_direction']*(1+colscale):
            rec.guard('near_zero_affine_direction',event);return None,event
        if v[-1]>=-GUARDS['orientation']*(1+normv):
            rec.guard('invalid_affine_orientation',event);return None,event
        B.check_deadline();return v,event
    except (np.linalg.LinAlgError,ValueError,FloatingPointError) as exc:
        event['guard_detail']=str(exc);rec.guard('support_or_projection_exception',event);return None,event


def guarded_hybrid(data,rec,maxiter=10000):
    A,b,c,l,u=data;m,n=A.shape
    phase=B.lp(np.r_[np.zeros(n),np.ones(2*m)],np.hstack((A,np.eye(m),-np.eye(m))),b,list(zip(l,u))+[(0,None)]*(2*m))
    if phase.fun>1e-8*(1+np.linalg.norm(b,1)):raise RuntimeError('positive Phase I residual')
    x0=phase.x[:n]
    phase_eq=float(np.max(abs(A@x0-b))/(1+np.max(abs(b))));phase_bound=float(max(0,np.max(l-x0),np.max(x0-u)))
    if phase_eq>1e-7 or phase_bound>1e-7:raise RuntimeError('Phase I point feasibility failure')
    rec.latest_x=x0.copy()
    V,weights=B.decompose(x0,l,u);seen={v.tobytes() for v in V.T}
    rec.state['initial_pool_size']=int(V.shape[1]);rec.state['current_pool_size']=int(V.shape[1])
    M=np.vstack((A,c));U=float(c@B.box_vertex(c,l,u))+1.;q=np.r_[b,U]
    def solve():
        rec.state['master_solves_attempted']+=1;rec.state['current_pool_size']=int(V.shape[1]);rec.checkpoint()
        r=B.lp(-(c@V),np.vstack((A@V,np.ones(V.shape[1]))),np.r_[b,1.],(0,None))
        rec.master(V@r.x,r.x,V,-r.fun);return r
    res=solve();gamma=-res.fun
    for iteration in range(1,maxiter+1):
        B.check_deadline();rec.state['algorithm3_iterations']=iteration
        oldgamma=gamma
        v,event=geometric_direction(V,res,A,b,c,q,gamma,rec,iteration)
        if v is not None:
            pi=-v[:-1]/v[-1];d=c-A.T@pi;upper=float(pi@b+d@B.box_vertex(d,l,u))
            tol=GUARDS['objective_stopping']*(1+abs(gamma))
            if not np.isfinite(upper) or upper<gamma-tol:
                rec.guard('inconsistent_geometric_upper_bound',event);v=None
            elif upper-gamma<=tol:
                rec.state.update(certificate='geometric',certified_objective_upper_bound=upper,certified_objective_gap=max(0,upper-gamma))
                return V@res.x
        if v is not None:
            cand=B.box_vertex(M.T@v,l,u,minimize=True)
            if cand.tobytes() not in seen:
                V=np.column_stack((V,cand));seen.add(cand.tobytes());rec.state['geometric_additions']+=1
                res=solve();gamma=-res.fun;gain=gamma-oldgamma
                rec.state['zero_gain_additions']+=int(gain<=GUARDS['strict_improvement']*(1+abs(gamma)))
                if gain < -1e-8*(1+abs(oldgamma)):raise RuntimeError('material objective decrease')
                if gain>GUARDS['strict_improvement']*(1+abs(gamma)):continue
        # Exactly one Algorithm 4 invocation per entry here; several dual
        # additions inside this loop are NOT counted as several calls.
        rec.state['algorithm4_calls']+=1
        rec.state['safeguard_trace'].append({'call':rec.state['algorithm4_calls'],'outer_iteration':iteration,
             'pool_size_on_entry':int(V.shape[1]),'reason':'geometric_guard' if v is None else 'repeated_column_or_no_strict_improvement'})
        rec.checkpoint()
        while True:
            B.check_deadline()
            dual=-np.asarray(res.eqlin.marginals);pi,alpha=dual[:-1],dual[-1]
            d=c-A.T@pi;cand=B.box_vertex(d,l,u);upper=float(pi@b+d@cand)
            tol=GUARDS['objective_stopping']*(1+abs(gamma))
            if not np.isfinite(upper) or upper<gamma-tol:raise RuntimeError('inconsistent dual upper bound')
            if upper-gamma<=tol:
                rec.state.update(certificate='dual',certified_objective_upper_bound=upper,certified_objective_gap=max(0,upper-gamma))
                return V@res.x
            if cand.tobytes() in seen:raise RuntimeError('dual repeated column')
            V=np.column_stack((V,cand));seen.add(cand.tobytes());rec.state['dual_additions']+=1
            before=gamma;res=solve();gamma=-res.fun;gain=gamma-before
            rec.state['zero_gain_additions']+=int(gain<=GUARDS['strict_improvement']*(1+abs(gamma)))
            if gain < -1e-8*(1+abs(before)):raise RuntimeError('material objective decrease')
            if gamma>oldgamma+GUARDS['strict_improvement']*(1+abs(gamma)):break
            if rec.state['master_solves_attempted']>=maxiter:raise RuntimeError('hybrid master iteration limit')
    raise RuntimeError('hybrid outer iteration limit')


def one_case(data,limit,path=None):
    A,b,c,l,u=data;reference=B.lp(-c,A,b,list(zip(l,u)))
    ref_value=float(-reference.fun);rec=Recorder(data,ref_value,path)
    B.DEADLINE=time.perf_counter()+limit;error='';status='completed'
    try:rec.latest_x=guarded_hybrid(data,rec)
    except Exception as exc:
        status='time_limit' if isinstance(exc,TimeoutError) or 'Time limit' in str(exc) else 'numerical_failure';error=str(exc)
    finally:B.DEADLINE=None
    incumbent=point_record(rec.latest_x,A,b,c,l,u,ref_value)
    if status=='completed' and (incumbent is None or max(incumbent[k] for k in ('scaled_equality_residual','bound_violation','relative_reference_gap'))>1e-7):
        status='accuracy_failure'
    rec.checkpoint(True,status,error)
    return json_safe({'record_kind':'supplementary_guarded_replay','status':status,'error':error,
        'wall_limit_seconds':limit,'elapsed_wall_seconds_diagnostic_only':time.perf_counter()-rec.start,
        'reference_solution':point_record(reference.x,A,b,c,l,u,ref_value),
        'hybrid_solution':incumbent,'hybrid_optimality_certified':status=='completed',
        'hybrid_point_feasible':incumbent is not None and max(incumbent[k] for k in ('scaled_equality_residual','bound_violation'))<=1e-7,
        'solution_role':'optimal_solution' if status=='completed' else ('last_feasible_incumbent_not_certified_optimal' if incumbent is not None and max(incumbent[k] for k in ('scaled_equality_residual','bound_violation'))<=1e-7 else 'last_computed_point_not_certified_feasible'),
        **rec.state})


def write_aggregate(outdir):
    records=[json.loads(p.read_text()) for p in sorted(outdir.glob('*.json')) if not p.name.endswith('.partial.json')]
    atomic_json(HERE/'supplementary_hybrid.json',records)
    rows=[]
    for r in records:
        point=r['hybrid_solution'];support=[x['compressed_support_size'] for x in r['support_trace'] if x['compressed_support_size'] is not None]
        rows.append({k:r[k] for k in ('family','m','n','seed','status','error','algorithm3_iterations','algorithm4_calls','geometric_additions','dual_additions','zero_gain_additions','master_solves_attempted','master_solves_completed','initial_pool_size','current_pool_size','last_solved_pool_size')} | {
            'coefficient_rank':r['coefficient_rank'],'coefficient_rank_absolute_tolerance':r['coefficient_rank_absolute_tolerance'],'coefficient_sigma_max':r['coefficient_sigma_max'],'coefficient_sigma_min':r['coefficient_sigma_min'],'constraint_nullity':r['constraint_nullity'],
            'reference_optimal_value':r['reference_solution']['objective'],'hybrid_objective':None if point is None else point['objective'],
            'hybrid_optimality_certified':r['hybrid_optimality_certified'],'relative_reference_gap':None if point is None else point['relative_reference_gap'],
            'active_support_min':min(support) if support else None,'active_support_max':max(support) if support else None,
            'last_compressed_support_size':support[-1] if support else None,
            'final_positive_weight_support_size':r['master_trace'][-1]['positive_weight_support_size'] if r['master_trace'] else None,'guard_activations':json.dumps(r['guard_activations'],sort_keys=True),
            'full_vectors_and_histories_file':'supplementary_hybrid/'+r['instance_id']+'.json'})
    if rows:
        with (HERE/'supplementary_hybrid.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    return records


def smoke():
    cases=[(np.array([[1.,-2.]]),np.zeros(1),np.array([2.,1.]),np.zeros(2),np.ones(2)),
           (np.array([[1.,1.],[2.,2.]]),np.array([1.,2.]),np.array([1.,2.]),np.zeros(2),np.ones(2)),
           (np.array([[1.,1.]]),np.array([3.]),np.array([2.,-1.]),np.array([1.,2.]),np.array([1.,2.]))]
    cases.extend(B.generate(f,5,20,20261128) for f in ('fhyz2009','dense_feasible','designed_degenerate'))
    witness=np.array([.2,.3,.4,.5]);cost=np.array([1.,2.,-1.,.5])
    scaled=np.array([[1.,0.,1.,0.],[0.,1.,0.,1.]])*np.array([1e-6,1e6])[:,None]
    near_dependent=np.array([[1.,1.,1.,1.],[1.,1.+1e-8,1.-1e-8,1.+2e-8]])
    cases.extend((A,A@witness,cost,np.zeros(4),np.ones(4)) for A in (scaled,near_dependent))
    output=[]
    for i,data in enumerate(cases):
        r=one_case(data,60);assert r['status']=='completed',(i,r['status'],r['error'])
        assert r['algorithm4_calls']==len(r['safeguard_trace'])
        assert r['master_solves_completed']==len(r['master_trace'])
        assert r['algorithm3_iterations']==len(r['support_trace'])
        output.append({'case':i,'status':r['status'],'algorithm3_iterations':r['algorithm3_iterations'],
                       'algorithm4_calls':r['algorithm4_calls'],'guards':r['guard_activations'],'solution':r['hybrid_solution']})
    # A duplicate-column candidate is explicitly rejected by the direction guard.
    from types import SimpleNamespace
    A=np.array([[1.,-2.]]);b=np.zeros(1);c=np.array([2.,1.]);l=np.zeros(2);u=np.ones(2)
    rec=Recorder((A,b,c,l,u),2.5)
    original=B.compress
    try:
        B.compress=lambda V,w,A,c:(V.copy(),w.copy())
        v,event=geometric_direction(np.zeros((2,2)),SimpleNamespace(x=np.array([.5,.5])),A,b,c,np.array([0.,4.]),0.,rec,1)
        assert v is None and 'numerical_affine_rank_loss' in event['guards_triggered']
    finally:B.compress=original
    forced=[]
    for q,name in [(np.array([0.,0.]),'near_zero_affine_direction'),(np.array([0.,-1.]),'invalid_affine_orientation')]:
        rec=Recorder((A,b,c,l,u),2.5)
        v,event=geometric_direction(np.zeros((2,1)),SimpleNamespace(x=np.ones(1)),A,b,c,q,0.,rec,1)
        assert v is None and name in event['guards_triggered']
        forced.append({'test':'deliberately_invalid_reference_point','expected_guard':name,'observed':event['guards_triggered']})
    atomic_json(HERE/'supplementary_hybrid_smoke.json',{'solver_cases':output,'duplicate_support_guard_passed':True,'forced_reference_guard_tests':forced})
    print('Eight guarded replay cases, duplicate-support rank guard and forced zero/orientation guards passed.',flush=True)


def run(limit):
    frozen=hashlib.sha256((HERE/'benchmark.py').read_bytes()).hexdigest()
    env=json.loads((HERE/'environment.json').read_text());assert frozen==env['source_sha256']
    manifest=json.loads((HERE/'instance_manifest.json').read_text());original=json.loads((HERE/'results_full.json').read_text())
    outdir=HERE/'supplementary_hybrid';outdir.mkdir(exist_ok=True)
    metadata={'record_kind':'supplementary_guarded_replay','not_original_timing_run':True,
        'differences_from_frozen_run':['Instrumentation saves actual solution/incumbent vectors, outer iterations, safeguard invocations, active support and cumulative pool traces.',
        'Compressed support is checked for convex weights, equality/objective preservation and row-scaled SVD rank.',
        'Affine differences are formed before applying M; nonfinite, nearzero, poorly orthogonal or invalidly oriented directions bypass geometric pricing and use the full-pool dual safeguard.',
        'Materially inconsistent objective upper bounds are rejected.'],
        'guard_thresholds':GUARDS,'wall_limit_seconds':limit,'frozen_benchmark_sha256':frozen,
        'supplementary_driver_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'original_results_sha256':hashlib.sha256((HERE/'results_full.json').read_bytes()).hexdigest(),
        'meaning_algorithm3_iterations':'Number of entered outer cycles, including the final certificate cycle and any unfinished cycle.',
        'meaning_algorithm4_calls':'Number of entries into the full-pool dual safeguard, not number of dual column additions.',
        'coefficient_rank_rule':'SVD of A with absolute tolerance max(m,n)*machine_epsilon*sigma_max(A); singular extrema and row condition number saved per instance.',
        'working_sets':'Master trace contains every completed master pool size and positive weight support size; support trace contains every attempted compressed active set and geometric guard result.',
        'failed_run_solution':'Latest completed feasible master incumbent, or Phase I point if no master completed; never labeled optimal without certificate.',
        'checkpoint_policy':'Atomic partial checkpoint at most five seconds apart at solver/iteration boundaries and on every terminal outcome; completed instance records skipped on resumption.',
        'timing_policy':'Diagnostic elapsed time only; do not substitute these values into original comparative timing tables.',
        'parallel_execution':'May run concurrently with separate Newton diagnostic replay; no comparative timings are claimed.'}
    atomic_json(HERE/'supplementary_hybrid_metadata.json',metadata)
    for item in manifest:
        tag=Path(item['file']).stem;path=outdir/(tag+'.json')
        if path.exists():continue
        arrays=np.load(HERE/item['file']);data=tuple(arrays[k] for k in ('A','b','c','l','u'))
        r=one_case(data,limit,outdir/(tag+'.partial.json'))
        r.update({k:item[k] for k in ('family','m','n','seed')});r['instance_id']=tag
        source=next(x for x in original if x['method']=='hybrid' and all(x[k]==item[k] for k in ('family','m','n','seed')))
        r['original_timed_run_status']=source['status'];r['original_timed_objective']=source.get('objective')
        svals=np.linalg.svd(data[0],compute_uv=False);ranktol=max(data[0].shape)*np.finfo(float).eps*float(svals[0])
        r['coefficient_rank']=int(np.sum(svals>ranktol));r['coefficient_rank_absolute_tolerance']=ranktol
        r['coefficient_sigma_max']=float(svals[0]);r['coefficient_sigma_min']=float(svals[-1])
        r['coefficient_row_condition_number']=float(svals[0]/svals[-1]) if svals[-1]>0 else None
        r['constraint_nullity']=item['n']-r['coefficient_rank']
        atomic_json(path,r);partial=outdir/(tag+'.partial.json')
        if partial.exists():partial.unlink()
        records=write_aggregate(outdir)
        print(len(records),'/60',tag,r['status'],'outer',r['algorithm3_iterations'],'safeguard',r['algorithm4_calls'],'guards',r['guard_activations'],flush=True)
    records=write_aggregate(outdir);assert len(records)==60
    print('SUPPLEMENTARY HYBRID COMPLETE',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--smoke',action='store_true');parser.add_argument('--wall-limit',type=float,default=60.)
    args=parser.parse_args()
    if args.smoke:smoke()
    else:run(args.wall_limit)
