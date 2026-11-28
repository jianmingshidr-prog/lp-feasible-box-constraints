#!/usr/bin/env python3
"""Controlled row-conditioning diagnostics with exact certificates.

The files in earlier releases are imported read-only. Generation never solves
an LP. Run uses matched_v2.matched_driver with a ten-second diagnostic budget.
No conditioning timing is a comparative benchmark.
"""
from pathlib import Path
from fractions import Fraction as Q
import argparse
import hashlib
import importlib
import json
import sys
import time

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(EXP))
import benchmark as B  # establishes the same thread environment before numpy
import numpy as np

METHODS = ('guarded_hybrid', 'pure_dual', 'lp_newton')
N_VALUES = (4, 16, 40)
NEAR_POWERS = (0, 10, 20, 26, 30, 34, 40, 46, 50)
SCALE_POWERS = (10, 20, 30, 40)
LIMIT = 10.0
TOL = Q(1, 10_000_000)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def fraction(value):
    return Q.from_float(float(value))


def rational_matrix(array):
    return [[fraction(x) for x in row] for row in array]


def mmul(left, right):
    return [[sum((a * b for a, b in zip(row, col)), Q(0))
             for col in zip(*right)] for row in left]


def mv(matrix, vector):
    return [sum((a * b for a, b in zip(row, vector)), Q(0)) for row in matrix]


def dot(a, b):
    return sum((x * y for x, y in zip(a, b)), Q(0))


def qs(value):
    if isinstance(value, list):
        return [qs(v) for v in value]
    return str(value)


def qread(value):
    if isinstance(value, list):
        return [qread(v) for v in value]
    return Q(value)


def zero_matrix(m, n):
    return [[Q(0) for _ in range(n)] for _ in range(m)]


def construct(n, family, exponent=None):
    blocks = n // 4
    canonical_m = 2 * blocks
    raw_m = (4 if family == 'redundant' else 2) * blocks
    A0 = zero_matrix(canonical_m, n)
    b0 = [Q(3, 2), Q(3, 4)] * blocks
    c = []; witness = []; optimum_x = []
    T = zero_matrix(raw_m, canonical_m)
    R = zero_matrix(canonical_m, raw_m)
    pi = [Q(0)] * raw_m
    weights = [Q(1) + Q(j, 16) for j in range(blocks)]
    for j, w in enumerate(weights):
        p = 2*j; a = (4 if family == 'redundant' else 2)*j
        A0[p][4*j:4*j+4] = [Q(1)]*4
        A0[p+1][4*j:4*j+4] = [Q(0), Q(1), Q(-1), Q(2)]
        c += [w, 2*w, -w, w/2]
        optimum_x += [Q(3,4), Q(3,4), Q(0), Q(0)]
        witness += [Q(5,8), Q(5,8), Q(1,8), Q(1,8)]
        if family == 'near':
            delta = Q(1, 2**exponent)
            T[a][p] = 1; T[a+1][p] = 1; T[a+1][p+1] = delta
            R[p][a] = 1; R[p+1][a] = -1/delta; R[p+1][a+1] = 1/delta
            pi[a] = w-w/delta; pi[a+1] = w/delta
        elif family == 'scale':
            scale = Q(2**exponent)
            T[a][p] = scale; T[a+1][p+1] = 1/scale
            R[p][a] = 1/scale; R[p+1][a+1] = scale
            pi[a] = w/scale; pi[a+1] = w*scale
        else:
            T[a][p] = 1; T[a+1][p+1] = 1
            R[p][a] = 1; R[p+1][a+1] = 1
            pi[a] = w; pi[a+1] = w
            if family == 'redundant':
                T[a+2][p] = 2; T[a+3][p+1] = -1
    intended_A = mmul(T, A0); intended_b = mv(T, b0)
    A = np.array([[float(x) for x in row] for row in intended_A])
    b = np.array([float(x) for x in intended_b])
    cost = np.array([float(x) for x in c])
    lower = np.zeros(n); upper = np.ones(n)
    # Audit the exact rationals represented by the actual binary64 arrays.
    exact_A = rational_matrix(A); exact_b = [fraction(x) for x in b]
    exact_c = [fraction(x) for x in cost]
    assert exact_A == intended_A and exact_b == intended_b and exact_c == c
    assert mmul(R, exact_A) == A0 and mv(R, exact_b) == b0
    assert mv(exact_A, optimum_x) == exact_b
    assert mv(exact_A, witness) == exact_b
    assert all(Q(0) < x < Q(1) for x in witness)
    assert all(Q(0) <= x <= Q(1) for x in optimum_x)
    residual = [cost_j - dot(col, pi) for cost_j, col in zip(exact_c, zip(*exact_A))]
    upper_bound = dot(pi, exact_b) + sum((max(Q(0), x) for x in residual), Q(0))
    optimum = dot(exact_c, optimum_x)
    assert optimum == upper_bound == Q(9,4)*sum(weights)
    assert all(x <= 0 for x in residual)
    sv = np.linalg.svd(A, compute_uv=False)
    rank_tolerance = max(A.shape)*np.finfo(float).eps*float(sv[0])
    numeric_rank = int(np.sum(sv > rank_tolerance))
    exact_rank = canonical_m
    certificate = {
        'type': 'exact_rational_primal_and_box_dual_certificate_for_actual_binary64_input',
        'optimal_x_rational': qs(optimum_x), 'optimal_x': [float(x) for x in optimum_x],
        'interior_witness_rational': qs(witness), 'dual_pi_rational': qs(pi),
        'dual_box_residual_rational': qs(residual), 'optimal_value_rational': str(optimum),
        'optimal_value': float(optimum), 'canonical_A_rational': qs(A0),
        'canonical_b_rational': qs(b0), 'forward_row_transform_rational': qs(T),
        'canonical_row_recovery_rational': qs(R),
        'exact_rank': exact_rank, 'strictly_interior_witness_verified': True,
        'actual_binary64_equals_intended_dyadic_input': True,
        'primal_feasibility_exact': True, 'dual_upper_bound_equals_primal_objective_exact': True,
        'proof': 'Every x in [0,1]^n satisfying A x=b has c^T x <= pi^T b + sum_j max(0,c_j-(A^T pi)_j). Exact rational arithmetic verifies equality at x*. The strict interior witness and both row-transform identities are also verified against the stored binary64 input. No LP solver supplies this certificate.'}
    condition = float(sv[0]/sv[-1]) if exact_rank == raw_m and sv[-1] > 0 else None
    metadata = {'n':n, 'm':raw_m, 'blocks':blocks, 'family':family, 'exponent':exponent,
                'numeric_row_rank':numeric_rank, 'exact_row_rank':exact_rank,
                'rank_absolute_tolerance':rank_tolerance, 'sigma_max':float(sv[0]),
                'sigma_min':float(sv[-1]), 'row_condition_number':condition,
                'condition_note':'A redundant-row system has no finite full-row condition number.' if family=='redundant' else 'Ratio of numerical extreme singular values; exact full row rank is independently certified.'}
    return (A,b,cost,lower,upper), metadata, certificate


def verify_certificate(data, certificate):
    A,b,c,l,u = data
    Aq=rational_matrix(A); bq=[fraction(x) for x in b]; cq=[fraction(x) for x in c]
    x=qread(certificate['optimal_x_rational']); w=qread(certificate['interior_witness_rational'])
    pi=qread(certificate['dual_pi_rational']); residual=[cj-dot(col,pi) for cj,col in zip(cq,zip(*Aq))]
    truth=Q(certificate['optimal_value_rational'])
    assert mv(Aq,x)==bq and mv(Aq,w)==bq
    assert all(fraction(lo)<=v<=fraction(hi) for lo,v,hi in zip(l,x,u))
    assert all(fraction(lo)<v<fraction(hi) for lo,v,hi in zip(l,w,u))
    assert dot(cq,x)==truth
    box_bound=sum((max(fraction(lo)*d,fraction(hi)*d) for lo,hi,d in zip(l,u,residual)),Q(0))
    assert dot(pi,bq)+box_bound==truth
    A0=qread(certificate['canonical_A_rational']); b0=qread(certificate['canonical_b_rational'])
    R=qread(certificate['canonical_row_recovery_rational']); T=qread(certificate['forward_row_transform_rational'])
    assert mmul(R,Aq)==A0 and mv(R,bq)==b0
    assert mmul(T,A0)==Aq and mv(T,b0)==bq
    return True


def generate():
    inputs=HERE/'inputs'; inputs.mkdir(exist_ok=True)
    manifest=[]
    for n in N_VALUES:
        specs=[('canonical',None)]+[('near',k) for k in NEAR_POWERS]+[('scale',e) for e in SCALE_POWERS]+[('redundant',None)]
        for family, exponent in specs:
            cid=f'{family}_n{n:02d}'+('' if exponent is None else f'_p{exponent:02d}')
            data,metadata,certificate=construct(n,family,exponent)
            path=inputs/(cid+'.npz')
            np.savez(path,**dict(zip(('A','b','c','l','u'),data)))
            loaded=np.load(path); saved=tuple(loaded[k] for k in ('A','b','c','l','u'))
            verify_certificate(saved,certificate)
            cpath=inputs/(cid+'_certificate.json'); atomic(cpath,certificate)
            manifest.append({'case_id':cid,**metadata,'input':str(path.relative_to(HERE)),
                             'input_sha256':sha(path),'certificate':str(cpath.relative_to(HERE)),
                             'certificate_sha256':sha(cpath),'independent_optimal_value':certificate['optimal_value']})
    assert len(manifest)==45
    atomic(HERE/'instance_manifest.json',manifest)
    atomic(HERE/'protocol.json',{
        'study':'controlled_conditioning_diagnostics_v2', 'case_count':45, 'methods':METHODS,
        'dimensions_n':N_VALUES,'near_dependence_powers_k':NEAR_POWERS,'row_scaling_powers_e':SCALE_POWERS,
        'canonical_controls':3, 'near_dependence_cases':27,'row_scaling_cases':12,'redundant_row_cases':3,
        'canonical_block':{'A':[[1,1,1,1],[0,1,-1,2]],'b':[1.5,.75],
                           'c':[1,2,-1,.5],'x_star':[.75,.75,0,0],'interior_witness':[.625,.625,.125,.125]},
        'block_weights':'1+j/16 for block index j=0,...,n/4-1; each block cost is multiplied by that weight.',
        'near_transform':'r2 <- r1 + 2^(-k) r2, right-hand side transformed identically; r1 retained.',
        'scale_transform':'r1 <- 2^e r1, r2 <- 2^(-e) r2, right-hand sides transformed identically.',
        'redundancy_transform':'Each block includes r1,r2,2*r1,-r2; exact rank is n/2, while m=n.',
        'independent_reference':'Exact rational primal feasibility and box-dual upper-bound equality for every stored binary64 input.',
        'independent_acceptance_tolerance':float(TOL),
        'independent_acceptance':'Absolute normalized objective error, canonical-coordinate scaled equality residual, and box violation all <=1e-7. Original residuals and solver statuses are also retained.',
        'diagnostic_wall_limit_seconds':LIMIT,'comparative_timing_claim':False,
        'execution_policy':'Sequential diagnostic runs after matched timing study; one attempt per method/case; no raw result is replaced by a reformulated solve.',
        'conditioning_treatment':'No row conditioning is silently applied to a solver. Canonical controls are separate equivalent formulations. The known transformation is used only for independent post-run residual checks.',
        'scope':'Small structured exact-certificate stress family; not a general-purpose robustness certification or application-LP benchmark.',
        'generator_sha256':sha(__file__)})
    print('Generated 45 inputs and exact actual-binary64 primal/dual certificates.',flush=True)


def assess(x, data, certificate):
    if x is None:
        return {'available':False,'independently_accurate':False}
    x=np.asarray(x,dtype=float)
    if not np.all(np.isfinite(x)):
        return {'available':True,'finite':False,'independently_accurate':False}
    A,b,c,l,u=data
    xq=[fraction(v) for v in x]; Aq=rational_matrix(A); bq=[fraction(v) for v in b]; cq=[fraction(v) for v in c]
    truth=Q(certificate['optimal_value_rational']); objective=dot(cq,xq)
    raw=[r-v for r,v in zip(mv(Aq,xq),bq)]
    A0=qread(certificate['canonical_A_rational']);b0=qread(certificate['canonical_b_rational'])
    canonical=[r-v for r,v in zip(mv(A0,xq),b0)]
    R=qread(certificate['canonical_row_recovery_rational']); assert mv(R,raw)==canonical
    obj_error=abs(objective-truth)/(1+abs(truth))
    raw_global=max(map(abs,raw))/(1+max(map(abs,bq)))
    row_normalized=[abs(v)/(sum(map(abs,row),Q(0))+abs(rhs)) for v,row,rhs in zip(raw,Aq,bq)]
    canon_scaled=[abs(v)/(1+abs(rhs)) for v,rhs in zip(canonical,b0)]
    bound=max([Q(0)]+[fraction(lo)-v for lo,v in zip(l,xq)]+[v-fraction(hi) for v,hi in zip(xq,u)])
    return {'available':True,'finite':True,'objective_exact_rational':str(objective),
            'objective_float':float(objective),'optimal_value_exact_rational':str(truth),
            'independent_relative_objective_error':float(obj_error),
            'original_scaled_equality_residual_exactly_evaluated':float(raw_global),
            'original_row_residuals':list(map(float,raw)),
            'row_norm_scaled_residuals':list(map(float,row_normalized)),
            'max_row_norm_scaled_residual':float(max(row_normalized)),
            'canonical_residuals':list(map(float,canonical)),
            'canonical_scaled_residuals':list(map(float,canon_scaled)),
            'max_canonical_scaled_equality_residual':float(max(canon_scaled)),
            'bound_violation_exactly_evaluated':float(bound),
            'passes_independent_objective':obj_error<=TOL,
            'passes_independent_canonical_feasibility':max(canon_scaled)<=TOL and bound<=TOL,
            'independently_accurate':obj_error<=TOL and max(canon_scaled)<=TOL and bound<=TOL,
            'metric_note':'All dot products and row recovery identities are evaluated as Fractions of the actual binary64 inputs and returned coordinates. Tolerances are applied after exact residual calculation.'}


def run():
    sys.path.insert(0,str(EXP/'matched_v2'))
    driver=importlib.import_module('matched_driver')
    manifest=json.loads((HERE/'instance_manifest.json').read_text())
    protocol=json.loads((HERE/'protocol.json').read_text())
    assert len(manifest)==45 and protocol['generator_sha256']==sha(__file__)
    out=HERE/'records';out.mkdir(exist_ok=True)
    metadata={'driver_sha256':sha(EXP/'matched_v2/matched_driver.py'),
              'conditioning_script_sha256':sha(__file__), 'protocol_sha256':sha(HERE/'protocol.json'),
              'manifest_sha256':sha(HERE/'instance_manifest.json'),
              'frozen_benchmark_sha256':sha(EXP/'benchmark.py'),
              'frozen_guarded_driver_sha256':sha(EXP/'supplementary_hybrid.py'),
              'python':sys.version,'numpy':np.__version__, 'started_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
              'wall_limit_seconds':LIMIT,'run_type':'conditioning diagnostic; no comparative timing claim'}
    meta_path=HERE/'run_metadata.json'
    if meta_path.exists():
        prior=json.loads(meta_path.read_text())
        for key in ('driver_sha256','conditioning_script_sha256','protocol_sha256','manifest_sha256','frozen_benchmark_sha256','frozen_guarded_driver_sha256'):
            assert prior[key]==metadata[key],key
    else:atomic(meta_path,metadata)
    completed=0
    for idx,item in enumerate(manifest):
        assert sha(HERE/item['input'])==item['input_sha256']
        assert sha(HERE/item['certificate'])==item['certificate_sha256']
        array=np.load(HERE/item['input']);data=tuple(array[k] for k in ('A','b','c','l','u'))
        cert=json.loads((HERE/item['certificate']).read_text());verify_certificate(data,cert)
        # Rotate method order although the elapsed times are diagnostic only.
        methods=METHODS[idx%3:]+METHODS[:idx%3]
        for method in methods:
            target=out/(item['case_id']+'__'+method+'.json')
            if target.exists():completed+=1;continue
            result=driver.run_method(data,method,LIMIT,cert['optimal_value'])
            point=result.get('terminal_point')
            independent=assess(None if point is None else point.get('x'),data,cert)
            result.update({'study':'conditioning_v2','case_id':item['case_id'],'method':method,
                           'case_metadata':item,'independent_check':independent,
                           'solver_declared_completion_but_independent_failure':result.get('solver_status') in ('completed','ok') and not independent['independently_accurate'],
                           'input_sha256':item['input_sha256'],'certificate_sha256':item['certificate_sha256']})
            atomic(target,result);completed+=1
            print(completed,'/135',item['case_id'],method,result.get('solver_status'),result.get('status'),
                  'independent',independent['independently_accurate'],flush=True)
    records=[json.loads(p.read_text()) for p in sorted(out.glob('*.json'))]
    assert len(records)==135
    atomic(HERE/'results.json',records)
    print('CONDITIONING STUDY COMPLETE: 135 records.',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=('generate','run'))
    args=parser.parse_args()
    generate() if args.action=='generate' else run()
