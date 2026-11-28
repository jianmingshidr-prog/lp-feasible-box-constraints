#!/usr/bin/env python3
"""Independent analytic audit of the near-dependent supplementary stress case.

Does not edit the frozen benchmark, in-flight diagnostic driver, or smoke data.
Original floating-point agreement is retained, including its analytic failure.
"""
from pathlib import Path
from fractions import Fraction
import hashlib,json
import benchmark as B
import supplementary_hybrid as S
import numpy as np

HERE=Path(__file__).resolve().parent

def frac(x):
    return Fraction.from_float(float(x))

def ratio_error(value,truth):
    return abs(float(value)-float(truth))/(1+abs(float(truth)))

def measure_point(x,A,b,c,l,u,truth):
    x=np.asarray(x,dtype=float)
    return {'x':x.tolist(),'objective':float(c@x),
            'independent_relative_objective_error':ratio_error(c@x,truth),
            'scaled_original_equality_residual':float(np.max(abs(A@x-b))/(1+np.max(abs(b)))),
            'bound_violation':float(max(0,np.max(l-x),np.max(x-u)))}

def main():
    smoke_path=HERE/'supplementary_hybrid_smoke.json'
    original=json.loads(smoke_path.read_text())
    saved=next(r for r in original['solver_cases'] if r['case']==7)
    witness=np.array([.2,.3,.4,.5]);c=np.array([1.,2.,-1.,.5])
    A=np.array([[1.,1.,1.,1.],[1.,1.+1e-8,1.-1e-8,1.+2e-8]])
    b=A@witness;l=np.zeros(4);u=np.ones(4)
    # Treat every generated binary64 number as an exact rational. Subtract
    # the first row and normalize the second by its positive x_1 coefficient.
    Aexact=[[frac(x) for x in row] for row in A]
    bexact=[frac(x) for x in b]
    delta=Aexact[1][1]-Aexact[0][1]
    assert delta>0
    d=[(Aexact[1][j]-Aexact[0][j])/delta for j in range(4)]
    beta=(bexact[1]-bexact[0])/delta
    assert d[0]==0 and d[1]==1
    # With zero-based coordinates, x_1=beta-d_2*x_2-d_3*x_3.
    # Thus c^T x=b_0+beta+(-d_2-2)*x_2+(-d_3-1/2)*x_3.
    coeff2=-d[2]-2;coeff3=-d[3]-Fraction(1,2)
    assert coeff2<0 and coeff3<0
    exact_x=[bexact[0]-beta,beta,Fraction(0),Fraction(0)]
    assert all(Fraction(0)<=x<=Fraction(1) for x in exact_x)
    for row,rhs in zip(Aexact,bexact):
        assert sum(a*x for a,x in zip(row,exact_x))==rhs
    exact_optimum=bexact[0]+beta
    cexact=[frac(x) for x in c]
    assert sum(a*x for a,x in zip(cexact,exact_x))==exact_optimum
    preA=np.array([[float(x) for x in Aexact[0]],[float(x) for x in d]])
    preb=np.array([float(bexact[0]),float(beta)])
    data=(preA,preb,c,l,u)
    # This is a new, separately identified preconditioned diagnostic variant.
    replay=S.one_case(data,60)
    assert replay['status']=='completed',replay['error']
    guarded=replay['hybrid_solution']
    direct=replay['reference_solution']
    raw=measure_point(saved['solution']['x'],A,b,c,l,u,exact_optimum)
    pre_guard=measure_point(guarded['x'],A,b,c,l,u,exact_optimum)
    pre_direct=measure_point(direct['x'],A,b,c,l,u,exact_optimum)
    raw['normalized_second_equation_residual']=float(abs(preA[1]@np.asarray(raw['x'])-preb[1]))
    raw['saved_shared_reference_gap']=saved['solution']['relative_reference_gap']
    raw['saved_guard_events']=saved['guards']
    raw['passes_saved_standard_checks']=max(saved['solution'][k] for k in ('scaled_equality_residual','bound_violation','relative_reference_gap'))<=1e-7
    raw['passes_independent_objective_check']=raw['independent_relative_objective_error']<=1e-7
    assert raw['passes_saved_standard_checks'] and not raw['passes_independent_objective_check']
    for result in (pre_guard,pre_direct):
        result['normalized_second_equation_residual']=float(abs(preA[1]@np.asarray(result['x'])-preb[1]))
        result['passes_independent_objective_check']=result['independent_relative_objective_error']<=1e-7
        assert result['passes_independent_objective_check']
    report={
        'purpose':'Independent analytic audit; original stress outcome retained, not substituted.',
        'index_convention':'zero-based coordinates x_0,x_1,x_2,x_3',
        'source_hashes':{'this_script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                         'saved_smoke_sha256':hashlib.sha256(smoke_path.read_bytes()).hexdigest(),
                         'guarded_driver_sha256':hashlib.sha256((HERE/'supplementary_hybrid.py').read_bytes()).hexdigest(),
                         'frozen_benchmark_sha256':hashlib.sha256((HERE/'benchmark.py').read_bytes()).hexdigest()},
        'input_provenance':'A,b reconstructed using the exact NumPy definitions of case 7 in supplementary_hybrid.smoke; the original smoke file stores solutions, not input arrays.',
        'generated_binary64_input':{'A':A.tolist(),'b':b.tolist(),'c':c.tolist(),'l':l.tolist(),'u':u.tolist(),'witness':witness.tolist()},
        'intended_exact_decimal_model':{
            'equivalent_equalities':['x_0+x_1+x_2+x_3=1.4','x_1-x_2+2*x_3=0.9'],
            'objective_identity':'c^T x=2.3-x_2-2.5*x_3',
            'optimal_x':[0.5,0.9,0.,0.],'optimal_value':2.3},
        'exact_rational_audit_of_generated_binary64_input':{
            'second_row_normalizer':str(delta),'normalized_second_row':[str(x) for x in d],
            'normalized_second_rhs':str(beta),'objective_coefficients_for_x2_x3':[str(coeff2),str(coeff3)],
            'optimal_x_rational':[str(x) for x in exact_x],'optimal_x_float':[float(x) for x in exact_x],
            'optimal_value_rational':str(exact_optimum),'optimal_value_float':float(exact_optimum),
            'proof':'Both remaining objective coefficients are strictly negative and x_2,x_3>=0. Setting x_2=x_3=0 attains the resulting upper bound, with all bounds and original equations verified exactly as rational identities.'},
        'original_saved_guarded_stress_result':raw,
        'preconditioned_variant':{
            'definition':'Exact rational row subtraction and normalization, then conversion to binary64 for new solves; rounding during this conversion is disclosed.',
            'A':preA.tolist(),'b':preb.tolist(),
            'guarded_result_checked_against_original_input':pre_guard,
            'direct_result_checked_against_original_input':pre_direct,
            'guarded_counters':{k:replay[k] for k in ('algorithm3_iterations','algorithm4_calls','guard_activations')},
            'separate_from_original_timing_and_stress_data':True},
        'conclusion':'The original near-dependent case passes shared-reference and ordinary residual checks but fails the independent objective check by about 3 percent. Geometric guards cannot compensate for the LP solver treating nearly redundant equalities within absolute tolerances. The separately preconditioned variant recovers the analytic optimum; it does not repair or replace the original outcome.'}
    S.atomic_json(HERE/'stress_independent_validation.json',report)
    narrative=f'''Independent near-dependence stress audit\n\nWith zero-based coordinates, the intended exact equations are sum(x)=1.4 and x_1-x_2+2*x_3=0.9. The latter follows by subtracting the two printed rows and dividing by 1e-8. Substituting into c^T x gives 2.3-x_2-2.5*x_3. Since x_2,x_3>=0, the exact optimum is 2.3, attained by (0.5,0.9,0,0).\n\nAn exact rational audit of the generated binary64 A and b gives optimum {float(exact_optimum):.16g}. The original saved guarded output has objective {raw['objective']:.16g}; its independent relative objective error is {raw['independent_relative_objective_error']:.10g}, despite normalized equality residual {raw['scaled_original_equality_residual']:.6g} and zero reported difference from the shared HiGHS reference. Its residual in the normalized second equation is {raw['normalized_second_equation_residual']:.10g}.\n\nThe separate preconditioned variant uses exact-rational row subtraction and normalization, followed by conversion to binary64. Guarded and direct solvers return objectives {pre_guard['objective']:.16g} and {pre_direct['objective']:.16g}, respectively, both passing the independent objective check. These new diagnostic results do not replace the original stress outcome or the original benchmark timings. The failed raw stress case demonstrates a limitation of shared-solver validation and of geometric safeguards alone on poorly conditioned equality systems.\n'''
    (HERE/'stress_independent_validation.txt').write_text(narrative)
    print(json.dumps({'exact_binary64_optimum':float(exact_optimum),'raw_objective':raw['objective'],'raw_independent_relative_error':raw['independent_relative_objective_error'],'preconditioned_guarded_objective':pre_guard['objective'],'preconditioned_direct_objective':pre_direct['objective']},indent=2))

if __name__=='__main__':main()
