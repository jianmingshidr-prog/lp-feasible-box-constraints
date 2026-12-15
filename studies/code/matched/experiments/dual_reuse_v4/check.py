#!/usr/bin/env python3
"""Correctness tests on constructed inputs; never a performance comparison."""
from pathlib import Path
from types import SimpleNamespace
import hashlib
import json
import fastpath as F

np, H, P = F.np, F.H, F.P


def main():
    basic, lower = H.HighsBasisStatus.kBasic, H.HighsBasisStatus.kLower
    def basis(valid=True, columns=None, rows=None):
        return SimpleNamespace(valid=valid, col_status=columns or [basic,basic,lower],
                               row_status=rows or [lower,lower])
    cases = [
        ('full_positive', basis(), [.4,.6,0.], True),
        ('degenerate', basis(), [0.,1.,0.], False),
        ('near_zero_basic', basis(), [1e-12,1.,0.], False),
        ('negative_basic', basis(), [-.1,1.1,0.], False),
        ('nonzero_nonbasic', basis(), [.4,.6,1e-15], False),
        ('basic_row', basis(rows=[basic,lower]), [.4,.6,0.], False),
        ('invalid_basis', basis(valid=False), [.4,.6,0.], False),
        ('wrong_dimensions', basis(), [.4,.6], False),
        ('not_full', basis(columns=[basic,lower,lower]), [1.,0.,0.], False),
        ('nonfinite_weight', basis(), [float('nan'),.6,0.], False),
    ]
    guard_rows=[]
    for name, b, weights, expected in cases:
        result=F.basis_flags(b,np.asarray(weights),2)
        assert result['full_positive_basis'] is expected,(name,result)
        guard_rows.append({'case':name,'expected_eligible':expected,'passed':True})

    # A full master basis can represent a point interior to the original
    # feasible segment. Compare both directions at this identical state.
    A=np.array([[1.,1.]]); b=np.array([1.]); c=np.array([1.,2.])
    l=np.zeros(2); u=np.ones(2); data=(A,b,c,l,u)
    V=np.array([[0.,1.],[0.,1.]])
    master=F.BasisMaster(A,b,c,V); res=master.solve(); gamma=-res.fun
    q=np.array([1.,4.])
    normal_rec=P.Recorder(data,2.); fast_rec=P.Recorder(data,2.)
    normal,_=F.ORIGINAL_GEOMETRY(V,res,A,b,c,q,gamma,normal_rec,1)
    old_svd,old_lstsq,old_compress=np.linalg.svd,np.linalg.lstsq,P.B.compress
    def forbidden(*args,**kwargs): raise AssertionError('full-support path used SVD/least-squares/compression')
    np.linalg.svd,np.linalg.lstsq,P.B.compress=forbidden,forbidden,forbidden
    try:
        fast,event=F.fast_geometry(V,res,A,b,c,q,gamma,fast_rec,1)
    finally:
        np.linalg.svd,np.linalg.lstsq,P.B.compress=old_svd,old_lstsq,old_compress
    assert event['dual_reuse']['used'] and np.max(abs(fast-normal))<1e-12
    pi=-fast[:-1]/fast[-1]; d=c-A.T@pi
    assert np.max(abs(pi-np.array([1.5])))<1e-12
    assert np.max(abs(d-np.array([-.5,.5])))<1e-12
    assert np.array_equal(P.B.box_vertex(d,l,u),np.array([0.,1.]))
    assert abs(gamma-1.5)<1e-12 and np.max(abs(res.primal-np.array([.5,.5])))<1e-12
    flags=event['dual_reuse']['basis']

    rejected=[]
    for name,marginals in [('nonfinite',np.array([np.nan,0.])),
                           ('wrong_sign',-res.eqlin.marginals.copy())]:
        fake=SimpleNamespace(**vars(res)); fake.eqlin=SimpleNamespace(marginals=marginals)
        rec=P.Recorder(data,2.)
        direction,ev=F.fast_geometry(V,fake,A,b,c,q,gamma,rec,1)
        assert not ev['dual_reuse']['used'] and direction is not None,(name,ev)
        assert rec.state['dual_reuse_numerical_rejections']==1
        assert np.max(abs(direction-normal))<1e-12
        rejected.append({'case':name,'reason':ev['dual_reuse']['reason'],'original_geometry_retained':True})
    direction,reason,_=F.checked_direction(master,res,A,b,c,np.array([1.,gamma]),gamma,flags)
    assert direction is None and reason=='near_zero_reused_direction',reason
    rejected.append({'case':'zero_direction','reason':reason})

    problems=[
        ('two_variable',(np.array([[1.,-2.]]),np.zeros(1),np.array([2.,1.]),np.zeros(2),np.ones(2))),
        ('dependent_rows',(np.array([[1.,1.],[2.,2.]]),np.array([1.,2.]),np.array([1.,2.]),np.zeros(2),np.ones(2))),
        ('fixed_box',(np.array([[1.,1.]]),np.array([3.]),np.array([2.,-1.]),np.array([1.,2.]),np.array([1.,2.]))),
        ('zero_rows',(np.zeros((1,3)),np.zeros(1),np.array([1.,-2.,3.]),np.zeros(3),np.ones(3))),
    ]
    problems.extend((family,P.B.generate(family,4,16,19801023))
                    for family in ('fhyz2009','dense_feasible','designed_degenerate'))
    results=[]
    for name,data in problems:
        A,b,c,l,u=data
        ref=float(-P.B.lp(-c,A,b,list(zip(l,u))).fun)
        improved=F.run_method(data,5.,ref)
        assert P.PersistentMaster is F.ORIGINAL_MASTER and P.G.geometric_direction is F.ORIGINAL_GEOMETRY
        assert improved['successful'],(name,improved['status'],improved['error'])
        state=improved['hybrid_state']; traces=state['support_trace']
        assert state['dual_reuse_attempts']==state['geometry_calls']==len(traces)
        assert state['dual_reuse_hits']+state['dual_reuse_fallbacks']==state['dual_reuse_attempts']
        assert state['dual_reuse_hits']==sum(t['dual_reuse']['used'] for t in traces)
        for t in traces:
            f=t['dual_reuse']['basis']
            if t['dual_reuse']['used']:
                assert f['full_positive_basis'] and f['basic_column_count']==A.shape[0]+1 and f['basic_row_count']==0
                solve=improved['master_solve_trace'][t['dual_reuse']['master_solve_index']-1]
                assert solve['dual_reuse_basis']==f
        if name in ('dependent_rows','zero_rows','fixed_box'): assert state['dual_reuse_hits']==0
        support=improved['final_master_support']
        rebuilt=np.asarray(support['vertices']).T@np.asarray(support['weights'])
        assert np.max(abs(rebuilt-np.asarray(improved['terminal_point']['x'])))<1e-8
        baseline=P.run_method(data,'dual',5.,ref)
        assert baseline['successful'] and baseline['hybrid_state']['geometry_calls']==0
        assert all('dual_reuse_basis' not in s for s in baseline['master_solve_trace'])
        old=P.run_method(data,'affine',5.,ref)
        assert old['successful'] and 'dual_reuse_hits' not in old['hybrid_state']
        results.append({'case':name,'objective':improved['terminal_point']['objective'],
                        'reference':ref,'dual_reuse_hits':state['dual_reuse_hits'],
                        'dual_reuse_fallbacks':state['dual_reuse_fallbacks'],
                        'all_three_methods_accurate':True})
    assert sum(x['dual_reuse_hits'] for x in results)>0

    # Scoped patches are restored even if the underlying driver itself raises.
    original_run=P.run_method
    def forced_failure(*args,**kwargs): raise RuntimeError('deliberate driver failure')
    P.run_method=forced_failure
    try:
        try: F.run_method(problems[0][1],5.,0.)
        except RuntimeError as exc: assert str(exc)=='deliberate driver failure'
        else: raise AssertionError('expected exception')
        assert P.PersistentMaster is F.ORIGINAL_MASTER and P.G.geometric_direction is F.ORIGINAL_GEOMETRY
    finally: P.run_method=original_run
    report={'passed':True,'kind':'constructed_input_correctness_only_no_timing_claim',
            'basis_guard_cases':guard_rows,'same_state_direction_error':float(np.max(abs(fast-normal))),
            'same_state_residual':d.tolist(),'full_support_avoids_svd_lstsq_compression':True,
            'numerical_rejection_cases':rejected,'small_solves':results,
            'baseline_implementation_unmodified':True,'patch_restoration_on_exception':True,
            'versions':{'numpy':np.__version__,'scipy':P.B.scipy.__version__,'highs':H._Highs().version()},
            'source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                             for p in (Path(__file__),Path(F.__file__))}}
    (F.HERE/'checks.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'passed':True,'basis_guard_tests':len(guard_rows),'small_solves':3*len(problems),
                      'full_support_svd_calls':0,'same_state_direction_error':report['same_state_direction_error']}))


if __name__=='__main__': main()
