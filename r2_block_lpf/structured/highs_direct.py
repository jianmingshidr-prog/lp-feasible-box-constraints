"""HiGHS on the explicit LP, single thread; times the solver run only (model already passed) and the total."""
import numpy as np, time
from scipy.optimize._highspy import _core as H
import scipy.sparse as sp

def highs_solve(A, b, c, l, u, solver='simplex', strategy=1, presolve='on', limit=300.):
    t0 = time.perf_counter()
    m, n = A.shape
    Acsc = sp.csc_matrix(A)
    lp = H.HighsLp()
    lp.num_col_ = n; lp.num_row_ = m
    lp.col_cost_ = -c; lp.col_lower_ = l; lp.col_upper_ = u
    lp.row_lower_ = b; lp.row_upper_ = b
    lp.a_matrix_.format_ = H.MatrixFormat.kColwise
    lp.a_matrix_.start_ = Acsc.indptr; lp.a_matrix_.index_ = Acsc.indices; lp.a_matrix_.value_ = Acsc.data
    h = H._Highs()
    h.setOptionValue('output_flag', False); h.setOptionValue('threads', 1)
    h.setOptionValue('solver', solver); h.setOptionValue('presolve', presolve)
    h.setOptionValue('time_limit', limit)
    if solver == 'simplex':
        h.setOptionValue('simplex_strategy', strategy)
    if solver == 'ipm':
        h.setOptionValue('run_crossover', 'on')
    h.passModel(lp)
    t1 = time.perf_counter()
    h.run()
    t2 = time.perf_counter()
    st = h.getModelStatus()
    x = np.asarray(h.getSolution().col_value)
    return {'status': str(st), 'ok': st == H.HighsModelStatus.kOptimal, 'run_s': t2-t1, 'total_s': t2-t0,
            'obj': float(c@x) if len(x) else None, 'x': x, 'iters': int(h.getInfo().simplex_iteration_count)}
