"""HiGHS detail on one structured instance: presolve time alone; IPM with and without crossover
(IPM and crossover iteration counts, time split); dual and primal simplex. One JSON line per variant."""
import os
for v in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'): os.environ[v]='1'
import sys, json, time, gc
import numpy as np, scipy.sparse as sp
from scipy.optimize._highspy import _core as H
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE)
from run_struct_gen import generate
fam,m,n,seed=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4])
A,b,c,l,u=generate(fam,m,n,seed)
def model():
    Ac=sp.csc_matrix(A); lp=H.HighsLp(); lp.num_col_=n; lp.num_row_=m
    lp.col_cost_=-c; lp.col_lower_=l; lp.col_upper_=u; lp.row_lower_=b; lp.row_upper_=b
    lp.a_matrix_.format_=H.MatrixFormat.kColwise; lp.a_matrix_.start_=Ac.indptr; lp.a_matrix_.index_=Ac.indices; lp.a_matrix_.value_=Ac.data
    h=H._Highs(); h.setOptionValue('output_flag',False); h.setOptionValue('threads',1); h.setOptionValue('time_limit',300.)
    h.passModel(lp); return h
iid=f'{fam}_m{m}_n{n}_s{seed}'
h=model(); t=time.perf_counter(); h.presolve(); tp=time.perf_counter()-t
print(json.dumps({'instance':iid,'variant':'presolve_only','presolve_s':tp}),flush=True); del h; gc.collect()
variants=[('ipm_crossover',dict(solver='ipm',run_crossover='on')),('ipm_nocrossover',dict(solver='ipm',run_crossover='off')),
          ('ipm_crossover_np',dict(solver='ipm',run_crossover='on',presolve='off')),('ipm_nocrossover_np',dict(solver='ipm',run_crossover='off',presolve='off')),
          ('dual_simplex',dict(solver='simplex',simplex_strategy=1)),('dual_simplex_np',dict(solver='simplex',simplex_strategy=1,presolve='off'))]
if n<=10000: variants+= [('primal_simplex',dict(solver='simplex',simplex_strategy=4)),('primal_simplex_np',dict(solver='simplex',simplex_strategy=4,presolve='off'))]
for name,opt in variants:
    h=model()
    for k,v in opt.items(): h.setOptionValue(k,v)
    t=time.perf_counter(); h.run(); w=time.perf_counter()-t
    info=h.getInfo(); x=np.asarray(h.getSolution().col_value)
    rec={'instance':iid,'variant':name,'status':str(h.getModelStatus()),'wall_s':w,'obj':float(c@x),
         'eq_residual':float(np.max(abs(A@x-b))/(1+np.max(abs(b)))),'bound_violation':float(max(0,np.max(l-x),np.max(x-u))),
         'ipm_iterations':int(info.ipm_iteration_count),'crossover_iterations':int(info.crossover_iteration_count),'simplex_iterations':int(info.simplex_iteration_count)}
    if name.startswith('ipm_crossover'):
        rec['crossover_s_est']=None
    print(json.dumps(rec),flush=True); del h; gc.collect()
