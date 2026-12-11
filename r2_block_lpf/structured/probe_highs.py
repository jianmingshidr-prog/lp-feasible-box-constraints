import os
for v in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'): os.environ[v]='1'
import numpy as np, time, sys
from scipy.optimize import linprog
m,n=int(sys.argv[1]),int(sys.argv[2])
rng=np.random.default_rng(1)
A=rng.uniform(0,1,(m,n)); xb=rng.uniform(0,1,n); b=A@xb; c=rng.uniform(-1,1,n)
for meth in ['highs-ds','highs-ipm']:
    t=time.perf_counter(); r=linprog(-c,A_eq=A,b_eq=b,bounds=(0,1),method=meth,options={'presolve':True})
    print(meth,round(time.perf_counter()-t,2),r.status,-r.fun, r.nit)
