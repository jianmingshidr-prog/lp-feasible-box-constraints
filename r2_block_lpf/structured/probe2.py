import os
for v in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'): os.environ[v]='1'
import numpy as np, sys
from highs_direct import highs_solve
m,n=int(sys.argv[1]),int(sys.argv[2])
rng=np.random.default_rng(1)
A=rng.uniform(0,1,(m,n)); xb=rng.uniform(0,1,n); b=A@xb; c=rng.uniform(-1,1,n)
for s,k in [('simplex',1),('simplex',4),('ipm',0)]:
    r=highs_solve(A,b,c,np.zeros(n),np.ones(n),s,k); print(s,k,r['status'],round(r['run_s'],3),round(r['total_s'],3),r['obj'],r['iters'])
