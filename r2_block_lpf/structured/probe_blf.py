import os
for v in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'): os.environ[v]='1'
import numpy as np, time, sys
_R=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0]=[_R+'/blocklpf_v3']
import blocklpf_v3 as BL
BL.OPT.update({'prune_after':5,'prune_budget':20,'init_vc':True,'strategy':1})
m,n,pr,kmul,p1=int(sys.argv[1]),int(sys.argv[2]),sys.argv[3],float(sys.argv[4]),sys.argv[5]
rng=np.random.default_rng(1)
A=rng.uniform(0,1,(m,n)); xb=rng.uniform(0,1,n); b=A@xb; c=rng.uniform(-1,1,n)
l=np.zeros(n); u=np.ones(n)
o=BL.run((A,b,c,l,u),K=max(1,round(kmul*m)),pricing=pr,phase1=p1)
x=o['x']; print(pr,kmul,p1,o['status'],o['error'][:80],round(o['wall_s'],2),'phaseI',round(o.get('phase_i_s',0),2),'it',o.get('outer_iterations'),o.get('phase_i_iterations'),'obj',c@x if x is not None else None,'res',np.max(abs(A@x-b)) if x is not None else None,'master_s',round(o.get('master_wall_s',0),2))
