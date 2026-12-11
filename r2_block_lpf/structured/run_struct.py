"""One structured instance: all methods in turn, one JSON line per method. Single thread."""
import os
for v in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'): os.environ[v]='1'
import sys, json, time, gc, hashlib
import numpy as np
HERE=os.path.dirname(os.path.abspath(__file__)); _R=os.path.dirname(HERE)
sys.path[:0]=[HERE, _R+'/blocklpf_v3']
import blocklpf_v3 as BL
from highs_direct import highs_solve
BL.OPT.update({'prune_after':5,'prune_budget':20,'init_vc':True,'strategy':1})
FAMS=('fewrows','knapsack')

def generate(fam,m,n,seed):
    rng=np.random.default_rng([seed,n,m,FAMS.index(fam)])
    if fam=='fewrows':
        A=rng.uniform(0,1,(m,n)); xb=rng.uniform(0,1,n); b=A@xb; c=rng.uniform(-1,1,n)
    else:
        A=rng.uniform(1,10,(m,n)); c=A.mean(0)*rng.uniform(.5,1.5,n); b=.3*A.sum(1)
    return A,b,c,np.zeros(n),np.ones(n)

fam,m,n,seed=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4])
data=generate(fam,m,n,seed); A,b,c,l,u=data
iid=f'{fam}_m{m}_n{n}_s{seed}'
h=hashlib.sha256(); [h.update(np.ascontiguousarray(z).tobytes()) for z in data]
out=[]
def check(x):
    if x is None or len(x)!=n: return None,None
    return float(np.max(abs(A@x-b))/(1+np.max(abs(b)))), float(max(0.,np.max(l-x),np.max(x-u)))
methods=['highs_dual','highs_dual_np','highs_ipm','highs_ipm_np']+(['highs_primal'] if n<=10000 else [])+['blf_dual','blf_stall']
if len(sys.argv)>5 and sys.argv[5]=='blf': methods=[x for x in methods if x.startswith('blf')]
elif len(sys.argv)>5: methods=[x for x in methods if x in sys.argv[5].split(',')]
for meth in methods:
    gc.collect()
    rec={'instance':iid,'family':fam,'m':m,'n':n,'seed':seed,'method':meth,'data_sha256':h.hexdigest()}
    try:
        if meth.startswith('highs'):
            s,k={'highs_dual':('simplex',1),'highs_ipm':('ipm',0),'highs_primal':('simplex',4),'highs_dual_np':('simplex',1),'highs_ipm_np':('ipm',0)}[meth]
            r=highs_solve(A,b,c,l,u,s,k,presolve='off' if meth.endswith('_np') else 'on'); x=r.pop('x')
            rec.update(status='completed' if r['ok'] else r['status'],wall_s=r['run_s'],total_s=r['total_s'],obj=r['obj'],iters=r['iters'])
        else:
            o=BL.run(data,K=max(1,2*m),pricing=meth.split('_')[1],phase1='self',limit=300.)
            x=o.pop('x')
            rec.update(status=o['status'],error=o['error'],wall_s=o['wall_s'],total_s=o['wall_s'],obj=float(c@x) if x is not None else None,
                       outer_iterations=o.get('outer_iterations'),phase_i_s=o.get('phase_i_s'),phase_i_iterations=o.get('phase_i_iterations'),
                       master_wall_s=o.get('master_wall_s'),master_simplex_iterations=o.get('master_simplex_iterations'),pool_size=o.get('pool_size'),
                       stalled_steps=o.get('stalled_steps'),hybrid_geo_calls=o.get('hybrid_geo_calls'),hybrid_geo_columns=o.get('hybrid_geo_columns'))
        rec['eq_residual'],rec['bound_violation']=check(x)
    except Exception as e:
        rec.update(status='crashed',error=f'{type(e).__name__}: {e}'[:300])
    print(json.dumps(rec),flush=True)
