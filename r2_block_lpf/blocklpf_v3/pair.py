"""Paired comparison of pricing rules on one instance; prints one JSON line. Single thread."""
import os
for v in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'): os.environ[v]='1'
import sys, json
_R=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0]=[_R+'/blocklpf_v3']
import blocklpf_v3 as BL; np=BL.np
iid, pricing, kmul = sys.argv[1], sys.argv[2], float(sys.argv[3])
BL.OPT.update({'prune_after':5,'prune_budget':20,'init_vc':True,'strategy':1})
z=np.load(f'{_R}/exp/instances/{iid}.npz'); data=tuple(z[k].copy() for k in 'Abclu')
ref=float(data[2]@np.load(f'{_R}/exp/instances/{iid}.ref.npy'))
m=data[0].shape[0]; K=max(1,round(kmul*m))
o=BL.run(data,K=K,pricing=pricing,limit=300.)
x=o.pop('x'); val=float(data[2]@x) if x is not None else None
keys=['status','error','wall_s','outer_iterations','zero_gain_additions','block_columns_added','master_simplex_iterations','safeguard_calls','hybrid_geo_calls','hybrid_geo_columns','hybrid_identical','geometric_rejections','pool_size']
r={k:o.get(k) for k in keys}; r.update(iid=iid,pricing=pricing,kmul=kmul,K=K,obj=val,ref=ref)
if ref is not None and val is not None: r['relerr']=abs(val-ref)/(1+abs(ref))
print(json.dumps(r),flush=True)
