"""Bug check: geometric direction computed independently by least squares (dual reuse OFF).
Per geometric step log: compressed support s vs m+K, whether a nondegenerate full basis exists,
angle between the LS direction and the dual direction (-pi,1), and whether the chosen vertices differ."""
import os
for v in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'): os.environ[v]='1'
import sys, json
_R=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0]=[_R+'/blocklpf_v3']
import blocklpf_v3 as BL; np=BL.np
iid, kmul = sys.argv[1], float(sys.argv[2])
BL.OPT.update({'prune_after':5,'prune_budget':20,'init_vc':True,'strategy':1})
z=np.load(f'{_R}/exp/instances/{iid}.npz'); data=tuple(z[k].copy() for k in 'Abclu')
A,b,c,l,u=data; m,n=A.shape; K=max(1,round(kmul*m))
LOG=[]
orig=BL.geometric_direction
def wrapped(master,res,A_,b_,c_,q,gamma,info):
    v=orig(master,res,A_,b_,c_,q,gamma,info)
    vr,why=BL.reuse_direction(master,res,A_,b_,c_,q,gamma,{'guards':{}})
    pi=res['pi']; dd=np.r_[-pi,1.]
    rec={'s':info.get('last_compressed_support'),'full':master.rows,'nondeg_full_basis':vr is not None,'why':why}
    if v is not None:
        cosang=float(abs(v@dd)/(np.linalg.norm(v)*np.linalg.norm(dd)))
        rec['angle_deg']=float(np.degrees(np.arccos(min(1.,cosang))))
        M=np.vstack((A_,c_))
        cg=BL.box_vertex(M.T@v,l,u,minimize=True); dm=c_-A_.T@pi; cd=BL.box_vertex(dm,l,u)
        mat=np.abs(dm)>1e-9*(1+np.max(np.abs(dm)))
        rec['differs']=bool(not np.array_equal(cg,cd)); rec['differs_material']=bool(not np.array_equal(cg[mat],cd[mat]))
        if vr is not None:
            rec['angle_vs_reuse_deg']=float(np.degrees(np.arccos(min(1.,abs(v@vr)/(np.linalg.norm(v)*np.linalg.norm(vr))))))
    LOG.append(rec); return v
BL.geometric_direction=wrapped
o=BL.run(data,K=K,pricing='geometric',reuse=False,limit=300.)
x=o['x']; ref=float(c@np.load(f'{_R}/exp/instances/{iid}.ref.npy'))
steps=len(LOG); full=[r for r in LOG if r['s'] is not None and r['s']>=r['full']]; nd=[r for r in LOG if r['nondeg_full_basis']]
summary={'iid':iid,'K':K,'status':o['status'],'relerr':abs(c@x-ref)/(1+abs(ref)) if x is not None else None,'steps':steps,
 'outer':o.get('outer_iterations'),'safeguard':o.get('safeguard_calls'),
 'steps_full_support':len(full),'steps_nondeg_full_basis':len(nd),
 'differs_material':sum(r.get('differs_material',False) for r in LOG),
 'differs_material_when_full':sum(r.get('differs_material',False) for r in nd),
 'max_angle_when_full_deg':max([r.get('angle_deg',0) for r in nd],default=None),
 'max_angle_vs_reuse_deg':max([r.get('angle_vs_reuse_deg',0) for r in nd],default=None),
 'median_angle_when_notfull_deg':float(np.median([r['angle_deg'] for r in LOG if not r['nondeg_full_basis'] and 'angle_deg' in r])) if any(not r['nondeg_full_basis'] and 'angle_deg' in r for r in LOG) else None,
 'differs_material_when_notfull':sum(r.get('differs_material',False) for r in LOG if not r['nondeg_full_basis']),
 'steps_notfull':sum(not r['nondeg_full_basis'] for r in LOG)}
print(json.dumps(summary),flush=True)
