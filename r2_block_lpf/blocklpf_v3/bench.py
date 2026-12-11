import sys, json, time
import os; _R=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # r2_block_lpf/
sys.dont_write_bytecode=True
sys.path[:0]=[_R+'/blocklpf_v2',_R+'/blocklpf']
import blocklpf_v2 as BL; np=BL.np
iid, cfgname, kmul = sys.argv[1], sys.argv[2], float(sys.argv[3])
CFG={'v1':{}, 'strat1':{'strategy':1}, 'flip2':{'extra_flips':2}, 'prune5':{'prune_after':5,'prune_budget':20},
     'initvc':{'init_vc':True}, 'combo':{'strategy':1,'extra_flips':2,'prune_after':5,'init_vc':True},
     'ip':{'prune_after':5,'init_vc':True}, 'ipf':{'extra_flips':2,'prune_after':5,'init_vc':True}, 'ips':{'strategy':1,'prune_after':5,'init_vc':True}}[cfgname]
BL.OPT.update(CFG)
z=np.load(f'{_R}/exp/instances/{iid}.npz'); data=tuple(z[k].copy() for k in 'Abclu')
ref=np.load(f'{_R}/exp/instances/{iid}.ref.npy')
m=data[0].shape[0]; K=max(1,int(round(kmul*m)))
r=BL.run(data,K=K,limit=300)
x=r.get('x'); c=data[2]; fref=float(c@ref)
err=abs(float(c@x)-fref)/(1+abs(fref)) if x is not None else None
print(json.dumps({'iid':iid,'cfg':cfgname,'kmul':kmul,'K':K,'status':r['status'],'wall':round(r['wall_s'],3),'outer':r.get('outer_iterations'),'pool':r.get('pool_size'),'master':round(r.get('master_wall_s',0),2),'simplex':r.get('master_simplex_iterations'),'extra':r.get('extra_columns'),'pruned':r.get('pruned_columns'),'relerr':err}),flush=True)
