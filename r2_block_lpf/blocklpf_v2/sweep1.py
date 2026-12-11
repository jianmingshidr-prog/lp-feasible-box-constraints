import sys, json
import os; _R=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # r2_block_lpf/
sys.dont_write_bytecode=True
sys.path[:0]=[_R+'/blocklpf']
import blocklpf as BL; np=BL.np
iid=sys.argv[1]; K=int(sys.argv[2]); strat=int(sys.argv[3])
BL.MASTER_OPTIONS['simplex_strategy']=strat
z=np.load(f'{_R}/exp/instances/{iid}.npz'); data=tuple(z[k].copy() for k in 'Abclu')
r=BL.run(data,K=K,limit=300)
print(json.dumps({'iid':iid,'K':K,'strategy':strat,'status':r['status'],'wall':round(r['wall_s'],2),'outer':r['outer_iterations'],'pool':r.get('pool_size'),'master':round(r.get('master_wall_s',0),2),'simplex':r.get('master_simplex_iterations'),'phaseI':round(r.get('phase_i_s',0),2)}))
