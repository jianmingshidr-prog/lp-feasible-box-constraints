import sys, time, cProfile, pstats, io
import os; _R=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # r2_block_lpf/
sys.dont_write_bytecode=True
sys.path[:0]=[_R+'/blocklpf']
import blocklpf as BL; np=BL.np
iid=sys.argv[1]; K=int(sys.argv[2])
z=np.load(f'{_R}/exp/instances/{iid}.npz'); data=tuple(z[k].copy() for k in 'Abclu')
pr=cProfile.Profile(); pr.enable()
r=BL.run(data,K=K,limit=300)
pr.disable()
print(r['status'],round(r['wall_s'],2),'outer',r['outer_iterations'],'pool',r['pool_size'],'master',round(r['master_wall_s'],2),'solves',r['master_solves'],'simplex',r['master_simplex_iterations'],'reuse',r['reuse_hits'],r['reuse_fallbacks'],'phaseI',round(r['phase_i_s'],2),'init',r['initial_pool'])
s=io.StringIO(); pstats.Stats(pr,stream=s).sort_stats('tottime').print_stats(14); print(s.getvalue()[-3500:])
