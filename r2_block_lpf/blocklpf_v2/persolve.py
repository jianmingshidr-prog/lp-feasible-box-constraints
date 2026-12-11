import sys; sys.dont_write_bytecode=True
import os; _R=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # r2_block_lpf/
sys.path[:0]=[_R+'/blocklpf_v2',_R+'/blocklpf']
import blocklpf_v2 as BL; np=BL.np
z=np.load(_R+'/exp/instances/dense_m200_n1000_s20261210.npz'); data=tuple(z[k].copy() for k in 'Abclu')
x, st = BL.solve(data, K=100)
print(st['_master'].per_solve); print('phaseI', st['phase_i_s'], 'init', st['initial_pool'])
