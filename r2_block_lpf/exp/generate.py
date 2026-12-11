#!/usr/bin/env python3
"""Generate instances for a stage, solve the untimed HiGHS reference, record checks."""
import sys, json, hashlib, time
sys.dont_write_bytecode = True
from common import *
sys.path.insert(0, str(ROOT/'code_dec1'))
import benchmark as B

stage = int(sys.argv[1])
INST.mkdir(exist_ok=True)
manifest_path = HERE/'instance_manifest.json'
manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else []
have = {r['id'] for r in manifest}
for n in STAGES[stage]:
    for ratio in RATIOS:
        m = n//ratio
        for fam in FAMILIES:
            for seed in SEEDS:
                iid = instance_id(fam, m, n, seed)
                if iid in have:
                    continue
                A, b, c, l, u = generate(fam, m, n, seed)
                path = INST/f'{iid}.npz'
                np.savez_compressed(path, A=A, b=b, c=c, l=l, u=u)
                t = time.perf_counter()
                r = B.lp(-c, A, b, list(zip(l, u)))
                ref_t = time.perf_counter()-t
                x = r.x
                vc = np.where(c > 0, u, l)
                sv = np.linalg.svd(A, compute_uv=False)
                rec = {'id': iid, 'family': fam, 'm': m, 'n': n, 'seed': seed, 'file': path.name,
                       'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                       'rank': int(np.linalg.matrix_rank(A)), 'full_row_rank': bool(np.linalg.matrix_rank(A) == m),
                       'cond_A': float(sv[0]/sv[-1]), 'row_norm_ratio': float(np.max(np.linalg.norm(A, axis=1))/np.min(np.linalg.norm(A, axis=1))),
                       'feasible': bool(r.success), 'reference_objective': float(c@x),
                       'reference_eq_residual': float(np.max(abs(A@x-b))/(1+np.max(abs(b)))),
                       'box_maximum_c_v(c)': float(c@vc),
                       'constraints_bind': bool(c@vc-c@x > 1e-6*(1+abs(c@vc))),
                       'optimum_not_box_maximizer': bool(np.max(abs(x-vc)) > 1e-9),
                       'fractional_coordinates': int(np.sum((x > l+1e-9) & (x < u-1e-9))),
                       'reference_solve_s': ref_t}
                rec['nontrivial'] = rec['constraints_bind'] and rec['optimum_not_box_maximizer']
                np.save(INST/f'{iid}.ref.npy', x)
                manifest.append(rec); print(json.dumps({k: rec[k] for k in ('id', 'rank', 'cond_A', 'feasible', 'nontrivial', 'fractional_coordinates')}), flush=True)
manifest_path.write_text(json.dumps(manifest, indent=1))
