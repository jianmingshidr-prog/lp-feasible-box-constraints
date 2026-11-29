#!/usr/bin/env python3
"""Read saved observations and verify them; never rerun a numerical solver."""
from collections import Counter
import json
from pathlib import Path
import driver as D

np, HERE, EXP = D.np, D.HERE, D.EXP


def main():
    protocol = json.loads((HERE/'protocol.json').read_text())
    protocol_hash = D.sha(HERE/'protocol.json')
    assert protocol['source_sha256'] == D.source_hashes(), 'frozen source changed'
    expected = {r['run_id']: r for r in protocol['schedule']}
    files = {p.stem:p for p in (HERE/'runs').glob('*.json')}
    assert set(files) == set(expected), (len(files), len(expected), 'incomplete or unexpected records')
    data_cache = {}
    counts = Counter()
    max_objective_recompute_error = max_support_reconstruction_error = 0.
    for run_id, path in sorted(files.items()):
        r = json.loads(path.read_text())
        item = expected[run_id]
        assert r['protocol_sha256'] == protocol_hash
        for key in ('stage','method','family','m','n','seed','order_position','limit_s'):
            assert r[key] == item[key], (run_id,key)
        source = EXP/item['file']
        assert D.sha(source) == item['sha256'] == r['input_sha256']
        if item['instance_id'] not in data_cache:
            with np.load(source) as z:
                data_cache[item['instance_id']] = tuple(z[k].copy() for k in ('A','b','c','l','u'))
        A,b,c,l,u = data_cache[item['instance_id']]
        point = r.get('terminal_point')
        independently_accurate = False
        if point is not None:
            x = np.asarray(point['x'])
            assert x.shape == c.shape and np.all(np.isfinite(x)), run_id
            objective = float(c@x)
            error = abs(objective-point['objective'])/(1+abs(objective))
            max_objective_recompute_error = max(max_objective_recompute_error,error)
            assert error < 1e-12, run_id
            values = {'scaled_equality_residual':float(np.max(abs(A@x-b))/(1+np.max(abs(b)))),
                      'bound_violation':float(max(0.,np.max(l-x),np.max(x-u))),
                      'relative_reference_gap':float(abs(objective-r['reference_objective'])/(1+abs(r['reference_objective'])))}
            for key,value in values.items():
                assert abs(value-point[key]) < 1e-12*(1+abs(value)),(run_id,key)
            independently_accurate = max(values.values()) <= 1e-7
            if item['family'] == 'designed_degenerate':
                C=c.reshape(-1,4)
                analytic=float(np.sum(C[:,0]+C[:,2]+np.maximum(C[:,1],C[:,3])))
                assert abs(analytic-r['analytic_objective']) < 1e-12*(1+abs(analytic))
                independently_accurate &= abs(objective-analytic)/(1+abs(analytic)) <= 1e-7
        assert r['successful'] == (r['status']=='completed')
        if r['successful']:
            assert r['solver_status']=='completed' and independently_accurate, run_id
        elif r['solver_status']=='completed':
            assert r['status']=='accuracy_failure' and not independently_accurate, run_id
        if item['method'].startswith('persistent_'):
            state = r['hybrid_state']
            assert state['algorithm4_calls']==len(state['safeguard_trace'])
            assert state['master_solves_completed']==len(state['master_trace'])
            appends = r['column_append_trace']
            assert len(appends)==state['geometric_additions']+state['dual_additions']
            assert all(a['basis_valid_before'] and a['basis_valid_after'] for a in appends)
            solves = r['master_solve_trace']
            assert all(s['basis_valid_at_start'] for s in solves[1:])
            if item['method']=='persistent_dual':
                assert state['geometry_calls']==0 and not state['support_trace']
            previous_pool, previous_objective = 0, -np.inf
            for event in state['master_trace']:
                assert event['cumulative_pool_size']>=previous_pool
                assert event['objective']>=previous_objective-1e-8*(1+abs(previous_objective)) if np.isfinite(previous_objective) else True
                assert event['scaled_equality_residual']<=1e-7 and event['bound_violation']<=1e-7
                previous_pool,previous_objective=event['cumulative_pool_size'],event['objective']
            support = r.get('final_master_support')
            if support:
                V,w=np.asarray(support['vertices']).T,np.asarray(support['weights'])
                assert V.shape==(len(c),len(w)) and np.all(w>0)
                assert np.max(np.minimum(abs(V-l[:,None]),abs(V-u[:,None])))<1e-12
                difference=float(np.max(abs(V@w-np.asarray(point['x']))))
                max_support_reconstruction_error=max(max_support_reconstruction_error,difference)
                assert difference<1e-6,run_id
        counts[(item['stage'],item['method'],r['status'])]+=1
    report={'passed':True,'attempts':len(files),'inputs':len(data_cache),
            'protocol_sha256':protocol_hash,'frozen_sources_unchanged':True,
            'run_sha256':{str(path.relative_to(HERE)):D.sha(path) for _,path in sorted(files.items())},
            'validator_sha256':D.sha(Path(__file__)),
            'input_hashes_unchanged':True,'successful_points_revalidated':True,
            'persistent_basis_reuse_verified':True,'counter_and_pool_invariants_verified':True,
            'max_objective_recompute_relative_error':max_objective_recompute_error,
            'max_positive_support_reconstruction_error':max_support_reconstruction_error,
            'counts':[{'stage':k[0],'method':k[1],'status':k[2],'count':v} for k,v in sorted(counts.items())]}
    D.save(HERE/'validation.json',report)
    print(json.dumps(report))


if __name__=='__main__':main()
