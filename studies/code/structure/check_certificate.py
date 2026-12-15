"""Post-run exact check of the first geometric candidate for the six supplied-start LPs."""
from fractions import Fraction as Q
from pathlib import Path
import json, gzip
from pilot import np, ROOT, SEEDS, GROUPS, F, sha

def check():
    rows=[]
    for family in GROUPS:
        for seed in SEEDS:
            name=f'{family}_{seed}'
            stem=f'{name}__supplied__{F}'
            path=ROOT/'records'/(stem+'.npz')
            record=json.loads(gzip.decompress((ROOT/'records'/(stem+'.json.gz')).read_bytes()))
            src=ROOT/'inputs'/(name+'.npz')
            assert sha(path)==record['trace_sha256'] and sha(src)==record['input_sha256']
            with np.load(src) as z:
                assert np.array_equal(z['A'],np.repeat(np.eye(12),80,axis=1))
                assert np.all(z['b']==40) and np.all(z['l']==0) and np.all(z['u']==1)
                c=[Q(float(v)) for v in z['c']]
            with np.load(path) as z:
                assert list(z['kind'][:3])==['initial','master','master']
                assert np.all(z['x'][:2]==.5)
                observed=[Q(float(v)) for v in z['x'][2]]
            price=sum(c)/len(c)
            assert all(v!=price for v in c)
            x=[int(v>price) for v in c]
            totals=[sum(x[i:i+80]) for i in range(0,len(c),80)]
            feasible=all(t==40 for t in totals)
            upper=480*price+sum(max(Q(0),v-price) for v in c)
            objective=sum(v*t for v,t in zip(c,x))
            optimum=sum(sum(sorted(c[i:i+80])[-40:]) for i in range(0,len(c),80))
            assert objective==upper
            assert feasible==(upper==optimum)
            assert feasible==(observed==x)
            assert feasible==(family=='balanced')
            rows.append(dict(instance=name,first_multiplier_each_row=str(price),group_counts=totals,
                candidate_feasible=feasible,equals_observed_second_master=(observed==x),
                box_upper_exact=str(upper),optimum_exact=str(optimum),dual_slack_exact=str(upper-optimum),
                candidate_certified_optimal=(feasible and objective==upper)))
    (ROOT/'exact_certificate.json').write_text(json.dumps(rows,indent=2)+'\n')
    for r in rows: print(r['instance'],r['candidate_certified_optimal'],r['group_counts'])

if __name__=='__main__':
    check()
