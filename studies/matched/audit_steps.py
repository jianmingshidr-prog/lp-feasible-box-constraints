"""Read-only, Python standard library. Use the final local submission archive."""
from pathlib import Path
from zipfile import ZipFile
from collections import Counter
from statistics import median
import json, hashlib, csv, sys

source=Path(__file__).resolve().parent/'LPFeasible_dual_reuse_comparison.zip'
root='LPFeasible_dual_reuse/'
rows=[]
with ZipFile(source) as z:
    manifest={root+path:h for h,path in (l.split('  ',1) for l in z.read(root+'FILE_MANIFEST.sha256').decode().splitlines())}
    def read(k):
        data=z.read(k)
        assert hashlib.sha256(data).hexdigest()==manifest[k]
        return json.loads(data)
    for path in sorted(p for p in manifest if p.endswith('__lp_feasible_reuse.json')):
        r=read(path)
        d=read(path.replace('__lp_feasible_reuse','__persistent_dual'))
        assert d['input_sha256']==r['input_sha256']
        t=r['hybrid_state']
        q={x['outer_iteration']:x['dual_reuse']['used'] for x in t['support_trace']}
        calls=[x['outer_iteration'] for x in t['safeguard_trace']]
        assert len(calls)==len(set(calls))==t['algorithm4_calls']
        mt=t['master_trace']
        c=Counter()
        if r['family']=='designed_degenerate':
            assert r['successful'] and d['successful']
            assert len(mt)==1+len(r['column_append_trace'])
            assert len(q)==t['dual_reuse_attempts']
            added=set()
            for j,append in enumerate(r['column_append_trace']):
                if append['kind']!='geometric': continue
                ev=mt[j+1]
                i=ev['outer_iteration']
                assert i not in added and append['pool_size']==ev['cumulative_pool_size']
                added.add(i)
                new=ev['objective']
                improved=new-mt[j]['objective']>1e-9*(1+abs(new))
                assert improved==(i not in calls)
                if q[i]: assert improved
                else: c['improved' if improved else 'no_strict_gain']+=1
            for i in set(q)-added:
                assert not q[i] and i in calls
                c['no_addition']+=1
            assert sum(c.values())==t['dual_reuse_fallbacks']
        else:
            assert t['dual_reuse_fallbacks']==len(calls)==0
        rows.append(dict(instance=r['instance_id'],family=r['family'],status=r['status'],
            attempts=t['dual_reuse_attempts'],reuse=t['dual_reuse_hits'],fallbacks=t['dual_reuse_fallbacks'],
            fallback_improved=c['improved'],fallback_no_strict_gain=c['no_strict_gain'],
            fallback_no_addition=c['no_addition'],safeguards=len(calls),
            master_solves=len(mt),dual_master_solves=d['hybrid_state']['master_solves_completed'],
            reuse_over_dual_cpu=r['cpu_s']/d['cpu_s'] if r['successful'] and d['successful'] else '',
            relative_reference_gap=r['terminal_point']['relative_reference_gap']))
assert len(rows)==60
w=csv.DictWriter(sys.stdout,fieldnames=list(rows[0]))
w.writeheader()
w.writerows(rows)
for family in sorted(set(x['family'] for x in rows)):
    sub=[x for x in rows if x['family']==family]
    ratios=[x['reuse_over_dual_cpu'] for x in sub if x['reuse_over_dual_cpu']!='']
    print(family,len(sub),{key:sum(x[key] for x in sub) for key in list(sub[0])[3:12]},'median common CPU ratio',median(ratios),'wins',sum(r<1 for r in ratios),file=sys.stderr)
print('Median reference difference at time limit',median(x['relative_reference_gap'] for x in rows if x['status']=='time_limit'),file=sys.stderr)
