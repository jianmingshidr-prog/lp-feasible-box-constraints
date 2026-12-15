"""Read-only audit of the R2 full-support dual-reuse comparison. Requires NumPy."""
from pathlib import Path
from statistics import median
import csv, hashlib, json, sys
import numpy as np

root=Path(__file__).resolve().parent
exp=root/'experiments'
study=exp/'dual_reuse_v4'
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def load(path):
    return json.loads(path.read_text())
def check(test, message):
    if not test:
        raise ValueError(message)
def key(r):
    return tuple(r[k] for k in ('family','m','n','seed'))
def csvrows(file):
    with file.open(newline='') as f:
        return list(csv.DictReader(f))
def audit():
    protocol=load(study/'protocol.json')
    for src,h in protocol['source_sha256'].items():
        check(digest(exp/src)==h,src)
    expected={r['run_id']:r for r in protocol['schedule'] if r['stage']=='primary'}
    files=sorted((study/'runs').glob('*.json'))
    check(len(files)==300 and set(expected)=={p.stem for p in files},'Primary schedule')
    refs={key(r):r['objective'] for r in load(exp/'results_full.json') if r['method']=='highs_ds'}
    summary={r['run_id']:r for r in csvrows(study/'all_run_summary.csv')}
    check(set(summary)==set(expected),'Summary IDs')
    times={m:{} for m in protocol['methods']}
    index=[]
    hits=tries=0
    for path in files:
        r=load(path)
        tag=path.stem
        spec=expected[tag]
        check(r['run_id']==tag and key(r)==key(spec) and r['method']==spec['method'],tag)
        check(r['protocol_sha256']==digest(study/'protocol.json'),tag)
        instance=exp/spec['file']
        check(digest(instance)==r['input_sha256']==spec['sha256'],tag)
        with np.load(instance) as z:
            A,b,c,l,u=[z[k] for k in 'Abclu']
        p=r['terminal_point']
        x=np.array(p['x'])
        ref=refs[key(r)]
        obj=float(c@x)
        errors=[abs(obj-ref)/(1+abs(ref)),np.max(abs(A@x-b))/(1+np.max(abs(b))),max(0,np.max(l-x),np.max(x-u))]
        fields=['relative_reference_gap','scaled_equality_residual','bound_violation']
        check(np.allclose([obj,*errors],[p['objective']]+[p[k] for k in fields],atol=1e-11,rtol=1e-11),tag)
        check(r['status']==summary[tag]['status'] and r['cpu_s']==float(summary[tag]['cpu_s']),tag)
        ok=r['status']=='completed' and max(errors)<=1e-7
        check(ok==r['successful'],tag)
        if ok:
            times[r['method']][r['instance_id']]=r['cpu_s']
        if r['method']!='lp_feasible_reuse':
            continue
        s=r['hybrid_state']
        support=r['final_master_support']
        sizes=[v['positive_weight_support_size'] for v in s['master_trace']]
        check(len(sizes)==s['master_solves_completed'] and len(s['safeguard_trace'])==s['algorithm4_calls'],tag)
        check(np.allclose(np.array(support['weights'])@np.array(support['vertices']),x,atol=1e-9,rtol=1e-9),tag)
        tries+=s['dual_reuse_attempts']
        hits+=s['dual_reuse_hits']
        index.append(dict(instance_id=r['instance_id'],family=r['family'],m=r['m'],n=r['n'],seed=r['seed'],
            status=r['status'],terminal_role=r['terminal_role'],terminal_objective=p['objective'],
            reference_objective=ref,outer_passes=s['algorithm3_iterations'],safeguard_calls=s['algorithm4_calls'],
            master_solves=s['master_solves_completed'],min_support=min(sizes),max_support=max(sizes),
            final_positive_weights=len(support['weights']),last_solved_pool=s['last_solved_pool_size'],
            current_pool=s['current_pool_size'],dual_reuse_hits=s['dual_reuse_hits'],geometric_attempts=s['dual_reuse_attempts'],
            cpu_seconds=r['cpu_s'],**{k:p[k] for k in fields},record=path.relative_to(root).as_posix()))
    check(len(index)==60 and (hits,tries)==(42052,43661),'Reuse totals')
    print('Verified 300 saved points on 60 inputs.',hits,'dual reuses in',tries,'geometric attempts.')
    a=times['lp_feasible_reuse']
    for m,b in times.items():
        ids=a.keys() & b.keys()
        print(m,'solved',len(b),'common',len(ids),'reuse faster',sum(a[i]<b[i] for i in ids),
              'median reuse/comparator',round(median(a[i]/b[i] for i in ids),6))
    return index

if __name__=='__main__':
    for line in (root/'FILE_MANIFEST.sha256').read_text().splitlines():
        h,rel=line.split('  ',1)
        check(digest(root/rel)==h,rel)
    rows=audit()
    check(csvrows(root/'R2_instance_index.csv')==[{k:str(v) for k,v in row.items()} for row in rows],'Index')
    print('All file hashes and index rows verified.')
