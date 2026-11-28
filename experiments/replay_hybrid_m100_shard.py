#!/usr/bin/env python3
"""Independent diagnostic shard for the ten m=100,n=500 instances.

Imports the frozen guarded diagnostic solver unchanged. Never changes original
comparative timing records. Only complete valid records are linked into the
main directory; no placeholders are used. Any rare duplicate run is retained.
"""
from pathlib import Path
import hashlib,json,os,time
import supplementary_hybrid as S
B=S.B;np=S.np;P=Path(__file__).resolve().parent

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def run():
    main=P/'supplementary_hybrid';out=P/'supplementary_hybrid_m100_shard';out.mkdir(exist_ok=True)
    base_meta=json.loads((P/'supplementary_hybrid_metadata.json').read_text())
    assert sha(P/'supplementary_hybrid.py')==base_meta['supplementary_driver_sha256']
    manifest=[r for r in json.loads((P/'instance_manifest.json').read_text()) if r['family']=='fhyz2009' and r['m']==100 and r['n']==500]
    original=json.loads((P/'results_full.json').read_text())
    metadata={'purpose':'Parallel diagnostic-only shard; no elapsed times are used in comparative timing tables.',
        'guarded_solver_sha256':sha(P/'supplementary_hybrid.py'),'shard_driver_sha256':sha(Path(__file__)),
        'original_results_sha256':sha(P/'results_full.json'),'assigned_instances':[Path(r['file']).stem for r in manifest],
        'wall_limit_seconds':60,'output_directory':out.name,
        'merge_policy':'Skip terminal or partial main records before starting. After completion atomically link record only if main destination does not exist. Main aggregation remains owned by the serial driver. Any overlapping diagnostic attempt remains preserved in this shard directory.'}
    S.atomic_json(P/'supplementary_hybrid_shard_metadata.json',metadata)
    events=[]
    for item in manifest:
        tag=Path(item['file']).stem;dest=main/(tag+'.json');partial=main/(tag+'.partial.json');own=out/(tag+'.json')
        if dest.exists() or partial.exists():
            events.append({'instance_id':tag,'action':'skipped_main_terminal_or_in_progress'});S.atomic_json(P/'supplementary_hybrid_shard_events.json',events);continue
        if own.exists():r=json.loads(own.read_text())
        else:
            z=np.load(P/item['file']);data=tuple(z[k] for k in ('A','b','c','l','u'))
            r=S.one_case(data,60,out/(tag+'.partial.json'))
            r.update({k:item[k] for k in ('family','m','n','seed')});r['instance_id']=tag
            source=next(x for x in original if x['method']=='hybrid' and all(x[k]==item[k] for k in ('family','m','n','seed')))
            r['original_timed_run_status']=source['status'];r['original_timed_objective']=source.get('objective')
            sv=np.linalg.svd(data[0],compute_uv=False);tol=max(data[0].shape)*np.finfo(float).eps*float(sv[0])
            r['coefficient_rank']=int(np.sum(sv>tol));r['coefficient_rank_absolute_tolerance']=tol
            r['coefficient_sigma_max']=float(sv[0]);r['coefficient_sigma_min']=float(sv[-1])
            r['coefficient_row_condition_number']=float(sv[0]/sv[-1]) if sv[-1]>0 else None
            r['constraint_nullity']=item['n']-r['coefficient_rank']
            r['diagnostic_execution']='parallel_m100_shard'
            S.atomic_json(own,r)
            temp=out/(tag+'.partial.json')
            if temp.exists():temp.unlink()
        try:
            os.link(own,dest);action='linked_completed_record_to_main'
        except FileExistsError:action='preserved_shard_record_main_already_exists'
        events.append({'instance_id':tag,'action':action,'shard_status':r['status'],'shard_record_sha256':sha(own)})
        S.atomic_json(P/'supplementary_hybrid_shard_events.json',events)
        print(len(events),'/10',tag,r['status'],action,flush=True)
    assert sha(P/'results_full.json')==metadata['original_results_sha256']
    print('PARALLEL M100 SHARD COMPLETE',flush=True)

if __name__=='__main__':run()
