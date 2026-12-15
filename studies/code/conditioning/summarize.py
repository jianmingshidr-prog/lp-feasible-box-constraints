"""Derive group counts and worst errors from the checked records."""
import json,csv
from pathlib import Path
from collections import Counter
D=Path(__file__).resolve().parent/'results'
records=[json.loads((D/row['file']).read_text()) for row in csv.DictReader((D/'index.csv').open())]
assert len(records)==90
summary=[]
for m in ['reuse','affine']:
    for fam in ['canonical','near','scale','redundant','all']:
        group=[x for x in records if x['variant']==m and fam in ['all',x['case']['family']]]
        runs=[x['run'] for x in group]
        states=[r['hybrid_state'] or {} for r in runs]
        norm=[x for x in group if x['run']['solver_status']=='completed']
        assert all(x['assessment'].get('finite') for x in norm)
        fail=[x for x in norm if not x['assessment']['independently_accurate']]
        row=dict(method=m,group=fam,n=len(group),normal=len(norm),ordinary=sum(r['successful'] for r in runs),
                 independent=len(norm)-len(fail),failed_check=len(fail),false_success=sum(x['run']['successful'] for x in fail),
                 stops=sum(r['solver_status']=='numerical_failure' for r in runs),limits=sum(r['solver_status']=='time_limit' for r in runs))
        assert row['normal']+row['stops']+row['limits']==row['n']
        if m=='reuse':
            for k in ['attempts','hits','fallbacks','numerical_rejections']:
                row[k]=sum(s.get('dual_reuse_'+k,0) for s in states)
            assert row['attempts']==row['hits']+row['fallbacks']
        for key in ['dual_reuse_fallback_reasons','guard_activations']:
            counter=Counter()
            for s in states:counter.update(s.get(key,{}))
            row[key]=dict(counter)
        for col,key in zip(['global','row','canonical','bound','objective'],['original_scaled_equality_residual_exactly_evaluated','max_row_norm_scaled_residual','max_canonical_scaled_equality_residual','bound_violation_exactly_evaluated','independent_relative_objective_error']):
            row['max_normal_'+col]=max((x['assessment'][key] for x in norm),default=None)
        summary.append(row)
        print(*list(row.values())[:14])
        if fam=='all':
            print(row)
            print(Counter(r['error'][:75] for r in runs))
with (D/'summary.csv').open('w') as f:
    writer=csv.DictWriter(f,fieldnames=summary[0],lineterminator='\n')
    writer.writeheader()
    writer.writerows(summary)
