import json,collections,statistics as st,sys
R=[json.loads(l) for l in open('studyB.jsonl')]
g=collections.defaultdict(dict)
for r in R: g[r['instance']][r['method']]=r
H=['highs_dual','highs_dual_np','highs_ipm','highs_ipm_np','highs_primal']
def ok(r,ref):
    return r.get('status')=='completed' and r.get('obj') is not None and abs(r['obj']-ref)/(1+abs(ref))<=1e-7 and r.get('eq_residual') is not None and r['eq_residual']<=1e-7 and r.get('bound_violation') is not None and r['bound_violation']<=1e-7
cfg=collections.defaultdict(list)
for i,v in g.items():
    hs=[v[h] for h in H if h in v and v[h].get('status')=='completed']
    if not hs: continue
    ref=max(h['obj'] for h in hs)
    r0=next(iter(v.values())); cfg[(r0['family'],r0['m'],r0['n'])].append((v,ref))
print('family m n | ok blf | med blf_dual blf_stall | med highs: dual dual_np ipm ipm_np | W/T/L blf_dual vs HiGHS-best | vs dual_np')
for k in sorted(cfg):
    rows=cfg[k]; out=[]
    def med(meth): 
        xs=[v[meth]['wall_s'] for v,ref in rows if meth in v and ok(v[meth],ref)]; return f"{st.median(xs):.3f}" if xs else '-'
    nok=sum(ok(v['blf_dual'],ref) for v,ref in rows if 'blf_dual' in v)
    W=T=L=0; W2=T2=L2=0
    for v,ref in rows:
        if 'blf_dual' not in v or not ok(v['blf_dual'],ref): L+=1; L2+=1; continue
        best=min(v[h]['wall_s'] for h in H if h in v and ok(v[h],ref)); q=v['blf_dual']['wall_s']/best
        W+=q<0.9; T+=0.9<=q<=1.1; L+=q>1.1
        if 'highs_dual_np' in v and ok(v['highs_dual_np'],ref):
            q2=v['blf_dual']['wall_s']/v['highs_dual_np']['wall_s']; W2+=q2<0.9; T2+=0.9<=q2<=1.1; L2+=q2>1.1
    print(k, f"{nok}/{len(rows)}", med('blf_dual'), med('blf_stall'), '|', med('highs_dual'), med('highs_dual_np'), med('highs_ipm'), med('highs_ipm_np'), '|', f"{W}/{T}/{L}", '|', f"{W2}/{T2}/{L2}")
