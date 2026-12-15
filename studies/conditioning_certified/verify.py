"""Independently check the frozen records. This script never calls the solver."""
import argparse, csv, io, json, sys, statistics
from fractions import Fraction as Q
from pathlib import Path
from collections import Counter
if not __debug__: raise RuntimeError("Use Python without -O.")
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
SUITE=ROOT/"code/conditioning/experiments/conditioning_v2"
CERT=ROOT/"benchmarks/experiments/certification_v3"
sys.path[:0]=[str(CERT),str(SUITE)]
import certifier as ioq
from validate import verify_original_input_certificate
def load(p): return json.loads(p.read_text())
def dot(a,b):
    assert len(a)==len(b)
    return sum((x*y for x,y in zip(a,b)),Q(0))
def verify_reduction(data,rec):
    A,b,c,l,u=data
    red=rec["reduction"]
    C=[[Q(v) for v in row] for row in red["C"]]
    d=list(map(Q,red["d"]))
    T=[[Q(v) for v in row] for row in red["T"]]
    assert not red["inconsistent"] and rec["rank"]==len(C)==len(T)==len(d)
    # Check both implications using the original coefficients and the
    # recorded left elimination matrix. The reduced pivots form the identity.
    piv=red["pivots"]
    assert len(piv)==len(C) and piv==sorted(set(piv))
    for i,(row,t) in enumerate(zip(C,T)):
        assert [row[j] for j in piv]==[int(i==k) for k in range(len(C))]
        assert row==[dot(t,col) for col in zip(*A)] and d[i]==dot(t,b)
    for row,rhs in zip(A,b):
        weights=[row[j] for j in piv]
        assert [dot(weights,col) for col in zip(*C)]==row and dot(weights,d)==rhs
    assert rec["exact_conversion"]==all(Q(float(a))==a for row in [*C,d] for a in row)
    return C,d
def summarize(rows):
    def stats(x):
        return dict(representations=len(x),distinct_reduced_LPs=len({r["reduced_lp_sha256"] for r in x}),
          exact_conversions=sum(r["exact_conversion"] for r in x),
          solver_status=dict(Counter(r["solver_status"] for r in x)),
          passes_before_reconstruction=sum(r["raw_independent_pass"] for r in x),
          exactly_feasible_before_reconstruction=sum(r["raw_exactly_feasible"] for r in x),
          exact_unchanged=sum(r["outcome"]=="exact_optimum" and r["source"]=="unchanged" for r in x),
          exact_reconstructed=sum(r["outcome"]=="exact_optimum" and r["source"]!="unchanged" for r in x),
          outcomes=dict(Counter(r["outcome"] for r in x)),dual_sources=dict(Counter(r["dual_source"] for r in x)),
          max_error={k:max((r[k] for r in x if r[k]!=None),default=None) for k in
            ["max_correction","raw_rel_objective_error","raw_canonical_residual","raw_bound_error","raw_supplied_scaled_residual"]},
          totals={k:sum(r[k] for r in x) for k in
           ["outer_iterations","safeguard_calls","master_solves","reuse_attempts","reuse_hits","fallbacks"]},
          median_wall_ms={k:1000*statistics.median(r[k] for r in x) for k in
            ["preprocess_wall_s","solve_wall_s","certify_wall_s","total_wall_s"]})
    return {"overall":stats(rows),"by_n":{str(n):stats([r for r in rows if r["n"]==n]) for n in [4,16,40]},
            "by_family":{g:stats([r for r in rows if r["family"]==g]) for g in sorted({r["family"] for r in rows})}}
def verify(folder,write=False):
    spec=load(folder/"protocol.json")
    assert ioq.sha(folder/"protocol.json")==load(folder/"environment.json")["protocol_sha256"]
    for file,h in spec["sha256"].items():
        assert ioq.sha(ROOT/file)==h,file
    records=load(folder/"frozen_outputs.json")["hashes"]
    assert sorted(records)==sorted(spec["order"])==sorted(p.stem for p in (folder/"records").glob("*.json"))
    assert len(records)==45
    validated={}
    for i,name in enumerate(spec["order"],1):
        f=folder/"records"/(name+".json")
        assert ioq.sha(f)==records[name]
        rec=load(f)
        assert name==rec["case_id"] and rec["order"]==i
        data=ioq.read_npz(SUITE/"inputs"/(name+".npz"))
        C,d=verify_reduction(data,rec)
        A,b,c,l,u=data
        assert len(b)==rec["m"] and len(c)==rec["n"]
        import hashlib
        reduced_id=hashlib.sha256(str((C,d,c,l,u)).encode()).hexdigest()
        audit=rec["certification"]
        result=rec["run"]
        assert audit["original_solver_status"]==result["solver_status"]
        point=result["terminal_point"]
        raw=[] if point is None else list(map(Q,point["x"]))
        if raw:
            assert len(raw)==len(c)
            exact=all(dot(a,raw)==bb for a,bb in zip(A,b)) and all(lo<=v<=hi for v,lo,hi in zip(raw,l,u))
            assert exact==audit["original_exact_feasibility"]["feasible"]
        else: exact=False
        cert=audit["certificate"]
        if cert:
            assert verify_original_input_certificate(data,audit)
            x=list(map(Q,cert["x"]))
            assert (x==raw)==(audit["primal_source"]=="unchanged")==exact
            assert max(abs(v-w) for v,w in zip(raw,x))==Q(audit["max_absolute_primal_change"])
            assert sum(v!=w for v,w in zip(raw,x))==audit["changed_coordinates"]
        state=result["hybrid_state"]
        assert state["master_solves_completed"]==len(state["master_trace"])
        assert state.get("dual_reuse_attempts",0)==state.get("dual_reuse_hits",0)+state.get("dual_reuse_fallbacks",0)
        validated[name]=rec,reduced_id,exact
    print("Independently examined all reductions and available original-input certificates. Now opening the benchmark references.",flush=True)
    import numpy as np
    import conditioning_study as old
    rows=[]
    manifest={r["case_id"]:r for r in load(SUITE/"instance_manifest.json")}
    assert sorted(manifest)==sorted(records)
    for name in sorted(records):
        rec,reduced_id,exact=validated[name]
        m=manifest[name]
        for k in ["input","certificate"]:
            assert ioq.sha(SUITE/m[k])==m[k+"_sha256"]
        with np.load(SUITE/m["input"]) as z: data=tuple(z[k] for k in 'Abclu')
        truth=load(SUITE/m["certificate"])
        assert old.verify_certificate(data,truth)
        r=rec["run"]
        a=old.assess((r["terminal_point"] or {}).get("x"),data,truth)
        cert=rec["certification"]
        c=cert["certificate"]
        if c: assert Q(c["lower"])<=Q(truth["optimal_value_rational"])<=Q(c["upper"])
        s=r["hybrid_state"]
        support=[v["positive_weight_support_size"] for v in s["master_trace"]]
        row=dict(case_id=name,order=rec["order"],family=m["family"],n=m["n"],m=m["m"],rank=rec["rank"],
            reduced_lp_sha256=reduced_id,exact_conversion=rec["exact_conversion"],solver_status=r["solver_status"],
            raw_objective=(r["terminal_point"] or {}).get("objective"),raw_exactly_feasible=exact,
            raw_independent_pass=r["solver_status"]=="completed" and a["independently_accurate"],
            raw_rel_objective_error=a.get("independent_relative_objective_error"),
            raw_canonical_residual=a.get("max_canonical_scaled_equality_residual"),
            raw_bound_error=a.get("bound_violation_exactly_evaluated"),
            raw_supplied_scaled_residual=a.get("original_scaled_equality_residual_exactly_evaluated"),
            outcome=cert["outcome"],source=cert.get("primal_source"),dual_source=(c or {}).get("dual_source"),
            rational_objective=(c or {}).get("lower"),rational_upper=(c or {}).get("upper"),gap=(c or {}).get("gap"),
            max_correction=float(Q(cert["max_absolute_primal_change"])) if c else None,
            changed_coordinates=cert.get("changed_coordinates"),outer_iterations=s["algorithm3_iterations"],
            safeguard_calls=s["algorithm4_calls"],master_solves=len(s["master_trace"]),
            min_support=min(support,default=None),max_support=max(support,default=None),
            final_pool=s.get("last_solved_pool_size"),final_support=support[-1] if support else None,
            reuse_attempts=s.get("dual_reuse_attempts",0),reuse_hits=s.get("dual_reuse_hits",0),
            fallbacks=s.get("dual_reuse_fallbacks",0),path="records/"+name+".json",sha256=records[name])
        for clock in ("cpu_s","wall_s"):
            row["preprocess_"+clock]=rec["preprocessing"][clock]
            row["solve_"+clock]=r["timing"][clock]
            row["certify_"+clock]=rec["postprocessing"][clock]
            row["total_"+clock]=sum(row[key+clock] for key in ["preprocess_","solve_","certify_"])
        rows.append(row)
    buf=io.StringIO()
    writer=csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    summary=summarize(rows)
    files={"index.csv":buf.getvalue(),"summary.json":json.dumps(summary,indent=2,sort_keys=True)+"\n"}
    for f,t in files.items():
        p=folder/f
        if write:
            with p.open("x",newline="") as stream: stream.write(t)
        assert p.read_text()==t,f
    print(json.dumps(summary["overall"],indent=2))
if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",nargs="?",type=Path,default=HERE)
    parser.add_argument("--write",action="store_true",help="Create summaries for newly generated records.")
    args=parser.parse_args()
    verify(args.folder.resolve(),args.write)
