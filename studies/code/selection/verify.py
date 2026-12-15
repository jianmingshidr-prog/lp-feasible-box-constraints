"""Check all stored outputs and generate timing summaries without solving any LP."""
from collections import Counter, defaultdict
from fractions import Fraction
from statistics import median
import csv
import json
from benchmark_selection import C, METHODS, PILOT, ROOT, np

def write(name, rows):
    with (ROOT/name).open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def verify():
    plan = json.loads((ROOT/"protocol.json").read_text())
    saved = json.loads((ROOT/"observations.json").read_text())
    assert saved["protocol_sha256"] == C.digest(ROOT/"protocol.json")
    assert plan["benchmark_sha256"] == C.digest(ROOT/"benchmark_selection.py")
    assert plan["parent_protocol_sha256"] == C.digest(PILOT/"protocol.json")
    assert plan["parent_sources"] == C.sources()
    assert len(saved["records"]) == len(plan["schedule"]) == 72
    assert all(n == "1" for n in plan["threads"].values())
    refs = {}
    for name, h in plan["input_sha256"].items():
        file = PILOT/"inputs"/(name+".npz")
        assert h == C.digest(file)
        with np.load(file) as z:
            A, b, c, l, u = (z[k] for k in "Abclu")
        assert np.all((A == 0) | (A == 1)) and np.all(A.sum(0) == 1)
        assert np.all(l==0) and np.all(u==1)
        assert np.all(A.sum(1) == 2*b)
        assert np.array_equal(b, b.astype(int))
        assert len(set(c)) == len(c)
        # Independent full sort with Python indices, without using the selector.
        group = np.argmax(A, axis=0)
        membership = [[] for _ in b]
        for j, i in enumerate(group):
            membership[i].append(j)
        xref = np.zeros_like(c)
        for members, k in zip(membership, b):
            best = sorted(members, key=c.__getitem__, reverse=True)[:int(k)]
            xref[best] = 1
        ref = sum(Fraction(float(p)) for p in c[xref==1])
        refs[name] = A, b, c, group, xref, ref
    assert len(refs)==8
    durations = defaultdict(lambda: defaultdict(list))
    slots = Counter()
    rows = []
    seen = set()
    proofs = 0
    for i, (job, r) in enumerate(zip(plan["schedule"], saved["records"])):
        key, method, trial = (job[k] for k in ("case","method","trial"))
        assert all(job[k]==r[k] for k in job)
        assert (key, method, trial) not in seen
        seen.add((key,method,trial))
        assert trial in (1,2,3) and method in METHODS
        assert r["status"]=="completed"
        assert r["cpu_ns"]>0 and r["wall_ns"]>0
        A,b,c,group,xref,ref=refs[key]
        x = np.asarray(r["x"])
        assert np.array_equal(x, xref)
        assert np.array_equal(A@x,b)
        assert np.all((x == 0) | (x == 1))
        assert abs(r["value"]-float(ref)) <= 1e-12*(1+abs(float(ref)))
        if r.get("vertex_dual") is not None:
            pi=[Fraction(float(z)) for z in r["vertex_dual"]]
            upper=sum(int(k)*p for k,p in zip(b,pi))
            upper+=sum(max(Fraction(),Fraction(float(p))-pi[j]) for p,j in zip(c,group))
            assert upper==ref
            proofs+=1
        slots[key,method,i%3]+=1
        for clock in ("cpu","wall"):
            durations[key][method+"_"+clock+"_ms"].append(r[clock+"_ns"]/1e6)
        rows.append(dict(order=i+1, **job, cpu_ms=r["cpu_ns"]/1e6, wall_ms=r["wall_ns"]/1e6,
                         objective=r["value"],sorted_objective=float(ref),identical_sorted_vector=True,
                         formula_certificate=r.get("certificate"),master_solves=r.get("master_solves")))
    assert len(slots)==72 and set(slots.values())=={1}
    write("trials.csv", rows)
    summary=[]
    for key in sorted(durations):
        item=dict(case=key, n=len(refs[key][2]))
        for metric, values in durations[key].items():
            assert len(values)==3
            item[metric]=median(values)
        for clock in ("cpu","wall"):
            for m in ("groups","matrix"):
                t=item["formula_"+clock+"_ms"]
                selector=item[m+"_"+clock+"_ms"]
                item["formula_over_"+m+"_"+clock]=t/selector
                item[m+"_wins_"+clock]=selector<t
        summary.append(item)
    write("per_input.csv", summary)
    counts={m+"_wins_"+clock:sum(r[m+"_wins_"+clock] for r in summary)
            for clock in ("cpu","wall") for m in ("groups","matrix")}
    status=dict(verified=True, observation_count=len(rows), inputs=len(refs),
                exact_sorted_vertex_count=len(rows), exact_formula_dual_proofs=proofs,
                checked_order_positions=True, **counts,
                sha256={file:C.digest(ROOT/file) for file in
                         ["observations.json","protocol.json","trials.csv","per_input.csv","verify.py"]})
    C.save(ROOT/"validation.json",status)
    print(json.dumps(status,indent=2))


if __name__=="__main__":
    verify()
