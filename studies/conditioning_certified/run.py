"""Single pass over 45 LPs using the existing LP-Feasible solver, without reference values.

python3 -B run.py --plan NEW_FOLDER
python3 -B run.py --run NEW_FOLDER
python3 -B verify.py NEW_FOLDER --write

Use a new empty directory for each experiment. Existing results are never overwritten.
"""
import argparse, hashlib, json, os, platform, random, sys, time
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path

if not __debug__:
    raise RuntimeError("Start Python without -O.")
for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
EXP=ROOT/"code/conditioning/experiments"
INPUT=EXP/"conditioning_v2"/"inputs"
CERT=ROOT/"benchmarks/experiments/certification_v3"
sys.path[:0]=[str(EXP/"dual_reuse_v4"),str(CERT)]
import fastpath as F
import certifier as C
import scipy, numpy as np
P=F.P
WALL=60.
SEED=290045

def utc():
    return datetime.now(timezone.utc).isoformat()
def dump_new(p,r):
    s=json.dumps(r,indent=2,allow_nan=False,sort_keys=True)+"\n"
    with p.open("x") as f: f.write(s)
def watch():
    return time.perf_counter(),time.process_time()
def elapsed(start):
    now=watch()
    return {"wall_s":now[0]-start[0],"cpu_s":now[1]-start[1]}
def build_plan():
    cases=sorted(INPUT.glob("*.npz"))
    assert len(cases)==45
    random.Random(SEED).shuffle(cases)
    code=[HERE/"run.py",HERE/"verify.py",CERT/"certifier.py",CERT/"validate.py",*sorted(EXP.rglob("*.py"))]
    return dict(seed=SEED,order=[p.stem for p in cases],solver_wall_limit_s=WALL,threads=1,
        method="LP-Feasible, persistent master with full-support dual reuse. Standard phase I, no early vertex test.",
        design="One fresh solve per stored representation of three previously studied LPs. Order shuffled with Python Random. No repetitions or alternative solves.",
        preprocessing="Only the five original binary64 arrays. Exact rational RREF with saved map and check for binary64 conversion. No witness or reference solution.",
        decision="Preserve solver status. Certify using original rational constraints and the fresh primal vector alone. Keep an unchanged point if exactly feasible, otherwise try the S6.7 reconstructions. Use stationarity or zero for dual. Independently check the original-system certificate before examining withheld optima.",
        validation="Compare raw return with S6.9 criteria on original data after independent certificate checks. Canonical residual, bound error and relative objective at 1e-7. Report unchanged/reconstructed zero gaps separately.",
        times="Diagnostic wall and CPU seconds. Exclude loading and serialization. Separate preprocessing, solver including phase I and traces, and postprocessing. Independent audit outside these measurements.",
        sha256={p.relative_to(ROOT).as_posix():C.sha(p) for p in cases+code})
def solve(data):
    # Identical solver hooks to fastpath.run_method. Use P.solve directly so
    # no reference objective enters the recorder or the termination test.
    old=P.PersistentMaster,P.G.geometric_direction,P.B.DEADLINE
    P.PersistentMaster,P.G.geometric_direction=F.BasisMaster,F.fast_geometry
    rec=P.Recorder(data,None)
    t=watch()
    P.B.DEADLINE=t[0]+WALL
    status,error="completed",None
    try:
        x=P.solve(data,rec,"affine")
    except Exception as exc:
        status="time_limit" if isinstance(exc,TimeoutError) or time.perf_counter()>=P.B.DEADLINE else "numerical_failure"
        error=str(exc)
        x=rec.latest_x
    finally:
        duration=elapsed(t)
        P.PersistentMaster,P.G.geometric_direction,P.B.DEADLINE=old
    master=rec.master_object
    support=None
    if rec.last_weights is not None:
        ix=np.flatnonzero(rec.last_weights>0)
        support={"indices":ix,"weights":rec.last_weights[ix],"vertices":rec.last_V[:,ix].T,
                 "pool_size":rec.last_V.shape[1]}
    return P.G.json_safe(dict(solver_status=status,error=error,timing=duration,
        terminal_point={"x":x,"objective":float(data[2]@x)} if x is not None else None,
        hybrid_state=rec.state,final_master_support=support,master_options=P.MASTER_OPTIONS,
        master_solve_trace=master.solve_trace if master is not None else [],
        column_append_trace=master.append_trace if master is not None else []))
def run_case(name,order):
    data=C.read_npz(INPUT/(name+".npz"))
    A,b,c,l,u=data
    t=watch()
    system=C.rref_system(A,b)
    if system["inconsistent"] or not system["rank"]:
        raise ValueError("The specified suite requires nonempty consistent equations.")
    arrays=tuple(np.array(v,dtype=np.float64) for v in (system["C"],system["d"],c,l,u))
    assert all(np.isfinite(v).all() for v in arrays)
    exact=all(Fraction(float(x))==v for i,row in enumerate(system["C"]) for x,v in zip(arrays[0][i],row))
    exact=exact and all(Fraction(float(x))==v for x,v in zip(arrays[1],system["d"]))
    prep=elapsed(t)
    out=solve(arrays)
    saved=dict(solver_status=out["solver_status"],method="dual_reuse_affine",
               x=(out["terminal_point"] or {}).get("x"))
    t=watch()
    result=C.certify(data,system,saved)
    post=elapsed(t)
    return dict(case_id=name,order=order,n=len(c),m=len(b),rank=system["rank"],
        preprocessing=prep,exact_conversion=exact,reduction=C.canonical_record(system),
        run=out,certification=result,postprocessing=post,completed_utc=utc())
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    g=parser.add_mutually_exclusive_group(required=True)
    g.add_argument("--plan",type=Path)
    g.add_argument("--run",type=Path)
    args=parser.parse_args()
    folder=(args.plan or args.run).resolve()
    plan=build_plan()
    if args.plan:
        folder.mkdir(parents=True,exist_ok=True)
        if (folder/"records").exists(): raise FileExistsError(folder/"records")
        dump_new(folder/"protocol.json",plan)
        print("Fixed",len(plan["order"]),"cases. Protocol SHA-256",C.sha(folder/"protocol.json"))
        return
    assert json.loads((folder/"protocol.json").read_text())==plan
    (folder/"records").mkdir()
    dump_new(folder/"environment.json",dict(started_utc=utc(),os=platform.system(),
        macOS=platform.mac_ver()[0],machine=platform.machine(),python=platform.python_version(),
        numpy=np.__version__,scipy=scipy.__version__,highs=F.H._Highs().version(),
        protocol_sha256=C.sha(folder/"protocol.json")))
    records={}
    for i,name in enumerate(plan["order"],1):
        case=run_case(name,i)
        dest=folder/"records"/(name+".json")
        dump_new(dest,case)
        records[name]=C.sha(dest)
        print(i,name,case["run"]["solver_status"],case["certification"]["outcome"],
              case["certification"].get("primal_source"),flush=True)
    dump_new(folder/"frozen_outputs.json",dict(finished_utc=utc(),hashes=records))
if __name__=="__main__": main()
