"""Matched exploratory selector control for the eight saved quota LPs."""
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import sys
import time

if not __debug__:
    raise RuntimeError("Enable Python assertions for the input checks.")
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
PILOT = ROOT.parent / "Revision_27_HiGHS_Pilot"
sys.path.insert(0, str(PILOT))
import compare as C

np = C.np
METHODS = ("formula", "groups", "matrix")
THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")


def groups_from_matrix(data):
    """Check for disjoint unit-coefficient groups and valid integer quotas."""
    A, b, c, l, u = data
    if not (np.all(l == 0) and np.all(u == 1) and np.isfinite(c).all()):
        raise ValueError("Expected finite profits and unit bounds")
    if not (np.all((A == 0) | (A == 1)) and np.all(A.sum(axis=0) == 1)):
        raise ValueError("Expected a unit partition matrix")
    if not (np.all(b == np.trunc(b)) and np.all(b >= 0) and np.all(b <= A.sum(axis=1))):
        raise ValueError("Expected feasible integer quotas")
    return [(np.flatnonzero(row), int(k)) for row, k in zip(A, b)]


def select(c, groups):
    """Return one optimum. At a tie argpartition selects exactly the quota."""
    x = np.zeros_like(c)
    for members, k in groups:
        if k == 0:
            continue
        if k == len(members):
            x[members] = 1
        else:
            split = len(members) - k
            keep = np.argpartition(c[members], split)[split:]
            x[members[keep]] = 1
    return x, float(c @ x)


def observe(method, data, supplied):
    if method == "formula":
        return C.observe("formula", data, None)
    wall_start = time.perf_counter_ns()
    cpu_start = time.process_time_ns()
    groups = supplied if method == "groups" else groups_from_matrix(data)
    x, value = select(data[2], groups)
    cpu = time.process_time_ns() - cpu_start
    wall = time.perf_counter_ns() - wall_start
    return dict(status="completed", cpu_ns=cpu, wall_ns=wall, x=x, value=value)


def prepare():
    source = json.loads((PILOT / "protocol.json").read_text())
    assert source["source_sha256"] == C.sources()
    assert len(source["cases"]) == 8
    jobs = []
    names = list(source["cases"])
    rng = random.Random(272017)
    for trial in range(3):
        order = names.copy()
        rng.shuffle(order)
        for key in order:
            shift = (names.index(key) + trial) % 3
            for method in METHODS[shift:] + METHODS[:shift]:
                jobs.append(dict(case=key, trial=trial + 1, method=method))
    plan = dict(
        utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        study="Follow-up selection control on the eight existing HiGHS pilot LPs",
        schedule=jobs, input_sha256={k: v["sha256"] for k, v in source["cases"].items()},
        parent_protocol_sha256=C.digest(PILOT / "protocol.json"), parent_sources=C.sources(),
        benchmark_sha256=C.digest(Path(__file__)), python=platform.python_version(),
        numpy=np.__version__, scipy=C.B.scipy.__version__, highs=C.H._Highs().version(),
        platform=platform.platform(), threads={k: os.environ.get(k) for k in THREADS},
        formula="Original observe('formula') with complete checks and fallback, dense matrix input",
        groups="Group indices and integer quotas supplied. Selection, full vector and objective timed.",
        matrix="Start with dense data. Validate structure and form group indices, then run the same selector. All timed.",
        metrics="Three trials per method and LP, one of each order position. Median CPU time per LP, wall time secondary. Give equal weight to each LP.",
        verification="Offline full sort per group. Verify every solution vector, equality, bound and objective.",
        condition="Serial, one thread. Input loading, import, warmup and serialization excluded."
    )
    assert all(v == "1" for v in plan["threads"].values())
    for key, digest in plan["input_sha256"].items():
        assert C.digest(PILOT / "inputs" / (key + ".npz")) == digest
    return plan


def warmup():
    for data in [
        (np.array([[1.,1.,1.,1.]]),np.array([2.]),np.array([.1,.2,1.4,1.5]),np.zeros(4),np.ones(4)),
        (np.repeat(np.eye(2),4,axis=1),np.array([2.,2.]),np.array([1.,1.,1.,1.,.2,.3,.3,.3]),np.zeros(8),np.ones(8))
    ]:
        groups = groups_from_matrix(data)
        opt = sum(np.sort(data[2][ix])[-k:].sum() for ix, k in groups)
        for method in METHODS:
            r = observe(method, data, groups)
            assert r["status"] == "completed" and abs(r["value"] - opt) < 1e-8
            assert np.array_equal(data[0] @ r["x"], data[1])
    edge = (np.repeat(np.eye(2),3,axis=1),np.array([0.,3.]),np.ones(6),np.zeros(6),np.ones(6))
    x, val = select(edge[2], groups_from_matrix(edge))
    assert np.array_equal(x,[0,0,0,1,1,1]) and val==3.


def run():
    path = ROOT / "protocol.json"
    dest = ROOT / "observations.json"
    if path.exists() or dest.exists():
        raise FileExistsError("Use a fresh folder for new timings.")
    plan = prepare()
    warmup()
    dataset = {}
    for key in plan["input_sha256"]:
        with np.load(PILOT / "inputs" / (key + ".npz")) as raw:
            data = tuple(raw[k] for k in "Abclu")
        dataset[key] = data, groups_from_matrix(data)
    C.save(path, plan)
    observations = []
    for job in plan["schedule"]:
        result = observe(job["method"], *dataset[job["case"]])
        observations.append({**job, **result})
    C.save(dest, dict(protocol_sha256=C.digest(path), records=observations))
    print(len(observations), "attempts", sum(r["status"]=="completed" for r in observations), "completed")


if __name__ == "__main__":
    run()
