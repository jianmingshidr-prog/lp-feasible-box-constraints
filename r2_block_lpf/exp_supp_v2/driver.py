#!/usr/bin/env python3
"""Frozen experiment driver.  Usage:
  python -B driver.py prepare           # write protocol.json (once, before any run)
  python -B driver.py run STAGE         # run a stage (resumable, never overwrites a run)
"""
import sys, json, hashlib, random, subprocess, time, platform, os
from concurrent.futures import ThreadPoolExecutor
sys.dont_write_bytecode = True
from common import *

WORKERS = 4
PY = str(ROOT/'.venv/bin/python')
SOURCES = ['exp_supp_v2/common.py', 'exp_supp_v2/job.py', 'exp_supp_v2/driver.py', 'blocklpf_v2/blocklpf_v2.py', 'blocklpf/blocklpf.py',
           'code_dec1/benchmark.py', 'code_dec1/supplementary_hybrid.py']


def sha(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def prepare():
    path = HERE/'protocol.json'
    if path.exists():
        raise SystemExit('protocol.json exists; it is frozen')
    import numpy, scipy
    from scipy.optimize._highspy import _core as H
    hw = {k: subprocess.run(['sysctl', '-n', k], capture_output=True, text=True).stdout.strip()
          for k in ('machdep.cpu.brand_string', 'hw.physicalcpu', 'hw.logicalcpu', 'hw.memsize')}
    proto = {
        'study': 'AMENDMENT v2 (Dec 11 2026): final Block LP-Feasible v2 (blf2) and dual-guided v2 (dual2), options ' + json.dumps(V2_OPT) + ', K = round(' + str(V2_KMUL) + '*m); same instances, limit, accuracy, skip rules, workers as the frozen study, whose other runs are reused. Frozen study: '+'Block LP-Feasible, Dec 10 2026 revision experiment -- SUPPLEMENT (amendment): family r1draft = instance construction from the user R1 MATLAB script; added after the main protocol was frozen, identical methods/limits/rules',
        'created_unix': time.time(),
        'families': FAMILIES, 'sizes_n': SIZES, 'm_rule': 'm = n/10 and m = n/5', 'seeds': SEEDS,
        'stages': {str(k): v for k, v in STAGES.items()},
        'methods': {'blf_K1/Kq/Kh': 'Block LP-Feasible (geometric step + dual reuse + guards + full-pool dual safeguard), K = 1, round(m/4), round(m/2)',
                    'dual_K1/Kq/Kh': 'dual-guided block baseline, same K and master',
                    'lp_newton': 'existing LP-Newton implementation (code_dec1/matched_v2, unchanged)',
                    'highs': 'scipy.optimize.linprog highs-ds, 1 thread'},
        'limit_s': LIMIT_S, 'accuracy_tol': ACCURACY_TOL,
        'accuracy_definition': 'success = normal completion and relative objective error vs untimed HiGHS reference, scaled equality residual, bound violation all <= 1e-7',
        'timing': 'wall and CPU from method entry, including Phase I, initialization and master setup; excludes data loading, accuracy checks, file output',
        'threads': 'every method single-threaded (BLAS and HiGHS threads = 1)',
        'concurrency': f'{WORKERS} independent single-threaded worker processes on {hw.get("hw.physicalcpu")} physical cores; one fresh interpreter per attempt',
        'order': 'within each stage phase, attempts shuffled with random.Random(20261210)',
        'skip_rules': ['A: within a (family, m, n) group, a method that hits the time limit on both of the first two seeds is not run on the remaining three seeds (recorded as skipped_after_timeouts, counted as failures)',
                       'B: a method that fails to succeed on every seed of (family, n/m ratio) at size n (time limit or skipped) is not run at larger n for that family and ratio (recorded as skipped_larger_size)'],
        'instance_checks': 'full row rank, HiGHS feasibility, constraints bind (c\'v(c) - opt > 1e-6(1+|c\'v(c)|)) and optimum differs from the box maximiser v(c)',
        'netlib': 'not included: no netlib data available offline on this machine',
        'hardware': hw, 'platform': platform.platform(), 'python': sys.version.split()[0],
        'numpy': numpy.__version__, 'scipy': scipy.__version__, 'highs': H._Highs().version(),
        'source_sha256': {s: sha(ROOT/s) for s in SOURCES},
    }
    path.write_text(json.dumps(proto, indent=1))
    print('protocol frozen')


def records():
    out = {}
    if RUNS.exists():
        for p in RUNS.glob('*.json'):
            r = json.loads(p.read_text()); out[r['run_id']] = r
    return out


def run_stage(stage):
    proto = json.loads((HERE/'protocol.json').read_text())
    for s, h in proto['source_sha256'].items():
        if sha(ROOT/s) != h:
            raise SystemExit(f'source changed after freeze: {s}')
    manifest = {r['id']: r for r in json.loads((HERE/'instance_manifest.json').read_text())}
    for r in manifest.values():
        if sha(INST/r['file']) != r['sha256']:
            raise SystemExit('instance hash mismatch '+r['id'])
    RUNS.mkdir(exist_ok=True)
    log = open(HERE/f'run_stage{stage}.log', 'a')

    def rid(iid, mname):
        return f'{iid}__{mname}'

    def skipped(iid, mname, reason):
        meta = manifest[iid]
        row = {'run_id': rid(iid, mname), 'instance': iid, 'family': meta['family'], 'm': meta['m'], 'n': meta['n'],
               'seed': meta['seed'], 'method': mname, 'status': reason, 'success': False, 'accurate': False,
               'limit_s': LIMIT_S, 'wall_s': None}
        (RUNS/f'{row["run_id"]}.json').write_text(json.dumps(row, indent=1))

    def larger_size_blocked(fam, ratio, n, mname, recs):
        smaller = [s for s in SIZES if s < n]
        if not smaller:
            return False
        prev = max(smaller)
        rs = [r for r in recs.values() if r['family'] == fam and r['n'] == prev and r['m'] == prev//ratio and r['method'] == mname]
        return len(rs) == len(SEEDS) and not any(r['success'] for r in rs) and \
            all(r['status'] in ('time_limit', 'skipped_after_timeouts', 'skipped_larger_size') for r in rs)

    def execute(jobs):
        random.Random(20261210+stage).shuffle(jobs)
        def one(job):
            iid, mname = job
            t = time.time()
            p = subprocess.run([PY, '-B', '-W', 'ignore', str(HERE/'job.py'), iid, mname, rid(iid, mname)],
                               capture_output=True, text=True, cwd=HERE, timeout=LIMIT_S+600)
            if not (RUNS/f'{rid(iid, mname)}.json').exists():
                skipped(iid, mname, 'crashed'); 
                (RUNS/f'{rid(iid, mname)}.stderr.txt').write_text(p.stderr[-5000:])
            msg = f'{time.strftime("%H:%M:%S")} {rid(iid, mname)} {time.time()-t:.1f}s {p.stdout.strip()[-160:]}'
            print(msg, flush=True); log.write(msg+'\n'); log.flush()
        with ThreadPoolExecutor(WORKERS) as ex:
            list(ex.map(one, jobs))

    for phase in ('a', 'b'):
        recs = records()
        jobs = []
        for n in STAGES[stage]:
            for ratio in RATIOS:
                m = n//ratio
                for fam in FAMILIES:
                    seeds = SEEDS[:2] if phase == 'a' else SEEDS[2:]
                    for mname in methods(m):
                        for seed in seeds:
                            iid = instance_id(fam, m, n, seed)
                            if rid(iid, mname) in recs:
                                continue
                            if larger_size_blocked(fam, ratio, n, mname, recs):
                                skipped(iid, mname, 'skipped_larger_size'); continue
                            if phase == 'b':
                                first = [recs.get(rid(instance_id(fam, m, n, s), mname)) for s in SEEDS[:2]]
                                if all(r is not None and r['status'] in ('time_limit', 'skipped_after_timeouts', 'skipped_larger_size') for r in first):
                                    skipped(iid, mname, 'skipped_after_timeouts'); continue
                            jobs.append((iid, mname))
        print(f'stage {stage} phase {phase}: {len(jobs)} attempts', flush=True)
        execute(jobs)


if __name__ == '__main__':
    if sys.argv[1] == 'prepare':
        prepare()
    elif sys.argv[1] == 'run':
        run_stage(int(sys.argv[2]))
