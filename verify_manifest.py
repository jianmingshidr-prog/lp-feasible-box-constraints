#!/usr/bin/env python3
"""Check the immutable scientific snapshot using only the standard library."""
from pathlib import Path
from collections import Counter
from fractions import Fraction
import hashlib
import json
import math

ROOT = Path(__file__).resolve().parent
EXP = ROOT / 'experiments'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def manifest(name):
    entries = {}
    for line in (ROOT / name).read_text().splitlines():
        digest, relative = line.split('  ', 1)
        path = Path(relative)
        require(not path.is_absolute() and '..' not in path.parts,
                'Unsafe manifest path: ' + relative)
        require(relative not in entries, 'Duplicate manifest entry: ' + relative)
        require(len(digest) == 64 and all(c in '0123456789abcdef' for c in digest),
                'Invalid SHA-256 value: ' + relative)
        require((ROOT / path).is_file(), 'Missing file: ' + relative)
        require(sha(ROOT / path) == digest, 'Hash mismatch: ' + relative)
        entries[relative] = digest
    return entries


def read(name):
    return json.loads((EXP / name).read_text())


def key(row):
    return tuple(row[k] for k in ('family', 'm', 'n', 'seed'))


def main():
    all_files = manifest('FILE_MANIFEST.sha256')
    scientific = manifest('SCIENTIFIC_SOURCE_MANIFEST.sha256')
    require(len(scientific) == 169, 'Expected 169 original scientific files')
    require(all(k.startswith('experiments/') for k in scientific),
            'Scientific manifest includes an unexpected path')
    require(all(all_files.get(k) == v for k, v in scientific.items()),
            'Package/source manifest disagreement')
    inputs = read('instance_manifest.json')
    require(len(inputs) == len({key(r) for r in inputs}) == 60,
            'Expected 60 unique saved inputs')
    for row in inputs:
        require(sha(EXP / row['file']) == row['sha256'],
                'Saved input mismatch: ' + row['file'])
    expected = {key(r) for r in inputs}
    timing, summary = read('results_full.json'), read('summary.json')
    hybrid, newton = read('supplementary_hybrid.json'), read('supplementary_newton.json')
    require(len(timing) == len({(*key(r), r['method']) for r in timing}) == 180,
            'Expected 180 unique timing records')
    require(len(summary) == 9, 'Expected nine timing summaries')
    for rows in (hybrid, newton):
        require(len(rows) == len({key(r) for r in rows}) == 60,
                'Expected 60 unique diagnostic records')
        require({key(r) for r in rows} == expected, 'Diagnostic input-set mismatch')
    require(Counter(r['status'] for r in hybrid) == {'completed': 35, 'time_limit': 25},
            'Hybrid diagnostic status mismatch')
    require(Counter(r['status'] for r in newton) == {'ok': 56, 'numerical_failure': 3, 'timeout': 1},
            'Newton diagnostic status mismatch')
    require(Counter((r['method'], r['status']) for r in timing) == {
        ('hybrid', 'ok'): 36, ('hybrid', 'failed'): 24,
        ('lp_newton', 'ok'): 56, ('lp_newton', 'failed'): 4,
        ('highs_ds', 'ok'): 60}, 'Original timing status mismatch')
    vectors = []
    for h in hybrid:
        for name in ('reference_solution', 'hybrid_solution'):
            x = h[name]['x']
            require(len(x) == h['n'] and all(math.isfinite(v) for v in x),
                    'Invalid reference/hybrid vector')
            vectors.append(x)
        split = read('supplementary_hybrid/' + h['instance_id'] + '.json')
        require(split == h, 'Split and combined hybrid records differ')
    for n in newton:
        require(len(n['x']) == n['n'] and all(math.isfinite(v) for v in n['x']),
                'Invalid Newton vector')
        vectors.append(n['x'])
    require(len(vectors) == 180 and sum(map(len, vectors)) == 38700,
            'Vector component count mismatch')
    negative_zeros = sum(v == 0 and math.copysign(1, v) < 0 for x in vectors for v in x)
    require(negative_zeros == 141, 'Signed-zero count mismatch')
    counts = {name: sum(len(r[name]) for r in hybrid)
              for name in ('master_trace', 'support_trace', 'safeguard_trace')}
    counts.update({name: sum(len(r[name]) for r in newton)
                   for name in ('projection_history', 'newton_history')})
    require(counts == {'master_trace': 38145, 'support_trace': 23103,
                       'safeguard_trace': 1108, 'projection_history': 195,
                       'newton_history': 184}, 'Trace counts differ')
    require(sum(counts.values()) == 62735, 'Expected 62,735 trace rows')
    failed = [r for r in newton if r['status'] != 'ok']
    require(len(failed) == 4 and all(not r['newton_history'] for r in failed)
            and sum(len(r['projection_history']) for r in failed) == 11,
            'Missing-history scope differs')
    require(sum(bool(r['hybrid_point_feasible']) for r in hybrid) == 60,
            'Hybrid retained-point feasibility count differs')
    require(sum(r['scaled_equality_residual'] <= 1e-7 for r in newton) == 57,
            'Newton retained-point equality count differs')
    env, hm, nm = read('environment.json'), read('supplementary_hybrid_metadata.json'), read('supplementary_newton_metadata.json')
    frozen = sha(EXP / 'benchmark.py')
    require(frozen == env['source_sha256'] == hm['frozen_benchmark_sha256'] == nm['benchmark_sha256'],
            'Frozen benchmark source mismatch')
    require(sha(EXP / 'supplementary_hybrid.py') == hm['supplementary_driver_sha256'],
            'Guarded driver source mismatch')
    require(sha(EXP / 'replay_newton.py') == nm['driver_sha256'], 'Newton driver source mismatch')
    require(sha(EXP / 'results_full.json') == hm['original_results_sha256'],
            'Original timing data hash mismatch')
    stress = read('stress_independent_validation.json')
    raw = stress['original_saved_guarded_stress_result']
    require(raw['passes_saved_standard_checks'] and not raw['passes_independent_objective_check'],
            'Raw stress failure was not preserved')
    exact = Fraction(stress['exact_rational_audit_of_generated_binary64_input']['optimal_value_rational'])
    require(abs(float(exact) - 2.299999991118216) < 1e-14, 'Stress optimum differs')
    for name in ('guarded_result_checked_against_original_input', 'direct_result_checked_against_original_input'):
        require(stress['preconditioned_variant'][name]['passes_independent_objective_check'],
                'Preconditioned stress result differs')
    print(json.dumps({'verification': 'PASS', 'packaged_file_hashes_checked': len(all_files),
                      'original_scientific_source_hashes_checked': len(scientific),
                      'saved_inputs': 60, 'original_timing_records': 180, 'timing_summaries': 9,
                      'saved_vectors': 180, 'vector_components': 38700,
                      'trace_rows': sum(counts.values()), 'negative_zero_components': negative_zeros,
                      'stress_failure_and_separate_recovery_preserved': True,
                      'new_experiments_run': False}, indent=2))


if __name__ == '__main__':
    main()
