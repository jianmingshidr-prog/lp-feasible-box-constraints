#!/usr/bin/env python3
"""Small operational CLI checks, separate from both frozen scientific studies."""
from pathlib import Path
import json
import subprocess
import sys

sys.dont_write_bytecode = True
import certifier as C
import normalized_runner as NR
from validate import verify_original_input_certificate

HERE = Path(__file__).resolve().parent
OUT = HERE / 'cli_smoke_v2'


def main():
    driver = NR.import_driver()
    np = driver.np
    # Objective values below are assertions made after the CLI returns. Input
    # NPZ files contain only A,b,c,l,u; no reference values or transforms.
    cases = {
      'unique_optimum': ([[1, 1]], [1], [2, 1], [0, 0], [1, 1]),
      'bounds_infeasible': ([[1]], [2], [1], [0], [1]),
      'row_redundant': ([[1, 1], [2, 2], [-1, -1]], [1, 2, -1], [1, 3], [0, 0], [1, 1]),
      'equality_inconsistent': ([[1], [1]], [0, 1], [1], [0], [1]),
    }
    jobs = [(name, method) for name in ('unique_optimum', 'bounds_infeasible', 'row_redundant')
            for method in ('H', 'D', 'N')] + [('equality_inconsistent', 'H')]
    assert not (OUT / 'protocol.json').exists(), 'Refusing to overwrite smoke protocol/results'
    (OUT / 'inputs').mkdir(parents=True)
    for name, arrays in cases.items():
        np.savez(OUT / 'inputs' / (name + '.npz'),
                 **{k: np.asarray(a, dtype=np.float64) for k, a in zip(('A', 'b', 'c', 'l', 'u'), arrays)})
    protocol = {'scope': 'Nine small generic CLI solves plus one exact equality-inconsistency witness check; not a benchmark',
                'source_sha256': {n: C.sha(HERE/n) for n in ('smoke_cli.py', 'solve_certified.py', 'certifier.py', 'normalized_runner.py', 'validate.py')},
                'input_sha256': {name: C.sha(OUT/'inputs'/(name+'.npz')) for name in cases},
                'schedule': [{'case': n, 'method': m} for n, m in jobs],
                'known_reference_or_recovery_map_supplied_to_cli': False,
                'expected_check_only': {'unique_optimum': 'exact objective 2', 'row_redundant': 'exact objective 3',
                                        'bounds_infeasible': 'no false exact acceptance',
                                        'equality_inconsistent': 'directly verified original-row inconsistency witness'},
                'wall_limit_s': 10, 'timing_scope': 'diagnostic only; not a speed comparison'}
    C.dump(OUT/'protocol.json', protocol)
    reports = []
    for name, method in jobs:
        stem = name + '__' + method
        output = OUT/'results'/(stem+'.json')
        command = [sys.executable, '-B', 'solve_certified.py', 'cli_smoke_v1/inputs/'+name+'.npz',
                   '--method', method, '--output', 'cli_smoke_v2/results/'+stem+'.json']
        command[3] = 'cli_smoke_v2/inputs/' + name + '.npz'
        run = subprocess.run(command, cwd=HERE, capture_output=True, text=True)
        C.dump(OUT/'invocations'/(stem+'.json'), {'case': name, 'method': method, 'exit_code': run.returncode,
                                                'stdout': run.stdout, 'stderr': run.stderr})
        result = json.loads(output.read_text())
        assert result['known_reference_or_supplied_transform_used'] is False
        original = C.read_npz(OUT/'inputs'/(name+'.npz'))
        if name in ('unique_optimum', 'row_redundant'):
            assert run.returncode in (0, 2)
            if result['verified_feasible']:
                assert verify_original_input_certificate(original, result['postsolve'])
                value = C.Q(result['postsolve']['certificate']['lower'])
                upper = C.Q(result['postsolve']['certificate']['upper'])
                optimum = 2 if name == 'unique_optimum' else 3
                assert value <= optimum <= upper
                assert result['accepted_exact'] == (value == upper)
            else:
                assert not result['accepted_exact']
        elif name == 'bounds_infeasible':
            assert run.returncode == 2 and not result['accepted_exact'] and not result['verified_feasible']
            assert not result['certified_equality_infeasible']
        else:
            assert run.returncode == 0 and result['certified_equality_infeasible'] and not result['accepted_exact']
            witness = result['infeasibility_certificate']
            y = list(map(C.Q, witness['y'])); A, b = original[:2]
            assert all(sum((y[i]*A[i][j] for i in range(len(b))), C.Q(0)) == 0 for j in range(len(A[0])))
            assert sum((y[i]*b[i] for i in range(len(b))), C.Q(0)) == 1
            assert result['raw_solver'] is None
        reports.append({'case': name, 'method': method, 'result_kind': result['result_kind'],
                        'raw_solver_status': (result.get('raw_solver') or {}).get('solver_status'),
                        'accepted_exact': result['accepted_exact'],
                        'accepted_original_solver_point': result['accepted_original_solver_point'],
                        'primal_source': (result.get('postsolve') or {}).get('primal_source'),
                        'certificate_gap': ((result.get('postsolve') or {}).get('certificate') or {}).get('gap'),
                        'result_sha256': C.sha(output), 'exit_code': run.returncode})
    assert all(C.sha(HERE/n) == digest for n, digest in protocol['source_sha256'].items())
    C.dump(OUT/'validation.json', {'validation': 'PASS', 'protocol_sha256': C.sha(OUT/'protocol.json'),
                                 'checks': reports, 'lp_solver_calls': 9, 'algebra_only_inconsistency_checks': 1,
                                 'validation_meaning': 'All returned artifacts independently verified and no false acceptance; open gaps and failures remain explicit',
                                 'scope': protocol['scope'], 'known_reference_used_only_in_postoutput_test_assertions': True})
    print(json.dumps(reports, indent=2))


if __name__ == '__main__':
    main()
