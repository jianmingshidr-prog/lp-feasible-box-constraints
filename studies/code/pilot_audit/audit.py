"""Recover untimed LP-Feasible diagnostics on the eight archived pilot LPs."""
import csv
import json
from pathlib import Path
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
PILOT = HERE.parent / 'Revision_27_HiGHS_Pilot'
sys.dont_write_bytecode = True
sys.path.insert(0, str(PILOT))
import compare as C
np = C.np


def replay(data, method):
    # Retain a reference to the pilot's own recorder, if it creates one.
    seen = []

    class Capture(C.P.Recorder):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            seen.append(self)

        def master(self, *args):
            super().master(*args)
            if self.state['master_solves_completed'] == 1:
                assert self.master_object.size == 2
                # Reverse the sign for the maximization convention.
                self.first_dual = -np.asarray(self.master_object.h.getSolution().row_dual)

    def capture_vertex(A, b, c, l, u, pi, v):
        rec = seen[0]
        if rec.state['master_solves_completed'] == 1 and not rec.state['algorithm4_calls']:
            rec.first_affine = pi.copy(), v.copy()
        return C.certificate(A, b, c, l, u, pi, v)

    with patch.object(C.P, 'Recorder', Capture), patch.object(C.P, 'vertex_certificate', capture_vertex):
        x, value, info = C.feasible(data, method == 'formula')
    assert info['midpoint']
    assert len(seen) == int(info['certificate'] != 'initial_affine_vertex')
    return x, value, info, seen[0] if seen else None


def candidates(key, data, rec):
    A, b, c, l, u = data
    assert np.all(l == 0) and np.all(u == 1)
    h = A @ u
    affine = (c @ u / (h @ h)) * h
    first_pi, first_v = rec.first_affine
    assert np.allclose(first_pi, affine, rtol=1e-10, atol=1e-12)
    assert np.array_equal(first_v, C.B.box_vertex(c - A.T @ affine, l, u))
    out = []
    for source, pi, alpha in [('master_dual', rec.first_dual[:-1], rec.first_dual[-1]),
                              ('affine', first_pi, 0.)]:
        v = C.B.box_vertex(c - A.T @ pi, l, u)
        if source == 'affine':
            assert np.array_equal(v, first_v)
        error = A @ v - b
        passed = C.certificate(A, b, c, l, u, pi, v) is not None
        if source == 'affine':
            assert passed == (C.certificate(A, b, c, l, u, affine, v) is not None)
        residual = max(abs(alpha), abs(h @ pi + alpha - c @ u))
        assert residual < 1e-8
        out.append(dict(case=key, source=source, certified=passed,
            rows_violated=int(np.count_nonzero(error)), max_abs_error=max(abs(error)),
            alpha=alpha, max_abs_endpoint_residual=residual,
            multiplier=json.dumps(pi.tolist()), quota_errors=json.dumps(error.tolist())))
    return out


def write(name, rows):
    with (HERE / name).open('w', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys(), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def main():
    if not __debug__:
        raise RuntimeError('Run with assertions enabled.')
    protocol = PILOT / 'protocol.json'
    plan = json.loads(protocol.read_text())
    assert C.sources() == plan['source_sha256']
    sums = {p: h for h, p in (line.split(maxsplit=1) for line in
                              (PILOT / 'SHA256SUMS.txt').read_text().splitlines())}
    assert C.digest(protocol) == sums['protocol.json']
    rows, details, first = [], [], []
    for key, meta in plan['cases'].items():
        f = PILOT / 'inputs' / (key + '.npz')
        assert C.digest(f) == meta['sha256']
        with C.np.load(f) as z:
            data = tuple(z[k] for k in 'Abclu')
        for method in ('formula', 'master'):
            x, value, info, rec = replay(data, method)
            if method == 'master':
                first.extend(candidates(key, data, rec))
            for trial in range(1, C.REPEATS + 1):
                path = f'runs/{key}_{trial}_{method}.json'
                assert C.digest(PILOT / path) == sums[path], path
                ref = json.loads((PILOT / path).read_text())
                assert (ref['case'], ref['method'], ref['trial']) == (key, method, trial)
                assert ref['protocol_sha256'] == sums['protocol.json']
                assert ref['input_sha256'] == meta['sha256']
                assert ref['status'] == 'completed' and C.np.array_equal(ref['x'], x), path
                assert ref['value'] == value, path
                for field in ('certificate', 'midpoint', 'master_solves', 'safeguards', 'reuse_hits'):
                    assert ref.get(field) == info.get(field), (path, field)
            s = rec.state if rec else {}
            trace = s.get('master_trace', [])
            support = [t['positive_weight_support_size'] for t in trace]
            passes = s.get('algorithm3_iterations', 0)
            calls = s.get('algorithm4_calls', 0)
            assert passes == len(s.get('support_trace', []))
            assert calls == len(s.get('safeguard_trace', []))
            assert len(trace) == info['master_solves'] == s.get('master_solves_attempted', 0)
            initial = s.get('initial_pool_size', 0)
            final = s.get('last_solved_pool_size', 0)
            assert final == initial + s.get('geometric_additions', 0) + s.get('dual_additions', 0)
            rows.append(dict(case=key, method=method, m=data[0].shape[0], n=len(x),
                certificate=info['certificate'], master_solves=len(trace), outer_passes=passes,
                safeguard_calls=calls, geometric_additions=s.get('geometric_additions', 0),
                dual_additions=s.get('dual_additions', 0), reuse_hits=s.get('dual_reuse_hits', 0),
                initial_pool=initial, final_pool=final, min_support=min(support, default=''),
                max_support=max(support, default=''), final_support=support[-1] if trace else '',
                objective=value, matched_trials=C.REPEATS))
            if rec:
                added = ['initial'] + [a['kind'] for a in rec.master_object.append_trace]
                for t, kind in zip(trace, added, strict=True):
                    assert t['cumulative_pool_size'] == initial + t['master_solve'] - 1
                    details.append(dict(case=key, method=method, source=kind, **t))
    assert len(rows) == 16 and C.REPEATS == 3
    write('per_input.csv', rows)
    write('master_trace.csv', details)
    write('first_candidates.csv', first)
    print(f'{len(rows)} replays agree with {len(rows)*C.REPEATS} recorded returns. '
          f'{len(details)} master solves traced.')


if __name__ == '__main__':
    main()
