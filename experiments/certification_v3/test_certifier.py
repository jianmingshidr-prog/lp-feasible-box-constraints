"""Structural checks of the new certificate code; no stored outcome/optimum use."""
from fractions import Fraction as Q
import unittest
import certifier as C


def data(A, b, c, l, u):
    return ([list(map(Q, row)) for row in A], list(map(Q, b)), list(map(Q, c)),
            list(map(Q, l)), list(map(Q, u)))


def saved(x):
    return {"x": x, "method": "unit_test", "solver_status": "completed",
            "returned_dual": None, "projection_residual": None}


class StructuralTests(unittest.TestCase):
    def test_rref_invariance_and_witness(self):
        A = [[Q(1), Q(1), Q(0)], [Q(0), Q(1), Q(1)]]; b = [Q(1), Q(2)]
        # Invertible row transform plus redundant row, all exact.
        D = [[2*A[0][j]+3*A[1][j] for j in range(3)],
             [A[0][j]-A[1][j] for j in range(3)],
             [5*A[0][j]+5*A[1][j] for j in range(3)]]
        d = [2*b[0]+3*b[1], b[0]-b[1], 5*b[0]+5*b[1]]
        x, y = C.rref_system(A, b), C.rref_system(D, d)
        self.assertEqual((x["C"], x["d"]), (y["C"], y["d"]))
        for row, rhs, t in zip(y["C"], y["d"], y["T"]):
            self.assertEqual(row, [sum(t[i]*D[i][j] for i in range(3)) for j in range(3)])
            self.assertEqual(rhs, C.dot(t, d))

    def test_inconsistent_system(self):
        self.assertTrue(C.rref_system([[1, 1], [2, 2]], [1, 3])["inconsistent"])

    def test_feasible_suboptimal_point_is_not_optimized(self):
        D = data([[1, 1]], [1], [1, 0], [0, 0], [1, 1])
        r = C.certify(D, C.rref_system(D[0], D[1]), saved([0.5, 0.5]))
        self.assertEqual(r["primal_source"], "unchanged")
        self.assertEqual(r["outcome"], "feasible_gap_open")
        self.assertEqual(r["certificate"]["x"], ["1/2", "1/2"])

    def test_near_active_repair_is_exact(self):
        D = data([[1, 1]], [1], [1, 0], [0, 0], [1, 1])
        r = C.certify(D, C.rref_system(D[0], D[1]), saved([0.999999999, 0.0]))
        self.assertEqual(r["primal_source"], "near_bound_affine_repair")
        self.assertEqual(r["outcome"], "exact_optimum")
        self.assertEqual(r["certificate"]["x"], ["1", "0"])

    def test_primal_repair_does_not_use_objective(self):
        D = data([[1, 1]], [1], [1, 0], [0, 0], [1, 1])
        E = (D[0], D[1], [Q(-700), Q(913)], D[3], D[4])
        canon = C.rref_system(D[0], D[1]); raw = [Q(0.1), Q(0.7)]
        self.assertEqual(C.prepare_primal(D, canon, raw), C.prepare_primal(E, canon, raw))

    def test_failed_active_repair_then_fixed_free_solve(self):
        D = data([[1, 1]], [1], [1, 0], [0, 0], [1, 1])
        r = C.certify(D, C.rref_system(D[0], D[1]), saved([0.0, 0.0]))
        self.assertTrue(r["primal_attempts"][1]["inconsistent"])
        self.assertEqual(r["primal_source"], "equality_only_repair")
        self.assertEqual(r["certificate"]["x"], ["1", "0"])

    def test_any_dual_produces_valid_bound(self):
        D = data([[1, 1]], [1], [1, 0], [0, 0], [1, 1])
        for pi in ([Q(-100)], [Q(0)], [Q(1, 3)], [Q(100)]):
            self.assertGreaterEqual(C.dual_box_bound(D, pi)[0], Q(1))

    def test_missing_and_nonfinite_candidates(self):
        D = data([[1]], [0], [1], [0], [1]); canon = C.rref_system(D[0], D[1])
        self.assertEqual(C.certify(D, canon, saved(None))["outcome"], "missing_candidate")
        self.assertEqual(C.certify(D, canon, saved([float("nan")]))["outcome"], "invalid_candidate")

    def test_redundant_canonical_multiplier_maps_back(self):
        D = data([[1, 1], [2, 2]], [1, 2], [1, 0], [0, 0], [1, 1])
        r = C.certify(D, C.rref_system(D[0], D[1]), saved([1.0, 0.0]))
        self.assertEqual(r["outcome"], "exact_optimum")
        pi = list(map(Q, r["certificate"]["pi"]))
        self.assertEqual(C.dual_box_bound(D, pi)[0], Q(r["certificate"]["lower"]))


if __name__ == "__main__":
    unittest.main()
