#!/usr/bin/env python3
"""Exact rational checks for theory_candidates.tex; no LP solver or data writes."""
from fractions import Fraction as F
from itertools import product


def vec(x):
    return [F(a) for a in x]


def mat(a):
    return [vec(row) for row in a]


def tr(a):
    return [list(row) for row in zip(*a)]


def dot(x, y):
    return sum((a*b for a, b in zip(x, y)), F(0))


def mv(a, x):
    return [dot(row, x) for row in a]


def mm(a, b):
    return [[dot(row, col) for col in tr(b)] for row in a]


def sub(x, y):
    return [a-b for a, b in zip(x, y)]


def add(x, y):
    return [a+b for a, b in zip(x, y)]


def scale(k, x):
    return [k*a for a in x]


def rref(a):
    a = [list(row) for row in a]
    if not a:
        return [], []
    row, pivots = 0, []
    for col in range(len(a[0])):
        pick = next((j for j in range(row, len(a)) if a[j][col]), None)
        if pick is None:
            continue
        a[row], a[pick] = a[pick], a[row]
        q = a[row][col]
        a[row] = [x/q for x in a[row]]
        for j in range(len(a)):
            if j != row:
                q = a[j][col]
                a[j] = [x-q*y for x, y in zip(a[j], a[row])]
        pivots.append(col)
        row += 1
        if row == len(a):
            break
    return a, pivots


def rank(a):
    return len(rref(a)[1])


def inverse(a):
    n = len(a)
    aug = [row + [F(i == j) for j in range(n)] for i, row in enumerate(a)]
    out, pivots = rref(aug)
    assert pivots[:n] == list(range(n)), 'Singular inverse request'
    return [row[n:] for row in out]


def independent_rows(a):
    basis = []
    for row in a:
        if rank(basis + [row]) > len(basis):
            basis.append(row)
    return basis


def intrinsic(a, c, x0, support):
    """Exact equivalent to row-space QR formula, using a rational row basis.

    Normal equations are used only for this exact tiny verification; the
    proposed floating-point implementation should use QR/SVD, not inverses.
    """
    a = independent_rows(a)
    if not a:
        assert all(dot(sub(v, x0), c) == 0 for v in support)
        return c
    ginv = inverse(mm(a, tr(a)))
    free = mv(ginv, mv(a, c))
    constraints, rhs = [], []
    for v in support:
        w = sub(v, x0)
        row, value = mv(a, w), dot(w, c)
        if rank(constraints + [row]) > len(constraints):
            constraints.append(row)
            rhs.append(value)
        else:
            aug = [r+[b] for r, b in zip(constraints, rhs)] + [row+[value]]
            assert rank(aug) == len(constraints), 'Inconsistent active equations'
    if constraints:
        adj = mm(ginv, tr(constraints))
        gram = mm(constraints, adj)
        free = add(free, mv(adj, mv(inverse(gram), sub(rhs, mv(constraints, free)))))
    d = sub(c, mv(tr(a), free))
    assert all(dot(sub(v, x0), d) == 0 for v in support)
    return d


def box_gap(d, x0):
    return sum((max(F(0), a) for a in d), F(0)) - dot(d, x0)


def oracle(d):
    return [F(a > 0) for a in d]


def check_fixed_lp():
    a = mat([[1, 0, 0], [0, 1, 0]])
    b, c = vec([F(1, 2), F(1, 2)]), vec([1, 0, 1])
    x0 = vec([F(1, 2), F(1, 2), 1])
    support = [vec([0, 0, 1]), vec([1, 1, 1])]
    n = vec([F(1, 2), F(1, 2)])
    for k in map(F, [-5, 0, F(1, 2), 1, 2, F(7, 3), 10]):
        t = mat([[k, 1-k], [1, -1]])
        assert t[0][0]*t[1][1]-t[0][1]*t[1][0] == -1
        assert mv(t, vec([1, 1])) == vec([1, 0])
        p = mv(tr(t), vec([1, 0]))
        assert p == vec([k, 1-k])
        tinv = inverse(t)
        metric = mm(tinv, tr(tinv))
        assert mv(metric, p) == vec([1, 1])  # stationarity in active span
        h = sum((entry*entry for row in t for entry in row), F(0))
        assert h == 2*k*k-2*k+3
        gram = mm(tr(t), t)
        assert gram[0][0]+gram[1][1] == h
        assert gram[0][0]*gram[1][1]-gram[0][1]*gram[1][0] == 1
        # Correct pullback norm is ||T^{-T}p||, including nonsymmetric T.
        assert dot(mv(tr(tinv), p), mv(tr(tinv), p)) == dot(p, mv(metric, p))
        d = sub(c, mv(tr(a), p))
        assert box_gap(d, x0) == abs(k-1)
        assert max(dot(d, sub(vec(v), x0)) for v in product([0, 1], repeat=3)) == abs(k-1)
        assert intrinsic(mm(t, a), c, x0, support) == vec([0, 0, 1])
        assert mv(t, b) == vec([F(1, 2), 0])
        # General SPD construction Qp=n.
        ap = dot(n, p)
        q = [[n[i]*n[j]/ap + F(i == j)-p[i]*p[j]/dot(p, p)
              for j in range(2)] for i in range(2)]
        assert mv(q, p) == n
        assert q[0][0] > 0 and q[0][0]*q[1][1]-q[0][1]*q[1][0] > 0
    print('PASS: fixed LP, 7 exact rational row transforms, unbounded-gap identity, SPD construction')


def check_intrinsic_invariance():
    a = mat([[1, 0, 0, 1], [0, 1, 1, 0]])
    c = vec([2, -1, 3, 4])
    support = [vec([0, 0, 1, 0]), vec([1, 1, 1, 0])]
    x0 = scale(F(1, 2), add(*support))
    d = intrinsic(a, c, x0, support)
    for t in [mat([[2, 1], [1, 1]]), mat([[3, -2], [1, 4]]), mat([[0, 1], [2, 3]])]:
        assert intrinsic(mm(t, a), c, x0, support) == d
    redundant = [add(a[0], a[1]), sub(scale(F(2), a[0]), a[1]), a[1]]
    assert intrinsic(redundant, c, x0, support) == d
    shifted = add(c, mv(tr(a), vec([3, -2])))
    assert intrinsic(a, shifted, x0, support) == d
    assert intrinsic(a, scale(F(3), shifted), x0, support) == scale(F(3), d)
    assert oracle(scale(F(3), d)) == oracle(d)
    # Full support: all active choices give the unique row-space multiplier.
    a2 = mat([[1, 0, 0], [0, 1, 0]])
    s2 = [vec([0, 0, 1]), vec([1, 0, 1]), vec([0, 1, 1])]
    x2 = vec([F(1, 3), F(1, 3), 1])
    assert intrinsic(a2, vec([1, 2, 3]), x2, s2) == vec([0, 0, 3])
    print('PASS: row changes, reordered redundant rows, objective shifts/scaling, full-support agreement')


def check_limitations_and_pool_span():
    a = mat([[1, 1, 1]])
    x0 = vec([0, 0, 1])
    for m in map(F, [1, 2, 10, 100]):
        c = vec([0, -2*m, 1])
        d = intrinsic(a, c, x0, [x0])
        assert d == scale(F(1, 3), vec([2*m-1, -4*m-1, 2*m+2]))
        assert oracle(d) == vec([1, 0, 1])
        assert box_gap(d, x0) == (2*m-1)/3
        assert box_gap(c, x0) == 0  # pi=0 is an exact global certificate
        assert max(c) == 1          # simplex-feasible LP optimum at e3
    a2 = mat([[1, 0, 0], [0, 1, 0]])
    x2 = vec([F(1, 2), F(1, 2), 1])
    s2 = [vec([0, 0, 1]), vec([1, 1, 1])]
    e = [mv(a2, sub(v, x2)) for v in s2]
    assert rank(e) == 1
    assert rank(e + [mv(a2, sub(vec([0, 0, 0]), x2))]) == 1
    assert rank(e + [mv(a2, sub(vec([1, 0, 1]), x2))]) == 2
    # Same positive support, two disjoint dual sets pi>=1 and pi<=-1.
    ap = mat([[1, -1]])
    plus, minus = vec([1, 0]), vec([0, 1])
    assert mv(ap, plus) == vec([1]) and mv(ap, minus) == vec([-1])
    middle = scale(F(1, 2), add(plus, minus))
    assert mv(ap, middle) == vec([0]) and sum(middle) == 1
    print('PASS: intrinsic failure family, sharp span examples, disjoint restricted-dual example')



def check_conditioned_bound_and_residual_metrics():
    # Exact equality construction for the classical Wielandt sensitivity bound.
    for k in (F(1), F(3, 2), F(2), F(10)):
        q = k*k
        aa, bb, dd = (q*q+1)/(q+1), -k*(q-1)/(q+1), 2*q/(q+1)
        t = (k-1/k)/2
        assert aa+dd == 1+q and aa*dd-bb*bb == q
        assert bb+t*dd == 0
        assert aa > 0 and dd > 0 and q > 0
        # Eigenvalues 1,q certify cond(Q)=k^2 without irrational arithmetic.
        assert (aa-1)*(dd-1)-bb*bb == 0
        assert (aa-q)*(dd-q)-bb*bb == 0
    vertices = [vec([0,0]), vec([0,1]), vec([1,0]), vec([1,1])]
    for x, expected in ((vec([F(1,2),F(1,2)]), mat([[1,0],[0,1]])),
                        (vec([0,0]), mat([[2,1],[1,2]]))):
        metric = [[sum((v[i]-x[i])*(v[j]-x[j]) for v in vertices)
                   for j in range(2)] for i in range(2)]
        assert metric == expected
    pi = F(1,5)
    d = vec([1-pi,2*pi])
    assert sum(z*z for z in d) == F(4,5)
    assert sum(d[i]*mat([[2,1],[1,2]])[i][j]*d[j] for i in range(2) for j in range(2)) == 2+6*pi*pi
    assert 2+6*pi*pi > 2
    print('PASS: sharp conditioned multiplier construction and Su residual-metric coincidence/separation')

if __name__ == '__main__':
    check_fixed_lp()
    check_intrinsic_invariance()
    check_limitations_and_pool_span()
    check_conditioned_bound_and_residual_metrics()
    print('All checks used exact Fraction arithmetic. They verify examples, not replace the proofs.')
