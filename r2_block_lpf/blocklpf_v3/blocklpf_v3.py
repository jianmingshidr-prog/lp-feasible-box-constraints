#!/usr/bin/env python3
"""Block LP-Feasible v2 (Dec 10 speed-up study): v1 + optional changes in OPT.

OPT: extra_flips (extra block columns per priced block: the oracle vertex with the
j smallest-|d| coordinates flipped, added only with positive reduced cost),
prune_after/prune_budget (bounded pruning), init_vc (add v(c) blocks to P_0),
strategy (HiGHS simplex strategy of the master). All changes only ADD columns,
except pruning, which happens at most prune_budget times; finite termination holds.

Block LP-Feasible (Dec 10 revision).

Problem (same convention as the Dec 1 code):  max c'x  s.t.  Ax = b,  l <= x <= u.

The coordinates are split into K contiguous blocks J_1..J_K.  A pool column is a
pair (k, v) with v a vertex of the box restricted to J_k.  Restricted master:

    max  sum_(k,v) (c_k'v) w_kv
    s.t. sum_(k,v) (A_k v) w_kv = b,   sum_(v) w_kv = 1  (k = 1..K),   w >= 0,

with dual (pi, alpha_1..alpha_K).  K = 1 is exactly the Dec 1 master and, with
the same options, reproduces the Dec 1 method (persistent_v3 / dual_reuse_v4).

One outer iteration (Algorithm 1 of the paper, blockwise):
  * full positive basis (m+K basic structural columns) -> reuse the master dual:
    vhat = t(-pi, 1), t = (gamma-U)/(1+|pi|^2)                       [dual reuse]
  * otherwise reduce the positive support (block-convexity null-space reduction)
    and compute the affine minimum-norm point vhat of the block-sum affine hull
        { sum_k Mbar_k s_k : s_k in aff(S_k) } - q,   Mbar_k = [A_k; c_k'],
    with the Dec 1 guards (weights, point preservation, numerical rank,
    orthogonality, zero direction, last-coordinate sign).
  * candidate xhat = v(-Mbar' vhat), split into K block columns; geometric
    certificate by U(pi_a) - gamma <= tol, pi_a = -vhat_{1:m}/vhat_{m+1}.
  * new block columns are appended; strict increase -> next iteration;
    otherwise (or on a rejected calculation) the full-pool dual safeguard.
Safeguard (Algorithm 2, blockwise): with the master dual, rho_k =
max_{v in box_k} d_k'v - alpha_k; certify if sum_k rho_k = U(pi) - gamma <= tol,
else append every block column with rho_k > 0 (each is absent from the pool).

The pool never shrinks, so the column-generation termination argument applies.
"""
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
CODE = HERE.parent/'code_dec1'
sys.path[:0] = [str(CODE)]
import benchmark as B            # Dec 1 helpers: lp(), decompose(), deadline, thread env
import supplementary_hybrid as G  # Dec 1 guard thresholds
from scipy.linalg import null_space
from scipy.optimize._highspy import _core as H

np = B.np
GUARDS = G.GUARDS
MASTER_OPTIONS = {'output_flag': False, 'threads': 1, 'parallel': 'off',
                  'solver': 'simplex', 'simplex_strategy': 4,
                  'primal_feasibility_tolerance': 1e-9,
                  'dual_feasibility_tolerance': 1e-9}
SUPPORT_THRESHOLD = 1e-11
OPT = {'extra_flips': 0, 'prune_after': 0, 'prune_budget': 20, 'init_vc': False, 'strategy': 4}
ACTIVE_DUAL_TOLERANCE = 1e-8


def ok(status, what):
    if status != H.HighsStatus.kOk:
        raise RuntimeError(f'{what}: {status}')


def make_blocks(n, K):
    if not 1 <= K <= n:
        raise ValueError('need 1 <= K <= n')
    return [np.asarray(J) for J in np.array_split(np.arange(n), K)]


class BlockMaster:
    """Persistent HiGHS master with K convexity rows; columns are only appended."""

    def __init__(self, A, b, c, blocks):
        self.A, self.b, self.c, self.blocks = A, b, c, blocks
        self.m, self.K = A.shape[0], len(blocks)
        self.rows = self.m+self.K
        self.cap = 256
        self.size = 0
        self.lifted = np.empty((self.m+1, self.cap), order='F')   # [A_k v; c_k'v]
        self.block = np.empty(self.cap, dtype=np.int64)
        self.vert = []                                            # block-length vertices
        self.seen = [set() for _ in blocks]
        self.h = H._Highs()
        for k, v in MASTER_OPTIONS.items():
            ok(self.h.setOptionValue(k, v), k)
        ok(self.h.setOptionValue('simplex_strategy', OPT['strategy']), 'strategy')
        self.age = np.zeros(self.cap, dtype=np.int64)
        rhs = np.r_[b, np.ones(self.K)]
        e = np.empty(0, np.int32)
        ok(self.h.addRows(len(rhs), rhs, rhs, 0, e, e, np.empty(0)), 'addRows')
        self.solve_wall = 0.
        self.solves = 0
        self.simplex_iterations = 0
        self.max_support = 0

    def contains(self, k, v):
        return v.tobytes() in self.seen[k]

    def add(self, items):
        """items: list of (k, block vertex).  Returns the number appended."""
        items = [(k, v) for k, v in items if not self.contains(k, v)]
        if not items:
            return 0
        nn = len(items)
        while self.size+nn > self.cap:
            self.cap *= 2
            L = np.empty((self.m+1, self.cap), order='F'); L[:, :self.size] = self.lifted[:, :self.size]
            bl = np.empty(self.cap, dtype=np.int64); bl[:self.size] = self.block[:self.size]
            self.lifted, self.block = L, bl
            ag = np.zeros(self.cap, dtype=np.int64); ag[:self.size] = self.age[:self.size]; self.age = ag
        # Same arithmetic as the Dec 1 master: one gemm per block batch, gemv for one column.
        order = sorted(range(nn), key=lambda j: items[j][0])
        items = [items[j] for j in order]
        lifted = np.empty((self.m+1, nn))
        j0 = 0
        while j0 < nn:
            k = items[j0][0]
            j1 = j0
            while j1 < nn and items[j1][0] == k:
                j1 += 1
            J = self.blocks[k]
            Ak, ck = self.A[:, J[0]:J[-1]+1], self.c[J[0]:J[-1]+1]
            if j1-j0 == 1:
                v = items[j0][1]
                lifted[:-1, j0] = Ak@v
                lifted[-1, j0] = float(ck@v)
            else:
                Vk = np.column_stack([items[j][1] for j in range(j0, j1)])
                lifted[:-1, j0:j1] = Ak@Vk
                lifted[-1, j0:j1] = ck@Vk
            j0 = j1
        idx = np.empty((self.m+1)*nn, np.int32)
        val = np.empty((self.m+1)*nn)
        for j, (k, v) in enumerate(items):
            idx[j*(self.m+1):(j+1)*(self.m+1)] = np.r_[np.arange(self.m), self.m+k]
            val[j*(self.m+1):(j+1)*(self.m+1)] = np.r_[lifted[:-1, j], 1.]
        ok(self.h.addCols(nn, -lifted[-1], np.zeros(nn), np.full(nn, np.inf), (self.m+1)*nn,
                          (np.arange(nn+1)*(self.m+1)).astype(np.int32), idx, val), 'addCols')
        self.lifted[:, self.size:self.size+nn] = lifted
        self.age[self.size:self.size+nn] = 0
        for j, (k, v) in enumerate(items):
            self.block[self.size+j] = k
            self.vert.append(v.copy())
            self.seen[k].add(v.tobytes())
        self.size += nn
        return nn

    def solve(self):
        B.check_deadline()
        rem = np.inf if B.DEADLINE is None else B.DEADLINE-time.perf_counter()
        if rem <= 0:
            raise TimeoutError('master wall time limit')
        ok(self.h.setOptionValue('time_limit', self.h.getRunTime()+rem), 'time_limit')
        s = time.perf_counter()
        self.h.run()
        self.solve_wall += time.perf_counter()-s
        status = self.h.getModelStatus()
        B.check_deadline()
        if status == H.HighsModelStatus.kTimeLimit:
            raise TimeoutError('master solver time limit')
        if status not in (H.HighsModelStatus.kOptimal, H.HighsModelStatus.kTimeLimit):
            # warm-started dual simplex can misreport a feasible master as infeasible; retry once cold
            self.cold_retries = getattr(self, 'cold_retries', 0)+1
            self.h.clearSolver()
            self.h.run()
            status = self.h.getModelStatus()
            B.check_deadline()
            if status == H.HighsModelStatus.kTimeLimit:
                raise TimeoutError('master solver time limit')
        if status != H.HighsModelStatus.kOptimal:
            raise RuntimeError(f'master status {status}')
        info = self.h.getInfo()
        self.solves += 1
        self.simplex_iterations += int(info.simplex_iteration_count)
        self.per_solve = getattr(self, 'per_solve', []); self.per_solve.append((int(info.simplex_iteration_count), round(time.perf_counter()-s, 3), self.size))
        sol = self.h.getSolution()
        if not sol.value_valid or not sol.dual_valid:
            raise RuntimeError('invalid master primal or dual solution')
        w = np.asarray(sol.col_value)
        dual = -np.asarray(sol.row_dual)
        gamma = -float(info.objective_function_value)
        x = self.point(w, np.flatnonzero(w != 0.))
        self.max_support = max(self.max_support, int(np.sum(w > SUPPORT_THRESHOLD)))
        self.age[:self.size] = np.where(w > 0, 0, self.age[:self.size]+1)
        return {'w': w, 'pi': dual[:self.m], 'alpha': dual[self.m:], 'gamma': gamma, 'x': x}

    def prune(self, after):
        """Delete nonbasic columns with zero weight in the last `after` solves."""
        status, bv = self.h.getBasicVariables()
        basic = np.zeros(self.size, bool)
        bv = np.asarray(bv); basic[bv[bv >= 0]] = True
        dead = np.flatnonzero((self.age[:self.size] >= after) & ~basic)
        if len(dead) == 0:
            return 0
        ok(self.h.deleteCols(len(dead), dead.astype(np.int32)), 'deleteCols')
        keep = np.ones(self.size, bool); keep[dead] = False
        for j in dead:
            self.seen[self.block[j]].discard(self.vert[j].tobytes())
        kk = np.flatnonzero(keep)
        self.lifted[:, :len(kk)] = self.lifted[:, kk]
        self.block[:len(kk)] = self.block[kk]
        self.age[:len(kk)] = self.age[kk]
        self.vert = [self.vert[j] for j in kk]
        self.size = len(kk)
        return len(dead)

    def point(self, w, ix):
        x = np.zeros(self.A.shape[1])
        bl = self.block[ix]
        for k in np.unique(bl):
            jj = ix[bl == k]
            J = self.blocks[k]
            x[J[0]:J[-1]+1] = np.column_stack([self.vert[j] for j in jj])@w[jj]
        return x


def phase_one_self(data, blocks, pricing, st):
    """Phase I by the same block method: max -1'(s+ + s-) s.t. Ax + s+ - s- = b, x in the box,
    0 <= s+- <= |b-Ax0|, started from the box vertex x0 = v(c) (a feasible point of this LP).
    The slacks form one extra block.  Returns a Phase II master whose initial pool is the x-part
    of the Phase I pool (feasible because the optimal slack-block vertex is s = 0)."""
    A, b, c, l, u = data
    m, n = A.shape
    x0 = box_vertex(c, l, u)
    r = b-A@x0
    # rows scaled by 1/(1+|b_i|) and slacks by |r_i| (unit slack bounds): same LP, better conditioned master
    rs = 1./(1.+np.abs(b))
    sc = np.where(np.abs(r) > 0, np.abs(r)*rs, 1.)
    Aa = np.hstack((A*rs[:, None], np.diag(sc), -np.diag(sc)))
    ca = np.r_[np.zeros(n), -np.ones(2*m)]
    la = np.r_[l, np.zeros(2*m)]
    ua = np.r_[u, (r > 0).astype(float), (r < 0).astype(float)]
    ba = b*rs
    r = r*rs/sc
    blocks1 = list(blocks)+[np.arange(n, n+2*m)]
    s0 = np.r_[(r > 0).astype(float), (r < 0).astype(float)]
    init = [(k, x0[J].copy()) for k, J in enumerate(blocks)]+[(len(blocks), s0)]
    saved = dict(OPT); OPT['init_vc'] = False
    try:
        _, st1 = solve((Aa, ba, ca, la, ua), pricing='dual', blocks=blocks1, init_items=init)   # Phase I always by dual pricing
    finally:
        OPT.clear(); OPT.update(saved)
    m1 = st1['_master']
    if st1['upper_bound'] < -1e-8*(1+m):
        raise RuntimeError('positive Phase I residual (infeasible)')
    st['phase_i_iterations'] = st1['outer_iterations']
    st['phase_i_master_iterations'] = m1.simplex_iterations
    master = BlockMaster(A, b, c, blocks)
    w = np.asarray(m1.h.getSolution().col_value)
    items = [(int(m1.block[j]), m1.vert[j]) for j in range(m1.size) if m1.block[j] < len(blocks)]
    master.add(items)
    return master


# ---------------------------------------------------------------- geometry
def block_images(master, ix, rows='A'):
    """A_k W_k (or Mbar_k W_k) for the support ix, one gemm per block (Dec 1 arithmetic)."""
    out = np.empty((master.m+(rows == 'M'), len(ix)))
    bl = master.block[ix]
    for k in np.unique(bl):
        pos = np.flatnonzero(bl == k)
        J = master.blocks[k]
        Mk = master.A[:, J[0]:J[-1]+1] if rows == 'A' else np.vstack((master.A, master.c))[:, J[0]:J[-1]+1]
        out[:, pos] = Mk@np.column_stack([master.vert[j] for j in ix[pos]])
    return out


def block_compress(master, w):
    """Block analogue of the Dec 1 compress(): reduce the positive support until
    the columns (A_k v, e_k) are linearly independent, keeping x and the cost.
    For K = 1 this is the Dec 1 routine (rows A W and 1')."""
    ix = np.flatnonzero(w > SUPPORT_THRESHOLD)
    z = w[ix].copy()
    bl = master.block[ix]
    for k in np.unique(bl):
        z[bl == k] /= z[bl == k].sum()
    K, m = master.K, master.m
    while True:
        E = np.zeros((K, len(ix))); E[bl, np.arange(len(ix))] = 1.
        Hm = np.vstack((block_images(master, ix), E))
        N = null_space(Hm, rcond=1e-11)
        if N.shape[1] == 0:
            break
        h = N[:, 0]
        if not np.any(h > 1e-12):
            h = -h
        pos = h > 1e-12
        theta = np.min(z[pos]/h[pos])
        z -= theta*h
        keep = z > 1e-10
        ix, z, bl = ix[keep], z[keep], bl[keep]
        for k in np.unique(bl):
            z[bl == k] /= z[bl == k].sum()
    return ix, z


def geometric_direction(master, res, A, b, c, q, gamma, info):
    """Affine minimum-norm point of the block-sum affine hull (Dec 1 guards)."""
    def reject(name):
        info['guards'][name] = info['guards'].get(name, 0)+1
        return None
    try:
        ix, z = block_compress(master, res['w'])
        bl = master.block[ix]
        info['last_compressed_support'] = len(ix)
        y = np.zeros(A.shape[1])
        for j, wj in zip(ix, z):
            y[master.blocks[master.block[j]]] += wj*master.vert[j]
        if not (np.all(np.isfinite(z)) and np.all(np.isfinite(y))):
            return reject('nonfinite_compressed_support')
        mass = max(abs(z[bl == k].sum()-1.) for k in np.unique(bl))
        if mass > GUARDS['weight_sum'] or max(0., -z.min()) > GUARDS['negative_weight']:
            return reject('compressed_weights_invalid')
        if len(np.unique(bl)) != master.K:
            return reject('block_without_support')
        if (np.max(abs(A@y-b))/(1+np.max(abs(b))) > GUARDS['compressed_equality'] or
                abs(c@y-gamma)/(1+abs(gamma)) > GUARDS['compressed_objective']):
            return reject('compressed_point_not_preserved')
        E = np.zeros((master.K, len(ix))); E[bl, np.arange(len(ix))] = 1.
        F = np.vstack((block_images(master, ix), E))
        scale = np.maximum(1., np.max(np.abs(F), axis=1))
        sv = np.linalg.svd(F/scale[:, None], compute_uv=False)
        if len(ix) > F.shape[0] or sv[-1] <= GUARDS['rank_relative']*sv[0]:
            return reject('numerical_affine_rank_loss')
        Mfull = np.vstack((A, c))
        # anchor: first support column of each block; p0 = sum_k Mbar_k s_k0 - q.
        # Differences are formed in x-space before applying Mbar (Dec 1 arithmetic).
        anchors, diffs = {}, []
        x0 = np.zeros(A.shape[1])
        for j in ix:
            k = master.block[j]
            if k not in anchors:
                anchors[k] = j
                x0[master.blocks[k]] = master.vert[j]
        p0 = Mfull@x0-q
        for k in sorted(anchors):
            J = master.blocks[k]
            others = [j for j in ix if master.block[j] == k and j != anchors[k]]
            if others:
                Sk = np.column_stack([master.vert[j] for j in others])
                diffs.append(Mfull[:, J[0]:J[-1]+1]@(Sk-master.vert[anchors[k]][:, None]))
        if diffs:
            Hd = np.hstack(diffs)
            coeff = np.linalg.lstsq(Hd, -p0, rcond=GUARDS['lstsq_rcond'])[0]
            v = p0+Hd@coeff
        else:
            Hd = np.empty((len(q), 0)); v = p0.copy()
        if not np.all(np.isfinite(v)):
            return reject('nonfinite_affine_direction')
        normv = float(np.linalg.norm(v))
        P = p0[:, None]+Hd if Hd.shape[1] else p0[:, None]
        colscale = float(max(np.linalg.norm(p0), np.max(np.linalg.norm(P, axis=0))))
        orth = float(np.max(np.abs(Hd.T@v))) if Hd.shape[1] else 0.
        if orth > GUARDS['orthogonality']*(1+float(np.linalg.norm(Hd, 'fro')))*(1+normv):
            return reject('affine_orthogonality_failure')
        if normv <= GUARDS['zero_direction']*(1+colscale):
            return reject('near_zero_affine_direction')
        if v[-1] >= -GUARDS['orientation']*(1+normv):
            return reject('invalid_affine_orientation')
        return v
    except (np.linalg.LinAlgError, ValueError, FloatingPointError):
        return reject('support_or_projection_exception')


def reuse_direction(master, res, A, b, c, q, gamma, info):
    """Master-dual reuse at a full positive basis (m+K structural basic columns)."""
    status, bv = master.h.getBasicVariables()
    if status != H.HighsStatus.kOk:
        return None, 'basis_query_failed'
    bv = np.asarray(bv, dtype=np.int64)
    if not master.h.getBasis().valid:
        return None, 'invalid_basis'
    if np.any(bv < 0):
        return None, 'basic_row_variables'
    if len(bv) != master.rows:
        return None, 'not_full_structural_basis'
    w = res['w']
    nonbasic = np.ones(len(w), bool); nonbasic[bv] = False
    if not np.all(w[bv] > SUPPORT_THRESHOLD):
        return None, 'nonpositive_or_small_basic_weight'
    if np.any(w[nonbasic] != 0.):
        return None, 'nonzero_nonbasic_weight'
    pi, alpha = res['pi'], res['alpha']
    if not (np.all(np.isfinite(pi)) and np.all(np.isfinite(alpha))):
        return None, 'nonfinite_master_dual'
    L = master.lifted[:, bv]; bl = master.block[bv]
    active = L[:-1].T@pi+alpha[bl]-L[-1]
    scale = 1.+abs(L[-1])+abs(L[:-1]).T@abs(pi)+abs(alpha[bl])
    if np.max(abs(active)/scale) > ACTIVE_DUAL_TOLERANCE:
        return None, 'master_dual_consistency'
    if abs(pi@b+alpha.sum()-gamma)/(1.+abs(gamma)) > ACTIVE_DUAL_TOLERANCE:
        return None, 'master_dual_gap'
    x = res['x']
    if (np.max(abs(A@x-b))/(1.+np.max(abs(b))) > GUARDS['compressed_equality'] or
            abs(c@x-gamma)/(1.+abs(gamma)) > GUARDS['compressed_objective']):
        return None, 'master_point_consistency'
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        t = (gamma-q[-1])/(1.+float(pi@pi))
        v = t*np.r_[-pi, 1.]
    if not np.all(np.isfinite(v)):
        return None, 'nonfinite_reused_direction'
    norm = float(np.linalg.norm(v))
    diffs = []
    for k in np.unique(bl):
        Lk = L[:, bl == k]
        if Lk.shape[1] > 1:
            diffs.append(Lk[:, 1:]-Lk[:, [0]])
    if diffs:
        Dm = np.hstack(diffs)
        orth = float(np.max(abs(Dm.T@v)))
        if orth > GUARDS['orthogonality']*(1.+float(np.linalg.norm(Dm, 'fro')))*(1.+norm):
            return None, 'reused_affine_orthogonality_failure'
    scale = float(np.max(np.linalg.norm(L-q[:, None], axis=0)))
    if norm <= GUARDS['zero_direction']*(1.+scale):
        return None, 'near_zero_reused_direction'
    if t >= -GUARDS['orientation']*(1.+norm):
        return None, 'invalid_reused_orientation'
    return v, 'accepted'


# ---------------------------------------------------------------- driver
def box_vertex(d, l, u, minimize=False):
    return B.box_vertex(d, l, u, minimize)


def solve(data, K=1, pricing='geometric', reuse=True, maxiter=1000000, blocks=None, init_items=None, phase1='highs'):
    """pricing='geometric': Block LP-Feasible;  pricing='dual': dual-guided block baseline."""
    if pricing not in ('geometric', 'dual', 'hybrid', 'hybrid_all', 'stall'):
        raise ValueError(pricing)
    A, b, c, l, u = data
    m, n = A.shape
    if blocks is None:
        blocks = make_blocks(n, K)
    K = len(blocks)
    st = {'K': K, 'pricing': pricing, 'reuse': reuse, 'outer_iterations': 0, 'safeguard_calls': 0,
          'geometric_steps': 0, 'geometric_differs_from_dual': 0, 'geometric_differs_material': 0, 'geometric_additions': 0,
          'dual_additions': 0, 'block_columns_added': 0, 'geometric_rejections': 0,
          'reuse_hits': 0, 'reuse_fallbacks': 0, 'reuse_fallback_reasons': {}, 'guards': {},
          'zero_gain_additions': 0, 'certificate': None, 'gamma_trace': [],
          'hybrid_geo_calls': 0, 'hybrid_geo_columns': 0, 'hybrid_identical': 0, 'stalled_steps': 0}
    t0 = time.perf_counter()
    if init_items is not None:            # caller supplies a feasible initial pool (no Phase I)
        st['phase_i_s'] = 0.
        master = BlockMaster(A, b, c, blocks)
        st['_master'] = master
        master.add(init_items)
    elif phase1 == 'self':                # Phase I solved by the same method (LP-feasible from a box vertex)
        master = phase_one_self(data, blocks, pricing, st)
        st['phase_i_s'] = time.perf_counter()-t0
        st['_master'] = master
    else:
        phase = B.lp(np.r_[np.zeros(n), np.ones(2*m)], np.hstack((A, np.eye(m), -np.eye(m))),
                     b, list(zip(l, u))+[(0, None)]*(2*m))
        st['phase_i_s'] = time.perf_counter()-t0
        if phase.fun > 1e-8*(1+np.linalg.norm(b, 1)):
            raise RuntimeError('positive Phase I residual (infeasible)')
        x0 = phase.x[:n]
        if (np.max(abs(A@x0-b))/(1+np.max(abs(b))) > 1e-7 or max(0., np.max(l-x0), np.max(x0-u)) > 1e-7):
            raise RuntimeError('Phase I point feasibility failure')
        master = BlockMaster(A, b, c, blocks)
        st['_master'] = master
        st['_x'] = x0
        for k, J in enumerate(blocks):
            V, _ = B.decompose(x0[J], l[J], u[J])
            master.add([(k, V[:, j]) for j in range(V.shape[1])])
    if OPT['init_vc']:
        vc = box_vertex(c, l, u)
        master.add([(k, vc[J].copy()) for k, J in enumerate(blocks)])
    st['initial_pool'] = master.size
    st.update(extra_columns=0, pruned_columns=0, prunes=0)
    U = float(c@box_vertex(c, l, u))+1.
    q = np.r_[b, U]
    M = np.vstack((A, c))
    res = master.solve(); gamma = res['gamma']; st['_x'] = res['x']
    stalled = False

    def new_items(xv, only=None, d=None, alpha=None):
        out = [(k, xv[J].copy()) for k, J in enumerate(blocks)
               if (only is None or k in only) and not master.contains(k, xv[J])]
        if OPT['extra_flips'] and d is not None:
            ks = range(K) if only is None else only
            for k in ks:
                J = blocks[k]
                dk = d[J]
                order = np.argsort(np.abs(dk))
                for j in order[:OPT['extra_flips']]:
                    if dk[j] == 0:
                        continue
                    v = xv[J].copy(); v[j] = l[J][j] if v[j] == u[J][j] else u[J][j]
                    if alpha is not None and float(dk@v)-alpha[k] <= 0:
                        continue
                    if not master.contains(k, v):
                        out.append((k, v)); st['extra_columns'] += 1
        return out

    def maybe_prune(it, gained):
        nonlocal res, gamma
        if OPT['prune_after'] and gained and st['prunes'] < OPT['prune_budget'] and it % OPT['prune_after'] == 0:
            nd = master.prune(OPT['prune_after'])
            st['pruned_columns'] += nd; st['prunes'] += 1
            if nd:   # re-solve so that res indexes the reduced pool (warm start, basis kept)
                res = master.solve(); gamma = max(gamma, res['gamma']); st['_x'] = res['x']

    for it in range(1, maxiter+1):
        B.check_deadline()
        st['outer_iterations'] = it
        oldgamma = gamma
        if pricing in ('hybrid', 'hybrid_all', 'stall'):
            # Hybrid rule: the dual-pricing columns are always added (so never fewer improving columns
            # than dual pricing).  Where the master is degenerate (no nondegenerate full basis) and,
            # for 'stall', only after a non-improving step, the geometric vertex is added as well.
            pi, alpha = res['pi'], res['alpha']
            d = c-A.T@pi
            xt = box_vertex(d, l, u)
            upper = float(pi@b+d@xt)
            tol = GUARDS['objective_stopping']*(1+abs(gamma))
            if not np.isfinite(upper) or upper < gamma-tol:
                raise RuntimeError('inconsistent dual upper bound')
            if upper-gamma <= tol:
                st.update(certificate='dual', upper_bound=upper)
                return res['x'], st
            rho = np.array([float(d[J]@xt[J])-alpha[k] for k, J in enumerate(blocks)])
            items = new_items(xt, only=set(np.flatnonzero(rho > 0).tolist()))
            want_geo = pricing != 'stall' or stalled
            if want_geo:
                v, why = reuse_direction(master, res, A, b, c, q, gamma, st)
                if v is not None:
                    st['hybrid_identical'] += 1     # Proposition 2: geometric = dual, nothing to add
                else:
                    st['hybrid_geo_calls'] += 1; st['geometric_steps'] += 1
                    v = geometric_direction(master, res, A, b, c, q, gamma, st)
                    if v is None:
                        st['geometric_rejections'] += 1
                    else:
                        cand = box_vertex(M.T@v, l, u, minimize=True)
                        have = {(k, it_v.tobytes()) for k, it_v in items}
                        for k, J in enumerate(blocks):
                            if np.array_equal(cand[J], xt[J]):
                                continue
                            if pricing == 'hybrid' and float(d[J]@cand[J])-alpha[k] <= 0:
                                continue
                            if (k, cand[J].tobytes()) in have or master.contains(k, cand[J]):
                                continue
                            items.append((k, cand[J].copy())); st['hybrid_geo_columns'] += 1
            if not items:
                raise RuntimeError('dual repeated column')
            st['block_columns_added'] += master.add(items)
            st['dual_additions'] += 1
            res = master.solve(); gamma = res['gamma']; st['_x'] = res['x']
            gain = gamma-oldgamma
            stalled = gain <= GUARDS['strict_improvement']*(1+abs(gamma))
            st['zero_gain_additions'] += int(stalled); st['stalled_steps'] += int(stalled)
            if gain < -1e-8*(1+abs(oldgamma)):
                raise RuntimeError('material objective decrease')
            maybe_prune(it, not stalled)
            if it % 10 == 0:
                st['gamma_trace'].append((it, time.perf_counter()-t0, master.size, gamma))
            continue
        cand = None
        if pricing == 'geometric':
            st['geometric_steps'] += 1
            v = None
            if reuse:
                v, why = reuse_direction(master, res, A, b, c, q, gamma, st)
                if v is not None:
                    st['reuse_hits'] += 1
                else:
                    st['reuse_fallbacks'] += 1
                    st['reuse_fallback_reasons'][why] = st['reuse_fallback_reasons'].get(why, 0)+1
            if v is None:
                v = geometric_direction(master, res, A, b, c, q, gamma, st)
            if v is None:
                st['geometric_rejections'] += 1
            else:
                pi_a = -v[:-1]/v[-1]
                d = c-A.T@pi_a
                upper = float(pi_a@b+d@box_vertex(d, l, u))
                cand = box_vertex(M.T@v, l, u, minimize=True)
                dm = c-A.T@res['pi']
                dcand = box_vertex(dm, l, u)
                if not np.array_equal(cand, dcand):
                    st['geometric_differs_from_dual'] += 1
                    # differences only at (near-)zero master reduced costs are ties
                    material = np.abs(dm) > 1e-9*(1+np.max(np.abs(dm)))
                    if not np.array_equal(cand[material], dcand[material]):
                        st['geometric_differs_material'] += 1
                tol = GUARDS['objective_stopping']*(1+abs(gamma))
                if not np.isfinite(upper) or upper < gamma-tol:
                    st['guards']['inconsistent_geometric_upper_bound'] = st['guards'].get('inconsistent_geometric_upper_bound', 0)+1
                    st['geometric_rejections'] += 1
                    cand = None
                elif upper-gamma <= tol:
                    st.update(certificate='geometric', upper_bound=upper)
                    return res['x'], st
            if cand is not None:
                items = new_items(cand, d=d, alpha=res['alpha'] if np.array_equal(cand, dcand) else None)
                if items:
                    st['block_columns_added'] += master.add(items)
                    st['geometric_additions'] += 1
                    res = master.solve(); gamma = res['gamma']; st['_x'] = res['x']
                    gain = gamma-oldgamma
                    st['zero_gain_additions'] += int(gain <= GUARDS['strict_improvement']*(1+abs(gamma)))
                    if gain < -1e-8*(1+abs(oldgamma)):
                        raise RuntimeError('material objective decrease')
                    if gain > GUARDS['strict_improvement']*(1+abs(gamma)):
                        maybe_prune(it, True)
                        if it % 10 == 0:
                            st['gamma_trace'].append((it, time.perf_counter()-t0, master.size, gamma))
                        continue
        # ---- Algorithm 2: full-pool dual safeguard
        st['safeguard_calls'] += 1
        while True:
            B.check_deadline()
            pi, alpha = res['pi'], res['alpha']
            d = c-A.T@pi
            xt = box_vertex(d, l, u)
            upper = float(pi@b+d@xt)
            tol = GUARDS['objective_stopping']*(1+abs(gamma))
            if not np.isfinite(upper) or upper < gamma-tol:
                raise RuntimeError('inconsistent dual upper bound')
            if upper-gamma <= tol:
                st.update(certificate='dual', upper_bound=upper)
                return res['x'], st
            rho = np.array([float(d[J]@xt[J])-alpha[k] for k, J in enumerate(blocks)])
            items = new_items(xt, only=set(np.flatnonzero(rho > 0).tolist()), d=d, alpha=alpha)
            if not items:
                raise RuntimeError('dual repeated column')
            st['block_columns_added'] += master.add(items)
            st['dual_additions'] += 1
            before = gamma
            res = master.solve(); gamma = res['gamma']; st['_x'] = res['x']
            gain = gamma-before
            st['zero_gain_additions'] += int(gain <= GUARDS['strict_improvement']*(1+abs(gamma)))
            if gain < -1e-8*(1+abs(before)):
                raise RuntimeError('material objective decrease')
            if gamma > oldgamma+GUARDS['strict_improvement']*(1+abs(gamma)):
                maybe_prune(it, True)
                break
        if it % 10 == 0:
            st['gamma_trace'].append((it, time.perf_counter()-t0, master.size, gamma))
    raise RuntimeError('outer iteration limit')


def run(data, K=1, pricing='geometric', reuse=True, limit=300., **kw):
    """One timed observation (initialization included). No filesystem writes."""
    old = B.DEADLINE
    A, b, c, l, u = data
    t0, c0 = time.perf_counter(), time.process_time()
    B.DEADLINE = t0+limit
    status, error, x, st = 'completed', '', None, None
    try:
        x, st = solve(data, K, pricing, reuse, **kw)
    except Exception as exc:
        error = f'{type(exc).__name__}: {exc}'
        status = ('time_limit' if isinstance(exc, TimeoutError) or time.perf_counter() >= B.DEADLINE
                  else 'numerical_failure')
        tb = exc.__traceback__
        while tb is not None:            # recover the solver state from solve()'s frame
            if tb.tb_frame.f_code is solve.__code__ and st is None:   # outermost solve() (not a nested Phase I)
                st = tb.tb_frame.f_locals.get('st')
            tb = tb.tb_next
        x = st.get('_x') if st else None
    finally:
        wall, cpu = time.perf_counter()-t0, time.process_time()-c0
        B.DEADLINE = old
    out = {'status': status, 'error': error, 'wall_s': wall, 'cpu_s': cpu, 'x': x}
    if st:
        master = st.pop('_master', None); st.pop('_x', None)
        out.update(st)
        if master is not None:
            out.update(pool_size=master.size, master_solves=master.solves,
                       master_wall_s=master.solve_wall, master_simplex_iterations=master.simplex_iterations,
                       max_support=master.max_support)
            try:
                w = np.asarray(master.h.getSolution().col_value)
                out['final_support'] = int(np.sum(w > SUPPORT_THRESHOLD))
            except Exception:
                out['final_support'] = None
    return out
