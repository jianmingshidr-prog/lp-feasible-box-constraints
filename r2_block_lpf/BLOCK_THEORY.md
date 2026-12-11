# Block LP-Feasible: master, dual, bound, finite termination

Notation follows the revised paper. The LP is

  (LP)  max c'x  s.t.  Ax = b,  x in B = prod_j [l_j, u_j],

with A an m x n matrix, l < u finite, and the box oracle v(d) = argmax_{x in B} d'x. The tie rule is x_j = u_j if d_j > 0, else l_j, applied coordinatewise.

## 1. Block restricted master

Partition {1..n} into K nonempty blocks J_1..J_K (contiguous in the code). Write A_k = A[:, J_k], c_k = c[J_k] and B_k = prod_{j in J_k}[l_j,u_j], so that B = B_1 x ... x B_K and ext(B) = ext(B_1) x ... x ext(B_K).

A pool is a family of finite sets P_k ⊆ ext(B_k). The block restricted master is

  (RM_K)  max  sum_k sum_{v in P_k} (c_k'v) w_kv
          s.t. sum_k sum_{v in P_k} (A_k v) w_kv = b,
               sum_{v in P_k} w_kv = 1   (k = 1..K),   w >= 0.

**Facts.**
- (a) Every feasible w gives x = (sum_v w_kv v)_k in B with Ax = b and the same objective, so gamma(P) <= opt(LP).
- (b) With P_k = ext(B_k), (RM_K) is equivalent to (LP), because conv ext(B_k) = B_k and the product of convex hulls is the convex hull of the product.
- (c) K = 1 is the master of Algorithm 1 in the paper. K = n gives two columns (l_j and u_j) per coordinate, i.e. the LP itself in bounded-variable form.

**Initialization.** Phase I is unchanged. The nested-vertex decomposition of the paper is applied to x^0[J_k] in each block B_k, so block k receives at most |J_k|+1 columns with weights summing to 1. The initial master is feasible.

## 2. Dual and the box-dual bound

The dual of (RM_K) is

  min  b'pi + sum_k alpha_k   s.t.  (A_k v)'pi + alpha_k >= c_k'v   for all v in P_k, all k.

For any pi, put d = c - A'pi. The Lagrangian (box-dual) bound is

  U(pi) = b'pi + max_{x in B} d'x = b'pi + sum_k max_{v in B_k} d_k'v = b'pi + d'v(d).

U(pi) >= opt(LP), because c'x = b'pi + d'x <= U(pi) for every feasible x. **This is the same function as in the paper and is independent of K.**

At an optimal master dual (pi, alpha), strong duality for the finite LP (RM_K) gives gamma = b'pi + sum_k alpha_k. Hence

  U(pi) - gamma = sum_k rho_k,    rho_k := max_{v in B_k} d_k'v - alpha_k.      (*)

## 3. Dual safeguard and finite termination

**Algorithm 2 (block form).** With an optimal master dual, compute v(d) and the rho_k.
- If sum_k rho_k <= 0, return with the dual certificate.
- Otherwise append every block column v(d)[J_k] with rho_k > 0, re-solve, and stop when gamma exceeds the target.

**Lemma 1.** If U(pi) > gamma, then some rho_k > 0. Every block column with rho_k > 0 is absent from P_k.
*Proof.* The first claim follows from (*). For v in P_k, dual feasibility gives d_k'v <= alpha_k, while the oracle column satisfies d_k'v(d)[J_k] = alpha_k + rho_k > alpha_k. ∎

**Lemma 2.** If U(pi) <= gamma, then gamma = opt(LP), and the master solution x(P) is optimal for (LP).
*Proof.* opt <= U(pi) <= gamma <= opt. ∎

**Proposition (finite termination).** Assume exact restricted solves. Block Algorithm 1 (Section 4) together with block Algorithm 2 either detects infeasibility in Phase I or terminates at an optimum of (LP). After initialization it adds at most sum_k 2^{|J_k|} - |P_0| columns.
*Proof.*
- The pool never shrinks.
- Each pass of the outer loop either terminates with a certificate (Lemma 2 or Section 4), or adds at least one new block column. The geometric branch appends only absent columns; if it appends none, or gains nothing, the safeguard runs, and each safeguard iteration appends at least one absent column by Lemma 1.
- The safeguard's inner loop also adds one new column per iteration, so it is finite too.
- There are only sum_k 2^{|J_k|} block columns. ∎

The exponential bound shrinks with K, from 2^n at K = 1 to 2n at K = n. Like the paper's bound, it is a worst-case statement only.

## 4. Geometric step for blocks

Lift a block column as z_kv = (A_k v, c_k'v) in R^{m+1}, fix q = (b, U) with U = c'v(c) + 1 > opt, and let S_k ⊆ P_k be the (reduced) positive support. Then:

- **Support reduction.** The columns (A_k v, e_k) are reduced to a linearly independent set. This is a null-space step on [A_k V_k; block indicators] that preserves x and the objective; for K = 1 it is the paper's reduction.
- **Affine set.** Aff_S = sum_k aff{z_kv : v in S_k} is a Minkowski sum of block affine hulls; it contains every point reachable by changing weights within blocks.
- **Direction.** vhat = argmin{ ||z|| : z in Aff_S - q }. Anchor each block at one support column s_k0 and put
  - p0 = sum_k z_{k,s_k0} - q,
  - H = [ Mbar_k (v - s_k0) : v in S_k \ {s_k0}, all k ], with Mbar_k = [A_k; c_k'],
  - vhat = p0 + H a*, where a* = argmin ||p0 + Ha||.

  The Dec 1 guards apply unchanged: nonfinite values, weight sums, point preservation, scaled numerical rank of [A_k S_k; E], affine orthogonality, zero direction, and last-coordinate sign. For K = 1, all of this is the paper's calculation.

**Lemma 3 (sign and certificate).** Let lambda > 0 be the restricted optimal weights on S. Then:
- (i) 0 is not in Aff_S - q, so vhat != 0;
- (ii) t := vhat_{m+1} < 0;
- (iii) pi_a := -vhat_{1:m}/t makes d_a'v constant (= beta_k) on each S_k, and gamma = b'pi_a + sum_k beta_k;
- (iv) U(pi_a) - gamma = sum_k (max_{B_k} d_a,k'v - beta_k) >= 0, and xhat = v(-Mbar'vhat) = v(d_a);
- (v) U(pi_a) - gamma <= 0 certifies optimality.

*Proof.*
- (i) The paper's argument works blockwise. If sum a_kv z_kv = q with block sums 1, then (1-eps)lambda + eps a is feasible for (RM_K) for small eps > 0, with value (1-eps)gamma + eps U > gamma, which contradicts optimality.
- (ii) y = (b, gamma) = sum lambda_kv z_kv lies in Aff_S. Projection orthogonality gives vhat'(y - q) = ||vhat||^2 > 0, i.e. t(gamma - U) > 0, so t < 0 because gamma < U.
- (iii) vhat is orthogonal to every within-block difference z_kv - z_kv', and vhat'z = t(c_k'v - pi_a'A_k v). Hence d_a'v is constant on each S_k. Multiplying by lambda and summing gives gamma = b'pi_a + sum_k beta_k.
- (iv) The first identity follows from (iii). The equality xhat = v(d_a) holds because -Mbar'vhat = (-t) d_a with -t > 0.
- (v) follows from (iv) and U(pi_a) >= opt. ∎

**Lemma 4 (max-distance multiplier).** Let C_S^K = { pi : pi'A_k(v - v') = c_k'(v - v') for all v, v' in S_k, all k }. Then pi_a is the minimum-norm element of C_S^K, i.e. pi_a = (E_S')^+ d_S, where E_S = [A_k(v - s_k0)] and d_S = [c_k'(v - s_k0)].
*Proof.* For pi in C_S^K, Aff_S - q lies in the hyperplane zeta - pi'z = gamma - U, whose distance from 0 is |gamma - U| / sqrt(1 + ||pi||^2). Every hyperplane containing Aff_S - q is at distance at most ||vhat|| from 0, and the hyperplane through vhat orthogonal to vhat attains this, with normal proportional to (-pi_a, 1). So pi_a maximizes the distance, i.e. minimizes ||pi|| over C_S^K. ∎

## 5. When the geometric step coincides with dual pricing

**Proposition (dual reuse).** Suppose the master has an all-structural basis of m+K columns with all basic weights positive and all nonbasic weights zero. Then E_S is square (m within-block differences) and nonsingular, so C_S^K = {pi_master}. In exact arithmetic the geometric multiplier equals the master dual, and

  vhat = t(-pi, 1),  t = (gamma - U)/(1 + ||pi||^2).

The geometric candidate is then exactly the dual-pricing candidate v(c - A'pi).
*Proof.* The m+K basic columns (A_k v, e_k) are independent. Subtracting each block's anchor column eliminates the e_k parts and leaves m independent columns A_k(v - s_k0), so E_S' pi = d_S has the unique solution pi_master. The formula for vhat is the foot of the perpendicular from 0 to the hyperplane zeta - pi'z = gamma - U. ∎

**Consequence.** The geometric step can differ from dual pricing only when the restricted master is primal degenerate (positive support smaller than m+K) or the basis contains equality-row variables, i.e. when rank E_S < m. Then C_S^K is an affine set of positive dimension. The simplex dual is one of its points, chosen also to satisfy the inactive pool inequalities, while the geometric step takes its minimum-norm point. On nondegenerate random instances (FHYZ, dense) this is rare, which matches the Dec 1 n=500 runs (100% reuse). On structurally degenerate families it is not rare.

The implementation counts a geometric step as "differs from dual" when v(d_a) != v(d_master). It also counts differences only at coordinates with |d_master,j| > 1e-9(1 + ||d_master||_inf), so that floating-point ties at zero reduced cost are excluded.

## 6. Points I am not sure about (please check)

1. **Representation-dependence results.** I have not re-derived the paper's Section 3 results for K > 1 (reachability theorem, pool-span criterion, Wielandt bound). The algebra looks identical with E_S replaced by the block difference matrix above, but this is unverified.
2. **The minimum-residual (intrinsic) variant** for K > 1 is not implemented or analysed.
3. **Exact arithmetic.** Everything above assumes exact restricted solves, as in the paper. Numerically, "absent from the pool" relies on the master's dual feasibility tolerance (1e-9). A column with rho_k <= tol is never appended; if no new column remains, the code reports 'dual repeated column' as a numerical failure, exactly as in Dec 1.
4. **Choice of blocks.** Contiguous blocks of equal size are used. The theory holds for any partition, but the speed may depend on it. Variables are not reordered.
5. **Determinism of K = 1 vs Dec 1.** The Dec 1 implementation is itself not run-to-run deterministic on some inputs (HiGHS master path). K = 1 matches Dec 1 iteration-for-iteration wherever Dec 1 is deterministic (see blocklpf/k1_vs_dec1.json); elsewhere it lies within Dec 1's own run-to-run range.

## 7. Speed-up options (v2, blocklpf_v2/) and finite termination

The v2 study adds optional changes to v1. Each is compatible with the Section 3 argument as follows.

- **Extra columns per priced block (`extra_flips = j`).** For a block that is priced, the code also tries the oracle vertex with one of the j smallest-|d| coordinates flipped. Such a column is added only if it is new and has positive reduced cost under the same multiplier. Adding columns never decreases gamma, and the pricing column itself is still added. The pool still grows by at least one new column per pass, so the bound sum_k 2^{|J_k|} on the number of passes holds.
- **Initial pool with v(c) (`init_vc`).** This adds the K blocks of the box maximizer of c to P_0. It changes only the starting pool.
- **Bounded pruning (`prune_after = a`, `prune_budget = B`).** Columns that are nonbasic and had zero weight in the last a master solves are deleted. A pruning step happens only right after a strict increase of gamma, and at most B times in total. After the last prune the pool is never reduced again, so the finite-termination argument applies from that point. The increases of gamma before it are strict, so no cycle is possible across prunes. The value gamma does not change when nonbasic columns are deleted, because the current basis stays feasible and optimal.
- **Master simplex strategy (`strategy`).** This only changes how the restricted LP is solved. The theory assumes exact optimal solves either way.
- **Number of blocks.** Any partition is admissible (Section 6, point 4). K = m is used in the v2 candidate; the bound becomes sum_k 2^{|J_k|} with |J_k| ≈ n/m.

None of these changes affects the certificate: termination is still declared only when U(pi) − gamma ≤ tol for a multiplier pi (geometric or master dual), so the returned point is optimal to that tolerance.

## 8. v3 additions (11 Dec 2026): stall-triggered geometric columns and self Phase I

**Stall rule.** Each pass prices with the master duals (π, α): for every block with ρ_k = d_k'v(d)_{J_k} − α_k > 0 the dual vertex is added (exactly the dual-pricing step). If the previous pass did not increase γ (a degenerate step) and the master has no nondegenerate full basis, the affine minimum-norm direction v̂ (Section 3) is computed and, for each block whose geometric vertex differs from the dual vertex and has ρ_k > 0 under (π, α), the geometric vertex is added too. If the master has a nondegenerate full basis, Proposition 2 gives v̂ = t(−π, 1), so the geometric vertex equals the dual vertex and nothing is added.

*Finite termination.* The pass adds every column dual pricing adds (plus possibly more), and stops only on the dual certificate U(π) − γ ≤ tol. Each pass adds at least one column not in the pool (a block with ρ_k > 0 has v(d)_{J_k} ∉ pool since all pool columns have nonpositive reduced cost at an optimal master basis). Hence the column count argument of Theorem 1 applies unchanged (≤ Σ_k 2^{|J_k|} additions between prunings; prunings bounded).

*Cost.* The geometric least-squares solve is performed only after a non-improving pass, so on nondegenerate runs the rule costs the same as dual pricing.

**Self Phase I.** Phase I is the box LP  max −1'(s⁺+s⁻)  s.t. Ax + s⁺ − s⁻ = b, l ≤ x ≤ u, 0 ≤ s^± ≤ |b − Ax⁰|^±, with x⁰ = v(c). The point (x⁰, (b−Ax⁰)⁺, (b−Ax⁰)⁻) is a feasible vertex, so the same block method applies with one extra block for the slacks; it terminates finitely. If its certified optimum is < 0 the LP is infeasible. Otherwise the optimal slack-block vertex is s = 0, so the x-block columns of the Phase I pool with their weights form a feasible Phase II master; Phase II starts from that pool (plus the v(c) blocks).
