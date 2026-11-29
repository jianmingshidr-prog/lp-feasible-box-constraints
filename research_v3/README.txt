EXACT MATHEMATICAL EXAMPLES AND CHECKS

Run: python3 verify_theory_candidates.py
Dependency: Python standard library only (fractions.Fraction).

These exact checks support the paper's representation-dependence analysis.
They verify the nonsymmetric-row-transformation metric T^-1 T^-T, the
fixed three-variable LP with dual-bound gap |K-1|, a positive definite
metric construction, reduced-cost invariance under equivalent rows and
objective shifts, full-support agreement, and an intrinsic-pricing failure
family with gap (2M-1)/3. Further checks verify the sharp conditioned
multiplier construction for four rational condition numbers and the
all-vertex reduced-cost metric, including coincidence and separation from
the identity metric used here. All assertions use exact rational arithmetic.

The checks verify examples and algebraic constructions, not general proofs.
The proofs are in the manuscript. The original affine pricing is inherited
from Fujishige, Liu and Zhang; positive definite metric/projection facts and
column generation are established tools. Intrinsic invariance is for a fixed
support in exact arithmetic and is not a guarantee about floating-point
solver trajectories or computational performance.

The conditioned bound applies the classical Wielandt inequality; it is not
a new general matrix inequality. Quadratic reduced-cost norm selection is
also established prior work (Su et al., 2026). The distinct metrics can
coincide. The verification report states the scope of the separate Codex
algebraic review and does not represent it as human peer review.
