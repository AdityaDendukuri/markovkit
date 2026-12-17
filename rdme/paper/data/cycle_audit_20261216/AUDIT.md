# Multigrid Cycle and Damping Validation

The audited V/W cycles and point/block damping agree with an independent
reference implementation. No production solver change was required.

## Cycle equivalence

The reference constructs dense coarse matrices from R A_sigma P, applies
dense point Gauss-Seidel or an independently factored dense ILU(0) on
population blocks, and solves the bottom equation by Gaussian elimination
with partial pivoting. It uses separate vectors and residual calculations
rather than the production cycle or smoothing routines. The input is a
nonzero signed right-hand side and a nonzero initial iterate.

There are 216 parameter combinations: linear/nonlinear reactions, point/
block smoothing, two/four/eight voxels, one/two/four pre- and post-sweeps,
weights 0.5/0.8/1, and V/W recursion. Each combination is checked through
three consecutive cycles, exercising reuse of the workspaces. All 648
cycle comparisons pass; the largest scaled component difference is
1.1213252548714081e-14. Every level is also checked for inherited damping,
sweep count, visit count, and equality of the assembled and Galerkin
coarse matrices. The reference shares the fine matrix and transfer arrays
with the production solver; it independently checks their use in the cycle.

A separate production check on the full 1,024-voxel hierarchy verifies RP=I
and equality of assembled coarse matrices with R A_sigma P across all ten
coarsening levels. The maximum RP discrepancy is 1.11e-16; the maximum
scaled coarse-matrix discrepancy is 1.29e-14. This check intentionally stops
after one cycle, returning the expected iteration-limit status.

W retains the approximation from its first coarse visit for its second
visit. Each visit recomputes the coarse residual. The bottom solve is exact,
so repeating that solve is omitted. V performs one recursive coarse visit.
Both apply the specified smoothing count before and after correction.

## Accuracy of the coarse solve

A linear model on 256 voxels has 33,153 retained states at population cap
two. The shift is 0.5 and every case uses two fine forward and two fine
reverse Gauss-Seidel sweeps, without damping. The initial distribution and
fine equation are unchanged. All cases target the same fine residual
bound of 1e-9.

| Coarse treatment | Fine cycles to tolerance |
|---|---:|
| Recursive V | 660 |
| Recursive W | 80 |
| Recursive V, with eight sweeps on coarse levels only | 341 |
| Exact solve of the first coarse equation | 41 |

The exact first coarse equation has 8,385 states. It uses the same coarse
matrix and transfers; only its solve is replaced by direct factorization.
This is a diagnostic of coarse-solve accuracy, not a runtime comparison
with a proposed replacement solver. Factorization setup is excluded from
the raw solve timing. The reduction from 660 to 41 fine cycles shows why
improving the coarse solution matters here. W achieves much of this
improvement by making additional recursive visits on smaller problems.

## Damping conventions

The production implementation damps each point update, immediately using
updated components in later rows. This is point under-relaxation (SOR),
with weights limited to (0,1]. Block damping multiplies the completed block
correction, not the intermediate triangular substitutions. Independent
reference updates and full-cycle comparisons verify these formulas.

As an additional check, a separate experimental driver damps each complete
Gauss-Seidel sweep instead. Its forward and reverse two-sweep updates agree
with a dense reference with maximum difference zero on the small test.
This alternative leaves the production solver unchanged. Its results are
single runs, using V(2,2) and the same 1e-9 residual criterion.

| Problem | Whole-sweep weight | Cycles | Outcome |
|---|---:|---:|---|
| Four-voxel Schlogl, cap 40 | 0.8 | 79 | converged |
| Four-voxel Schlogl, cap 40 | 0.5 | 123 | converged |
| 1,024-voxel linear model, cap 2 | 0.8 | 1,000 | residual bound 0.00553 |
| 1,024-voxel linear model, cap 2 | 0.5 | 1,000 | residual bound 0.01437 |

Undamped V(2,2) took 65 cycles on the same Schlogl problem, and the earlier
W baseline took 56. Whole-sweep damping therefore does not rescue these
cases either. The whole-sweep alternative is recorded as a source patch
and separate run files, without changing the production damping convention.

## Reproduction

The permanent regression test is rdme/cpp/test_multigrid_cycles.cpp, registered
as multigrid_cycle_reference with CTest. Running the test executable without
arguments performs the cycle-equivalence checks. An integer argument, such
as 256, runs the coarse-solve diagnostic and prints its CSV table.
The experiment uses the same Numerics library as the earlier damping
comparison. Raw diagnostic and alternative-damping results accompany this
report. The earlier benchmark records are under ../damped_vcycle_20261216.
