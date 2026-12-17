# Bottom CME Solve and Numerical Stability

The bottom solver is numerically sound in the parameter range tested for the
paper. The difficult 1,024-voxel benchmark has a bottom equation with only
three unknowns and condition number about 7.90. Bottom-solve instability
does not explain the observed V/W convergence difference.

## Bottom equation and factorization

The current driver has one species and reactions that change total
population by one. Higher reaction orders change the rates, but still
produce transitions only between neighboring counts. After all voxels are
combined, diffusion vanishes and the retained CME is tridiagonal, with
counts 0 through the population cap.

At each visit the code solves the shifted correction equation
A_sigma e = b_c, where A_sigma = sigma I - A and sigma is positive.
The right-hand side is a restricted residual and may have either sign.
The setup computes a tridiagonal LU factorization without pivoting, also
called the Thomas algorithm. Each solve uses forward and back substitution.
The factors are reused while the equation is unchanged, and extended when
the population cap grows. This is a direct linear solve up to floating-point
error; it is not an exact continuous-time integration of the CME.
Damping and smoothing counts do not modify the direct bottom solve.

## Stability of the shifted matrix

The generator has nonnegative off-diagonal entries and nonpositive column
sums. In exact arithmetic, the shifted matrix has positive diagonal and
nonpositive off-diagonal entries, with

    diagonal - sum(abs(off-diagonal column entries)) = sigma + escape rate > 0.

It is therefore strictly diagonally dominant by columns and a nonsingular
M-matrix. These are matrix classes for which tridiagonal Gaussian
elimination has componentwise backward-stability results. Positive pivots
and elimination multipliers smaller than one follow directly for this
birth-death structure. Small backward error does not guarantee small
forward error if the matrix is poorly conditioned.

For the cap-two linear benchmark at shift 0.5, the bottom matrix is

    [ 2.5  -1.0   0.0 ]
    [-2.0   3.5  -2.0 ]
    [ 0.0  -2.0   4.5 ]

Its pivots are 2.5, 2.7, and 3.0185185185, and its 1-norm condition number
is 7.8957055215. The size and conditioning of this equation are independent
of the number of fine voxels.

## Numerical checks

A scan evaluated 1,008 solves over linear, default Schlogl, rare-switching,
zero-reaction, and pure-death models. It varied population caps from zero
to 512, shifts from 0.5 to 1e-14, reaction-rate scales of 1 and 1e6, and
nonnegative and signed right-hand sides.

In the 135 representative solves with the three paper models, caps
0/2/40/80/112, shifts 0.5/0.2/0.05, and unscaled rates:

- Every solve agreed with LAPACK DGTSV, which permits partial pivoting.
- All pivots were positive; the minimum was 0.05138.
- The largest elimination multiplier magnitude was 0.97561.
- The largest double-precision componentwise backward error was 1.99e-16.

Independent 100-digit decimal calculations checked 108 representative
solves and 24 stress cases. In the representative set, the largest
relative forward error against the stored matrix was 1.81e-15, and the
largest componentwise backward error was 1.60e-16. The condition number
never exceeded 2.80e4 in that set.

A separate regression test checks 24 incremental population-cap expansions
against fresh factorizations. The factors and returned solutions were
bitwise identical. The test also checks backward Euler mass and positivity
for nonnegative probability right-hand sides.

## Stress tests

The method is not unconditionally accurate for arbitrarily small shifts
or arbitrarily large rates in double precision. Some stress tests lose
accuracy or overflow. Nine of the 1,008 scanned solves had nonfinite
solutions; these are outside the representative parameter set.

For example, the linear model with cap 512, rates scaled by 1e6, and shift
1e-10 loses the shift when it is added to the much larger diagonal rates.
The stored matrix is then effectively the almost-singular zero-shift
absorbing generator. Both Thomas and pivoted DGTSV overflow. A 100-digit
solve retaining the intended shift gives probability mass approximately
one for the backward Euler right-hand side, whereas the stored rounded
matrix has an enormous inverse. Pivoting alone cannot restore information
already lost during assembly. Other extreme cases also suffer forward
error amplification from poor conditioning or underflow in very small
tail probabilities, despite small backward errors in representable entries.

These results support the existing bottom solver for the reported problems,
with a genuine limitation near the zero-shift regime at extreme rate scales.
The production solver was not changed by this investigation.

## Reproduction and references

The permanent regression test is rdme/cpp/test_bottom_cme.cpp, registered as
bottom_cme_stability with CTest. Without arguments it checks representative
solves and factor reuse. Giving it an output directory runs the full stress
scan, saving summary.csv and the individual coefficient/solution vectors.

The complete scan vectors are archived in case_vectors.tar.gz. Running
high_precision.py from this directory reproduces high_precision.json using
Python's decimal arithmetic at 100-digit precision. The archive is read
without extracting files. The library and build settings are the same as
those used for the damping experiments and cycle audit.

- N. J. Higham, Bounding the Error in Gaussian Elimination for Tridiagonal
  Systems, SIAM Journal on Matrix Analysis and Applications 11 (1990), 521-530.
  https://eprints.maths.manchester.ac.uk/354/
- LAPACK DGTSV documentation, Gaussian elimination with partial pivoting.
  https://netlib.org/lapack/explore-html/d6/ddb/group__gtsv_ga6b06a11b8e2dced10bc9cd3c20a09484.html
