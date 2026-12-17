# Damped V-cycle experiments, 2026-12-16

REPORT.md contains the comparison. summary.json gives repeated-run medians;
runs.csv contains the focused experiment, while individual run JSON files
also retain completed additional spatial tests with larger sweep counts.
Each run has its command, executable hash, result CSV, residual history, and
stderr log. agreement.json records full-probability-vector comparisons.
validation_checks.json and ctest.log record numerical-update and regression
checks. build_provenance.json records the repository and Numerics revisions.

The primary question is damped V(2,2), meaning two forward sweeps before and
two reverse sweeps after coarse correction at every nonbottom level. The
weights are 0.8, 0.6, and 0.5, compared with undamped V(1,1), V(2,2), and the
paper's W-cycle defaults. All solves target residual_l1_bound < 1e-9. Solve
time excludes setup and export. Repeated timings use three sequential runs
with method order alternated. No historical runtime is used as a baseline.
These are individual implicit linear solves, not full transient integrations.

Run the experiment in a fresh output directory using the commands in
rdme/cpp/README.md. The benchmark exports selected full probability vectors
for the numerical-agreement checks; their measured differences are preserved
here in agreement.json. The residual curves and gnuplot source are included,
so the figure can be rebuilt from this directory with

    gnuplot convergence.gnuplot

Commands in the raw records retain their original absolute paths as part of
the experimental provenance. The paper and its arXiv package are unchanged.

The Release build used the bundled Numerics source under MarkovKit's
ext/numerics at the revision recorded in build_provenance.json. Both the
original and modified drivers were linked against the same freshly built
static library. The adjacent, newer Numerics checkout has changed its API.
