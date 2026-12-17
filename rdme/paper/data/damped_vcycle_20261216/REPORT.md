# Damped Gauss-Seidel and V-cycle smoothing

The fixed hierarchy, FSP, generator, initial distribution, and error-bound tolerance are identical within each problem. The sweep count nu means nu forward sweeps before and nu reverse sweeps after coarse correction on every nonbottom level. Omega multiplies each point or block update; omega=1 is the original method. All runs are sequential with numerical-library thread limits set to one.

The primary comparison uses undamped V(1,1), undamped V(2,2), and damped V(2,2) with omega=0.8,0.6,0.5. Additional completed spatial runs with larger sweep counts are retained in the complete screening table. Each screened run is limited to 1,000 cycles and 180 seconds including setup. The W baselines use nu=2 for point smoothing and nu=1 for population-block ILU, with omega=1. Selected settings have three repetitions in alternating order. Failed or timed-out solves are retained. Solve time excludes setup and vector export.

| Problem | Cycle | nu | omega | Cycles | Solve time (s) | Setup + solve (s) | V/W solve ratio | Status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| spatial_1024_point | W | 2 | 1 | 111 | 6.499 | 21 | 1 | converged (3 repeats) |
| spatial_1024_point | V | 2 | 1 | 1000 | 41.84 | 56.26 | -- | not converged |
| spatial_1024_point | V | 2 | 0.8 | 1000 | 47.79 | 62.09 | -- | not converged |
| schlogl_4_cap40_point | W | 2 | 1 | 56 | 0.5097 | 0.5387 | 1 | converged (3 repeats) |
| schlogl_4_cap40_point | V | 2 | 1 | 65 | 0.5899 | 0.6173 | 1.157 | converged (3 repeats) |
| schlogl_4_cap40_point | V | 2 | 0.8 | 90 | 0.905 | 0.9341 | 1.776 | converged (3 repeats) |
| schlogl_4_cap40_block | W | 1 | 1 | 40 | 0.315 | 0.347 | 1 | converged (3 repeats) |
| schlogl_4_cap40_block | V | 2 | 1 | 22 | 0.2867 | 0.3181 | 0.9102 | converged (3 repeats) |
| schlogl_4_cap40_block | V | 2 | 0.8 | 28 | 0.366 | 0.3974 | 1.162 | converged (3 repeats) |

All converged methods were checked using the independently recomputed fine residual bound below 1e-9. The full vectors from selected V settings agree with W within the sum of their residual bounds; see agreement.json.

These are single backward-Euler linear solves, not complete transient integrations. Historical paper timings are not used as the runtime baseline. Larger populations, longer time integrations, other damping weights, and other smoothers are outside this experiment.

## Complete screening results

| Problem | nu | omega | Cycles | Final residual bound | Solve time (s) | Converged |
|---|---:|---:|---:|---:|---:|---|
| schlogl_4_cap40_block | 1 | 1 | 41 | 7.10332007574e-10 | 0.320203125 | True |
| schlogl_4_cap40_block | 2 | 1 | 22 | 7.66185608042e-10 | 0.287656667 | True |
| schlogl_4_cap40_block | 2 | 0.8 | 28 | 6.40668733998e-10 | 0.366708416 | True |
| schlogl_4_cap40_block | 2 | 0.6 | 38 | 6.43690272835e-10 | 0.493337417 | True |
| schlogl_4_cap40_block | 2 | 0.5 | 46 | 6.83138774264e-10 | 0.599957125 | True |
| schlogl_4_cap40_point | 1 | 1 | 121 | 8.83676859693e-10 | 0.70832375 | True |
| schlogl_4_cap40_point | 2 | 1 | 65 | 8.19141831685e-10 | 0.589481584 | True |
| schlogl_4_cap40_point | 2 | 0.8 | 90 | 9.14649012276e-10 | 0.908069041 | True |
| schlogl_4_cap40_point | 2 | 0.6 | 134 | 9.4989361025e-10 | 1.34611875 | True |
| schlogl_4_cap40_point | 2 | 0.5 | 171 | 9.14305452228e-10 | 1.719802 | True |
| spatial_1024_point | 1 | 1 | 1000 | 0.017026249781 | 25.486669667 | False |
| spatial_1024_point | 1 | 0.6 | 1000 | 0.0885098667574 | 29.174941292 | False |
| spatial_1024_point | 2 | 1 | 1000 | 0.00335624000051 | 41.83854125 | False |
| spatial_1024_point | 2 | 0.8 | 1000 | 0.00695724865838 | 47.791824042 | False |
| spatial_1024_point | 2 | 0.6 | 1000 | 0.0158780462547 | 47.580789083 | False |
| spatial_1024_point | 2 | 0.5 | 1000 | 0.0281506487318 | 48.219338375 | False |
| spatial_1024_point | 8 | 1 | 1000 | 4.33180843145e-07 | 134.429532584 | False |
| spatial_1024_point | 8 | 0.6 | 1000 | 0.000112322318587 | 160.324285875 | False |
