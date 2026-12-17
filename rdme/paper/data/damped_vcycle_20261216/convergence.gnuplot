set terminal pngcairo size 1500,480 font "Arial,12"
set output "convergence.png"
set datafile separator comma
set multiplot layout 1,3
set logscale y
set yrange [1e-10:*]
set xlabel "Solve time (s)"
set ylabel "Fine residual error bound"
set grid xtics ytics
set key top right font ",10"
set title "1,024-voxel linear model (point GS)" noenhanced
plot "spatial_1024_point_W_baseline_curve.csv" using 2:3 with lines lw 2 dt 1 lc rgb "#222222" title "W baseline: nu=2, omega=1", "spatial_1024_point_V_undamped_curve.csv" using 2:3 with lines lw 2 dt 2 lc rgb "#222222" title "V undamped: nu=2, omega=1", "spatial_1024_point_V_damped_curve.csv" using 2:3 with lines lw 2 dt 3 lc rgb "#222222" title "V damped: nu=2, omega=0.8", 1e-9 with lines dt 2 lc rgb "#777777" title "Tolerance"
set title "Schlogl, four voxels (point GS)" noenhanced
plot "schlogl_4_cap40_point_W_baseline_curve.csv" using 2:3 with lines lw 2 dt 1 lc rgb "#222222" title "W baseline: nu=2, omega=1", "schlogl_4_cap40_point_V_undamped_curve.csv" using 2:3 with lines lw 2 dt 2 lc rgb "#222222" title "V undamped: nu=2, omega=1", "schlogl_4_cap40_point_V_damped_curve.csv" using 2:3 with lines lw 2 dt 3 lc rgb "#222222" title "V damped: nu=2, omega=0.8", 1e-9 with lines dt 2 lc rgb "#777777" title "Tolerance"
set title "Schlogl, four voxels (block GS)" noenhanced
plot "schlogl_4_cap40_block_W_baseline_curve.csv" using 2:3 with lines lw 2 dt 1 lc rgb "#222222" title "W baseline: nu=1, omega=1", "schlogl_4_cap40_block_V_undamped_curve.csv" using 2:3 with lines lw 2 dt 2 lc rgb "#222222" title "V undamped: nu=2, omega=1", "schlogl_4_cap40_block_V_damped_curve.csv" using 2:3 with lines lw 2 dt 3 lc rgb "#222222" title "V damped: nu=2, omega=0.8", 1e-9 with lines dt 2 lc rgb "#777777" title "Tolerance"
unset multiplot
