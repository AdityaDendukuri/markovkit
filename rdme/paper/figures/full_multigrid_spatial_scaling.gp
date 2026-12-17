# full_multigrid_spatial_scaling.pdf. Run from the rdme directory: gnuplot paper/figures/full_multigrid_spatial_scaling.gp
set terminal pdfcairo enhanced color font 'Times,10' size 6.8in,2.9in
set output 'paper/figures/full_multigrid_spatial_scaling.pdf'
set encoding utf8
set border 3 linewidth 0.7
set tics nomirror out scale 0.6
unset grid
set style line 1 lc rgb '#000000' lw 1.8 pt 7 ps 0.65 dt 1
set style line 2 lc rgb '#000000' lw 1.8 pt 5 ps 0.65 dt 2
set style line 3 lc rgb '#000000' lw 1.8 pt 9 ps 0.75 dt 3
set style line 4 lc rgb '#000000' lw 1.4 pt 11 ps 0.65 dt 4
set key font ',8' spacing 1.1 samplen 2
set xtics font ',9'
set ytics font ',9'
set xlabel offset 0,0.3
set ylabel offset 1,0
$d1mg << EOD
64 53 1 0.014505958
128 65 1 0.08055383299999999
256 80 1 0.47462020800000004
512 95 1 2.917118125
1024 111 1 20.007084417
EOD
$d1kcycle << EOD
64 40 1 0.010925334000000002
128 44 1 0.060358083
256 48 1 0.35773579099999997
512 51 1 2.255873001
1024 55 1 16.81916275
EOD
$d1ilu << EOD
64 235 1 0.014301709000000001
128 1000 0 0.23661912599999999
256 1000 0 1.084131959
512 1000 0 4.882890876
1024 1000 0 24.634841875
EOD
$d2mg << EOD
16 14 1 0.000205041
64 24 1 0.006367251
256 34 1 0.273634459
1024 46 1 15.725951208000001
EOD
$d2kcycle << EOD
16 14 1 0.000206583
64 24 1 0.006280582999999999
256 34 1 0.26895220799999997
1024 40 1 15.359984291
EOD
$d2ilu << EOD
16 19 1 0.00014800099999999998
64 43 1 0.00490896
256 110 1 0.26287499999999997
1024 394 1 18.626946749
EOD
$d3mg << EOD
8 10 1 5.4499999999999997e-05
64 17 1 0.005498251
512 27 1 1.9485551239999999
EOD
$d3kcycle << EOD
8 10 1 7.4209e-05
64 18 1 0.0056503330000000004
512 28 1 1.956106583
EOD
$d3ilu << EOD
8 12 1 4.7291999999999994e-05
64 23 1 0.004291292
512 57 1 1.6672556669999998
EOD
set multiplot layout 1,3 margins 0.08,0.98,0.22,0.86 spacing 0.10,0
set title '1D voxel grid'
set logscale xy
set xlabel 'Voxels'
set ylabel "Cycles or GMRES iterations"
set yrange [5:1800]
set xrange [45:1500]
set format y '%g'
set xtics (64,128,256,512,1024) rotate by -30
set key bottom right font ",9"
plot $d1mg u 1:2 w lp ls 1 t 'W-cycle',      $d1kcycle u 1:2 w lp ls 3 t 'K-cycle',      $d1ilu u 1:($3==1?$2:1/0) w lp ls 2 t 'ILU-GMRES',      $d1ilu u 1:($3==0?$2:1/0) w p pt 6 lc rgb '#000000' t 'Iteration limit'
set title '2D voxel grid'
set logscale xy
set xlabel 'Voxels'
unset ylabel 
set yrange [5:1800]
set xrange [12:1500]
set format y '%g'
set xtics (16,64,256,1024) rotate by -30
unset key
plot $d2mg u 1:2 w lp ls 1 t 'W-cycle',      $d2kcycle u 1:2 w lp ls 3 t 'K-cycle',      $d2ilu u 1:($3==1?$2:1/0) w lp ls 2 t 'ILU-GMRES',      $d2ilu u 1:($3==0?$2:1/0) w p pt 6 lc rgb '#000000' t 'Iteration limit'
set title '3D voxel grid'
set logscale xy
set xlabel 'Voxels'
unset ylabel 
set yrange [5:1800]
set xrange [6:700]
set format y '%g'
set xtics (8,64,512) rotate by -30
unset key
plot $d3mg u 1:2 w lp ls 1 t 'W-cycle',      $d3kcycle u 1:2 w lp ls 3 t 'K-cycle',      $d3ilu u 1:($3==1?$2:1/0) w lp ls 2 t 'ILU-GMRES',      $d3ilu u 1:($3==0?$2:1/0) w p pt 6 lc rgb '#000000' t 'Iteration limit'
unset multiplot

unset output
