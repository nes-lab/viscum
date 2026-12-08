# plot_reconstruction.gp - Last span seconds of the training trace and its motifs (one colour per regime).
reset
load 'eval/host/common/environment.gp'
dir = step_dir(prepare)
trace_file = dir.'training/trace.csv'
span = 10                       # s
system('mkdir -p '.dir.'plots')
set terminal png size 1000,500
set output dir.'plots/reconstruction.png'
set xlabel 't'
set ylabel 'p'
stats trace_file using 1 nooutput
set xrange [STATS_max - span:STATS_max]
plot trace_file using 1:2 with dots lc rgb 'gray' title 'trace', \
     dir.'training/reconstruction.csv' using 1:2:3 with lines lw 2 lc variable notitle
