# plot_utility.gp - Transmission utility vs lambda (price of a broken promise): U = (served - lambda x broken) / oracle served (%), mean +- std over runs; the lambda interval where the model is best (bar the oracle) is shaded.
reset
load 'eval/host/common/environment.gp'
dir = step_dir('downstream')
set terminal pngcairo size 1000,650
set grid
system('mkdir -p '.dir.'plots')

f = dir.'tx_utility.csv'

# Policies (mean/std column pairs, TX_* order) and colours.
array pol_names[5] = ['always', 'stored', 'held', 'model', 'oracle']
array pol_colors[5] = ['#8c8c8c', '#3a9e5c', '#e07b39', '#4f6fd4', 'black']
mean_col(p) = 2 * p
std_col(p) = 2 * p + 1

# Model's best interval (block 1; lo -1: never, hi -1: unbounded)
stats f index 1 using (lo = $1, hi = $2, $1) nooutput
stats f index 0 using 1 nooutput
x_max = STATS_max
set xrange [0:x_max]

set output dir.'plots/utility.png'
set title sprintf('Transmission - utility of the policies (%s)', env) font ',14' noenhanced
set offsets 0, 0, 8, 0                  # room above the oracle (U = 100)
y_floor = -50                           # lowest utility shown (%)
set yrange [y_floor:*]
set xlabel 'lambda: price of a broken promise (served slots)'
set ylabel 'U = (served - lambda x broken) / served of the oracle (%)'
set key outside right top vertical Left reverse samplen 2
# Mark the report's net slot lambdas (TX_NET_LAMBDA_A/B)
array marked_lambdas[2] = [1, 2]
do for [k=1:|marked_lambdas|] {
    l = marked_lambdas[k]
    set arrow k from l, graph 0 to l, graph 1 nohead dt 3 lc rgb 'gray40'
    set label k + 2 sprintf('lambda = %g', l) at l, graph 1.02 center font ',9'
}
if (lo >= 0 && lo < x_max) {
    hi_shown = (hi < 0 || hi > x_max) ? x_max : hi       # clipped to the curves
    best = (hi < 0) ? sprintf('model best: lambda >= %.2f', lo) : sprintf('model best: lambda in [%.2f, %.2f]', lo, hi)
    set object 1 rect from lo, graph 0 to hi_shown, graph 1 behind fc rgb '#4f6fd4' fs transparent solid 0.08 noborder
    set label 2 best at (lo + hi_shown) / 2, graph 0.04 center tc rgb '#4f6fd4' font ',10'
}
plot for [p=1:5] f index 0 using 1:(column(mean_col(p)) - column(std_col(p))):(column(mean_col(p)) + column(std_col(p))) \
         with filledcurves fc rgb pol_colors[p] fs transparent solid 0.15 noborder notitle, \
     for [p=1:5] f index 0 using 1:(column(mean_col(p))) with lines lw 2 lc rgb pol_colors[p] title pol_names[p], \
     0 with lines lc rgb 'black' lw 1 notitle
