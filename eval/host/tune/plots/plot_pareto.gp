# plot_pareto.gp - tune.py: mean pinball loss (pl) vs inference cost of every configuration, with the ranked Pareto front and the current one.
# Variables from tune.py: results (csv), output (png), env (name).
reset

set terminal pngcairo size 1200, 800
set output output
set datafile separator ','
score = 'pl'

set title sprintf('Parameters tuning %s: pl vs cost', env) noenhanced
set xlabel 'cost: CPU time per prediction (us)'
set ylabel 'pl (normalised, mean over the horizons)' noenhanced
set grid
set key top right

# --- Extract front and current first so the front line is not broken
# by the other rows ---
set table $front separator comma
plot results using 'cost':score:'rank' with table if (column('pareto') == 1)
set table $current separator comma
plot results using 'cost':score with table if (column('current') == 1)
unset table

plot results using 'cost':score with points pt 7 ps 0.6 lc rgb '#c0c0c0' title 'configurations', \
     $front using 1:2 with linespoints pt 7 ps 1.2 lw 2 lc rgb '#4f6fd4' title 'Pareto front', \
     $front using 1:2:(sprintf('%d', int($3))) with labels offset 0.8, 0.8 left font ',9' tc rgb '#4f6fd4' notitle, \
     $current using 1:2 with points pt 6 ps 2.5 lw 2 lc rgb '#e07b39' title 'current'
