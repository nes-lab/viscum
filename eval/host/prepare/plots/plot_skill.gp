# plot_skill.gp - PL skill vs horizon of every method (reference:
# persistence), then PL and VS skill over the whole grid as bars.
reset
load 'eval/host/common/environment.gp'
dir = step_dir(prepare)
metrics = dir.'eval/metrics.csv'
vs_file = dir.'eval/vs.csv'
system('mkdir -p '.dir.'plots')
set terminal pngcairo size 1000,900
set output dir.'plots/skill.png'

# Methods of metrics.csv, in order, without persistence.
methods = system("awk '!/^#/ && $2 != \"persistence\" && !seen[$2]++ {print $2}' ".metrics." | tr '\\n' ' '")
n_methods = words(methods)

set grid
set key outside right top
set ylabel 'skill vs persistence (%)'
set xzeroaxis lt -1 lw 1

set multiplot layout 2,1 title 'PL and VS skill vs persistence ('.env.')' noenhanced
# PL skill: column 6; one method per awk filter (a NaN filter would break the lines)
set title 'PL skill'
set xlabel 'horizon (s)'
set xrange [0:*]
plot for [k=1:n_methods] sprintf("< awk '$2 == \"%s\"' %s", word(methods, k), metrics) using 1:6 \
     with linespoints pt 7 ps 0.5 lw 2 lt k title word(methods, k) noenhanced

# Whole-grid skill, one bar per method.
# PL: skill of the summed PL (column 5) as in the report; awk in the C locale, else a decimal comma reads the PL as 0. VS: column 3 of vs.csv.
bar_w = 0.8 / n_methods
bar_x(g, k) = g + (k - 0.5 * (n_methods + 1)) * bar_w
pl_skill(m) = sprintf("< LC_ALL=C awk -v m=%s '!/^#/ {s[$2] += $5} END {print 100 * (1 - s[m] / s[\"persistence\"])}' %s", m, metrics)
set title 'skill over the whole grid'
unset xlabel
set xrange [-0.5:1.5]
set xtics ('PL' 0, 'VS' 1)
set boxwidth bar_w
set style fill solid 0.8 noborder
plot for [k=1:n_methods] pl_skill(word(methods, k)) using (bar_x(0, k)):1 with boxes lt k title word(methods, k) noenhanced, \
     for [k=1:n_methods] sprintf("< awk '$1 == \"%s\"' %s", word(methods, k), vs_file) \
         using (bar_x(1, k)):3 with boxes lt k notitle
unset multiplot
unset output
