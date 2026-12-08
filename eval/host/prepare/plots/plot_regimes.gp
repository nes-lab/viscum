# plot_regimes.gp - One panel per regime: training motifs and their envelope, same axes in every panel.
reset
load 'eval/host/common/environment.gp'
dir = step_dir(prepare)
stats_file = dir.'training/regime_stats.csv'
envelopes_file = dir.'training/regime_envelopes.csv'
motifs_file = dir.'training/regimes.csv'
system('mkdir -p '.dir.'plots')
stats stats_file using 1 nooutput
n_reg = STATS_records
n_cols = 4
n_rows = int(ceil(n_reg / (1.0 * n_cols)))

set terminal pngcairo size 1600, 60 + 300 * n_rows
set output dir.'plots/regimes.png'

# --- Titles: read before fixing the axes (stats skips out-of-range points) ---
array labels[n_reg]
array n_motifs[n_reg]
array d_med[n_reg]
array share[n_reg]
do for [i=1:n_reg] {
    stats stats_file every ::i-1::i-1 using 1 nooutput
    labels[i] = int(STATS_min)
    stats stats_file every ::i-1::i-1 using 2 nooutput
    n_motifs[i] = int(STATS_min)
    stats stats_file every ::i-1::i-1 using 3 nooutput
    d_med[i] = STATS_min
    stats stats_file every ::i-1::i-1 using 4 nooutput
    share[i] = STATS_min
}

# --- Common axes: longest motif, value range of the envelopes ---
stats envelopes_file using 1 nooutput
tau_max = STATS_max
stats envelopes_file using 2 nooutput
y_lo = STATS_min
stats envelopes_file using 3 nooutput
y_hi = STATS_max
y_pad = 0.05 * (y_hi - y_lo)
set xrange [0 : tau_max]
set yrange [y_lo - y_pad : y_hi + y_pad]
set grid
set key off
set tics font ',8'
set xlabel 'time from the motif start (s)' font ',9' offset 0, 0.5
set ylabel 'p - p(start)' font ',9' offset 1, 0

set multiplot layout n_rows, n_cols title 'Regimes: training motifs and their envelope' font ',14'
do for [i=0:n_reg-1] {
    label = labels[i + 1]
    set title sprintf('regime %d: %d motifs, median %.2f s, %.0f%% of time', label, n_motifs[i + 1], d_med[i + 1], 100 * share[i + 1]) font ',10'

    plot envelopes_file index i using 1:2:3 with filledcurves fs transparent solid 0.25 noborder lc label, \
         motifs_file index i using 1:2 with lines lw 0.5 lc rgb '#C0404040', \
         envelopes_file index i using 1:2 with lines lw 2 lc label, \
         '' index i using 1:3 with lines lw 2 lc label
}
unset multiplot
