# plot_snapshots.gp - One image per snapshot: one stacked panel per method, shared axes.
reset
load 'eval/host/common/environment.gp'
dir = step_dir(prepare)
snap_index = dir.'snapshots/index.csv'
set terminal pngcairo size 1000,1600
set grid
set arrow 1 from 0, graph 0 to 0, graph 1 nohead dt 3 lc rgb 'black'
system('mkdir -p '.dir.'plots/snapshots')

# Methods from the score columns of index.csv (from column 4; VS columns follow).
methods   = system("head -1 ".snap_index." | grep -o 'score_[^ ]*' | sed 's/^score_//' | tr '\\n' ' '")
n_methods = words(methods)

# Panel layout (screen coordinates): fixed margins align the axes; key in its own panel.
p_left = 0.08; p_right = 0.86; p_top = 0.94; p_bottom = 0.05; p_gap = 0.025
p_height = (p_top - p_bottom - (n_methods - 1) * p_gap) / n_methods

# Fan bands, widest first, named by mass in the header (# h lo95 hi95 ...); light (widest) to dark.
fan_head  = system("head -1 ".dir."snapshots/fan_".word(methods, 1).".csv")
n_bands   = (words(fan_head) - 2) / 2
band_title(b) = sprintf('%s%%', word(fan_head, 2 * b + 1)[3:])
mix(a, z, b)  = int(a + (z - a) * (n_bands > 1 ? (b - 1.0) / (n_bands - 1) : 1.0) + 0.5)
band_color(b) = sprintf('#%02x%02x%02x', mix(0xe3, 0x4f, b), mix(0xe8, 0x6f, b), mix(0xf7, 0xd4, b))

stats snap_index using 1 nooutput
n_snaps = STATS_records

do for [i=0:n_snaps-1] {
    # stats skips points outside the ranges left by the previous image: free them.
    set autoscale xy
    stats snap_index every ::i::i using 2 nooutput
    t_now = STATS_min
    stats snap_index every ::i::i using 3 nooutput
    kind = (STATS_min > 0.5) ? 'worst' : 'regular'
    array scores[n_methods]
    array vs[n_methods]
    do for [m=1:n_methods] {
        stats snap_index every ::i::i using (column(3 + m)) nooutput
        scores[m] = STATS_min
        stats snap_index every ::i::i using (column(3 + n_methods + m)) nooutput
        vs[m] = STATS_min
    }

    # --- Common value range: trace and widest band of every fan ---
    stats dir.'snapshots/trace.csv' index i using 2 nooutput
    y_lo = STATS_min; y_hi = STATS_max
    do for [m=1:n_methods] {
        fan = sprintf(dir.'snapshots/fan_%s.csv', word(methods, m))
        stats fan index i using 2 nooutput
        y_lo = (STATS_min < y_lo) ? STATS_min : y_lo
        stats fan index i using 3 nooutput
        y_hi = (STATS_max > y_hi) ? STATS_max : y_hi
    }
    y_pad = 0.05 * (y_hi - y_lo)
    set yrange [y_lo - y_pad : y_hi + y_pad]

    set output sprintf(dir.'plots/snapshots/snap_%03d.png', i)
    set multiplot title sprintf('Snapshot %d (%s) - t = %.2f s', i, kind, t_now) font ',14'
    set lmargin at screen p_left
    set rmargin at screen p_right

    do for [m=1:n_methods] {
        method = word(methods, m)

        top = p_top - (m - 1) * (p_height + p_gap)
        set tmargin at screen top
        set bmargin at screen top - p_height
        set title sprintf('%s - mean normalised PL = %.3f, VS = %.3g', method, scores[m], vs[m]) offset 0, -0.5
        set ylabel 'p'
        if (m == n_methods) {
            set xlabel 't - t_{now} (s)'
            set format x '%g'
        } else {
            unset xlabel
            set format x ''
        }
        unset key

        fan = sprintf(dir.'snapshots/fan_%s.csv', method)
        plot for [b=1:n_bands] fan index i using 1:(column(2 * b)):(column(2 * b + 1)) \
                 with filledcurves fs solid noborder lc rgb band_color(b), \
             dir.'snapshots/trace.csv' index i using 1:2 with lines lc rgb 'gray50', \
             dir.'snapshots/motifs.csv' index i using 1:2:3 with lines lw 3 lc variable
    }

    # --- Key: an empty panel over the full height on the right ---
    # gnuplot wraps a key outgrowing its plot height (maxrows ignored).
    set lmargin at screen p_right
    set rmargin at screen 0.995
    set tmargin at screen p_top
    set bmargin at screen p_bottom
    unset title; unset xlabel; unset ylabel
    unset border; unset tics; unset grid; unset arrow 1
    set xrange [0:1]; set yrange [0:1]
    set key at screen 0.995, screen p_top right top vertical
    # gnuplot rejects a plot of keyentry alone: add a curve out of range.
    plot -1 with lines notitle, \
         for [b=1:n_bands] keyentry with filledcurves fs solid noborder lc rgb band_color(b) title band_title(b), \
         keyentry with lines lc rgb 'gray50' title 'trace'
    unset multiplot

    # Restore the panel decoration for the next image.
    set border; set xtics; set ytics; set grid
    set arrow 1 from 0, graph 0 to 0, graph 1 nohead dt 3 lc rgb 'black'
}
