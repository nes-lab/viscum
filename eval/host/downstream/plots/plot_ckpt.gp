# plot_ckpt.gp - One image per checkpointing window: harvest, then stored energy per device (model, always, oracle) with checkpoints, completed tasks and states, stacked on a shared time axis.
reset
load 'eval/host/common/environment.gp'
dir = step_dir('downstream')
set terminal pngcairo size 1200,1200
set grid
system('mkdir -p '.dir.'plots')

index_file = dir.'ckpt_index.csv'
stats index_file using 1 nooutput
n_windows = STATS_records

# Devices (lanes of the ckpt_*.csv exports) and colours.
array lane_names[3] = ['model', 'always', 'oracle']
array lane_colors[3] = ['#4f6fd4', '#e07b39', 'gray20']

# Panel layout (screen coordinates), as plot_snapshots.gp.
p_left = 0.09; p_right = 0.81; p_top = 0.94; p_bottom = 0.06; p_gap = 0.025
array p_share[4] = [0.16, 0.28, 0.28, 0.28]

ev = dir.'ckpt_events.csv'
spans = dir.'ckpt_spans.csv'

# State backgrounds (CKPT_SPAN_*): off, useful, lost.
array span_colors[3] = ['#7f7f7f', '#7fc97f', 'red']
array span_alphas[3] = [0.12, 0.28, 0.25]
array span_titles[3] = ['device off', 'useful computation', 'lost computation']

do for [w=0:n_windows-1] {
    set autoscale xy
    # Index line: window t_start e_off e_crit e_on e_max aligned ordered
    stats index_file every ::w::w using (t_start = $2, e_off = $3, e_crit = $4, e_on = $5, e_max = $6, aligned = $7, $1) nooutput
    stats dir.'ckpt_energy.csv' index w using 1 nooutput
    set xrange [STATS_min:STATS_max]
    y_top = e_max * 1.05

    set output sprintf(dir.'plots/ckpt_%02d.png', w)
    set multiplot title sprintf('Checkpointing - window %d, t = %.1f s%s', w, t_start, \
        (aligned > 0.5) ? ' (same stored energy at the start)' : '') font ',14'
    set lmargin at screen p_left
    set rmargin at screen p_right
    top = p_top
    avail = p_top - p_bottom - 3 * p_gap

    # --- Harvest ---
    set tmargin at screen top
    set bmargin at screen top - p_share[1] * avail
    top = top - p_share[1] * avail - p_gap
    unset title
    set ylabel 'harvest (uW)'
    set format x ''
    unset xlabel
    set yrange [*:*]
    set key at screen 0.995, screen p_top right top vertical
    plot dir.'ckpt_energy.csv' index w using 1:2 with lines lc rgb 'gray40' title 'harvest'

    # --- Stored energy per device: state backgrounds, checkpoints (vertical
    #     lines), completed tasks (squares, drawn last; thresholds behind) ---
    set yrange [0:y_top]
    set arrow 1 from graph 0, first e_off to graph 1, first e_off nohead back dt 3 lc rgb 'red'
    set arrow 2 from graph 0, first e_crit to graph 1, first e_crit nohead back dt 3 lc rgb 'dark-orange'
    set arrow 3 from graph 0, first e_on to graph 1, first e_on nohead back dt 3 lc rgb 'dark-green'
    set label 1 'off' at graph 1.01, first e_off left tc rgb 'red'
    set label 2 'critical' at graph 1.01, first e_crit left tc rgb 'dark-orange'
    set label 3 'on' at graph 1.01, first e_on left tc rgb 'dark-green'
    do for [l=1:3] {
        set tmargin at screen top
        set bmargin at screen top - p_share[l + 1] * avail
        set key at screen 0.995, screen top right top vertical
        top = top - p_share[l + 1] * avail - p_gap
        set ylabel sprintf("%s\nstored energy (uJ)", lane_names[l])
        if (l == 3) {
            set format x '%g'
            set xlabel 't - t_{start} (s)'
        }
        lane = l - 1
        plot for [s=1:3] spans index w using ($3 == lane && $4 == s - 1 ? ($1 + $2) / 2 : 1/0):(y_top / 2):1:2:(0):(y_top) \
                 with boxxyerror fs transparent solid span_alphas[s] noborder lc rgb span_colors[s] notitle, \
             for [s=1:3] keyentry with filledcurves fs transparent solid span_alphas[s] noborder lc rgb span_colors[s] \
                 title span_titles[s], \
             dir.'ckpt_energy.csv' index w using 1:(column(2 + l)) with lines lw 2 lc rgb lane_colors[l] title lane_names[l], \
             ev index w using 1:($2 == lane && ($3 == 0 || $3 == 1) ? y_top : 1/0) with impulses lw 2 lc rgb 'black' title 'checkpoint', \
             ev index w using 1:($2 == lane && $3 == 5 ? 0.04 * y_top : 1/0) with points pt 5 ps 2 lc rgb '#1f9e1f' title 'task done'
    }
    unset arrow 1; unset arrow 2; unset arrow 3
    unset label 1; unset label 2; unset label 3
    unset multiplot
}
