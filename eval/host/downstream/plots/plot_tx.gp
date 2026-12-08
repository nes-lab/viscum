# plot_tx.gp - One image per transmission announcement: harvest with the slots committed by oracle, model and held (crossed out if broken; model path share above), then the stored energy of each lane, stacked on a shared time axis.
reset
load 'eval/host/common/environment.gp'
dir = step_dir('downstream')
set terminal pngcairo size 1200,900
set grid
system('mkdir -p '.dir.'plots')

index_file = dir.'tx_index.csv'
stats index_file using 1 nooutput
n_announces = STATS_records

# Devices (tx_slots.csv lanes, tx_trace.csv columns 3-5) and colours.
array lane_names[3] = ['oracle', 'model', 'held']
array lane_colors[3] = ['black', '#4f6fd4', '#e07b39']

# Panel layout (screen coordinates), as plot_snapshots.gp; keys right of p_right.
p_left = 0.09; p_right = 0.79; p_top = 0.92; p_bottom = 0.08; p_gap = 0.04
p_split = p_bottom + 0.45 * (p_top - p_bottom)

do for [k=0:n_announces-1] {
    set autoscale xy
    # Index line: announce t e e_off e_on e_max, then served and broken per lane
    stats index_file every ::k::k using (t_announce = $2, e_announce = $3, e_off = $4, e_on = $5, e_max = $6, \
                                         s_oracle = $7, s_model = $8, s_held = $9, \
                                         b_oracle = $10, b_model = $11, b_held = $12, $1) nooutput
    tr = dir.'tx_trace.csv'
    stats tr index k using 2 nooutput
    y_hi = STATS_max
    stats tr index k using 1 nooutput
    set xrange [STATS_min:STATS_max]

    set output sprintf(dir.'plots/tx_%02d.png', k)
    set multiplot title sprintf('Transmission - announcement %d, t = %.1f s, %.0f uJ stored (served/broken: oracle %d/%d, model %d/%d, held %d/%d)', \
                                k, t_announce, e_announce, s_oracle, b_oracle, s_model, b_model, s_held, b_held) font ',14'
    set lmargin at screen p_left
    set rmargin at screen p_right
    set arrow 1 from 0, graph 0 to 0, graph 1 nohead dt 3 lc rgb 'black'

    # --- Harvest and committed slots ---
    set tmargin at screen p_top
    set bmargin at screen p_split + p_gap / 2
    set ylabel 'harvest (uW)'
    set format x ''
    unset xlabel
    bar(l) = y_hi * (1.08 + 0.1 * (l - 1))
    set yrange [0:y_hi * 1.4]
    set label 1 'announcement' at 0, graph 1.02 center
    set key at screen p_right + 0.01, screen p_top left top vertical Left reverse samplen 2
    sl = dir.'tx_slots.csv'
    plot tr index k using 1:2 with lines lc rgb 'gray40' title 'harvest', \
         for [l=1:3] sl index k using 1:($3 == l - 1 ? bar(l) : 1/0):($2 - $1):(0) \
             with vectors nohead lw 8 lc rgb lane_colors[l] title lane_names[l], \
         sl index k using (($1 + $2) / 2):($4 == 0 ? bar($3 + 1) : 1/0) \
             with points pt 2 ps 2.5 lw 3 lc rgb 'red' title 'broken', \
         sl index k using (($1 + $2) / 2):($3 == 1 ? bar(2) + 0.05 * y_hi : 1/0):(sprintf('%.0f %%', 100 * $5)) \
             with labels font ',9' tc rgb lane_colors[2] notitle
    unset label 1

    # --- Stored energy per lane, with off/on thresholds ---
    set tmargin at screen p_split - p_gap / 2
    set bmargin at screen p_bottom
    set ylabel 'stored energy (uJ)'
    set format x '%g'
    set xlabel 't - t_{announcement} (s)'
    set yrange [0:e_max * 1.05]
    set key at screen p_right + 0.01, screen p_split - p_gap / 2 left top vertical Left reverse samplen 2
    plot tr index k using 1:3 with lines lw 2 dt 2 lc rgb lane_colors[1] title lane_names[1], \
         for [l=2:3] tr index k using 1:(column(l + 2)) with lines lw 2 lc rgb lane_colors[l] title lane_names[l], \
         e_on with lines dt 2 lc rgb 'gray50' title sprintf('restart (%g uJ)', e_on), \
         e_off with lines lw 1.5 lc rgb 'red' title sprintf('brown-out (%g uJ)', e_off)
    unset arrow 1
    unset multiplot
}
