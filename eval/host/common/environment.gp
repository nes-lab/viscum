# environment.gp - Energy environment of the Gnuplot scripts (run from the project root): the last prepare export, or -e "env='<name>'".
if (!exists("env")) env = system("sed -n 's/^set(VISCUM_ENV \\([^ )]*\\)).*/\\1/p' eval/target/data/viscum_model_flags.cmake")
# Results folder of a step, ending with '/' (as environment.out_dir in Python).
step_dir(step) = 'eval/out/'.env.'/'.step.'/'
# Folder of the latest prepare run (prepare/ or prepare-<ablation>/), or -e "prepare='prepare-no-ngram'".
if (!exists("prepare")) prepare = system("ls -t eval/out/".env."/prepare*/report.txt 2>/dev/null | head -n 1 | xargs -r dirname | xargs -r basename")
if (prepare eq '') prepare = 'prepare'
