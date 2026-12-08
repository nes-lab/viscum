# Downstream tasks

The downstream evaluation puts Viscum in charge of two decisions on the trace-driven simulation of a energy-harvesting device: **checkpointing** and **transmission**. 
The predictions are compared with reactive policies and with an oracle that knows the true harvested power.

Three parts take part:

| Part | Role | Hardware |
|---|---|---|
| `prepare` | Records decisions of the model, exported to the device | host |
| Firmware and [`measure.py`](../eval/host/measure/measure.py) | Time the decisions on the device and measure their energy | nRF52840 DK, PPK2 |
| `downstream` ([`eval/host/downstream/`](../eval/host/downstream/)) | Simulates both tasks on the test part of the trace, the model paying its measured decision energy | host |

The paper evaluates both tasks on `jogging_0`. The decision rules are shared by the host and the device ([`eval/shared/tasks.h`](../eval/shared/tasks.h)), so the evaluation and the firmware take the same decisions. The steps on the device are those of [evaluation.md](evaluation.md#cost-on-the-device).

## Scenarios

Both scenarios use a capacitor and the harvested power of the trace, scaled to µW (energies in µJ). They are set in [`config_shared.h`](../eval/shared/config_shared.h) (`CKPT_*`, `TX_*`).

### Checkpointing

The device runs a computation of 3 s at 80 µW, then starts the next one. Its capacitor holds 200 µJ.
- **Brown-out**: below 14 µJ, the device turns off and loses the progress since its last checkpoint.
- **Restart**: the device restarts at 134 µJ; resuming from a checkpoint costs 6 µJ.
- **Checkpoint**: saving the progress costs 60 µJ.

**Decision.** When the stored energy falls below 100 µJ, the device decides once per task: checkpoint now, or go on. It decides only if the unsaved progress is worth a checkpoint, i.e. if the checkpoint and its restore cost less than recomputing the progress.

| Policy | Decision |
|---|---|
| `never` | Go on |
| `always` | Checkpoint |
| `model` | Go on if the task ends on at least 80 % of the sampled paths (`CKPT_RISK` = 0.2), else checkpoint |
| `oracle` | Checkpoint only if the task would fail without it, on the exact future harvest |

The model samples the accumulated harvest at horizons every 0.25 s up to the end of the task (at most 12 horizons). On each path, it follows the stored energy: harvest in, consumption out, capped at the capacity. The task ends on a path if the energy stays above the brown-out threshold. If the stored energy alone completes the task, the model decides without predicting, at no cost.

### Transmission

The device listens to a sender at rendezvous announced in advance. Every 5 s, at an announcement, it commits to up to 4 reception slots:
- **Slots**: slot *k* starts 0.8 + 1.25 *k* s after the announcement and lasts 0.2 s at 300 µW.
- **Capacitor**: 100 µJ.
- **Broken promise**: below 7 µJ during a slot, the reception fails and the device turns off. A slot also fails if the device is off when it starts.
- **Restart**: the device restarts at 67 µJ.

A served slot is useful; a broken promise wastes the time of the sender.

| Policy | Slots committed |
|---|---|
| `always` | Every slot |
| `stored` | The slots the stored energy pays alone, without harvest |
| `held` | The slots paid if the last measured power stays constant |
| `model` | Slot by slot in time, those received on at least 80 % of 8 sampled paths (`TX_RISK` = 0.2, `TX_PATHS`) |
| `oracle` | The largest set of slots served on the exact future harvest |

`stored`, `held` and `model` share the same walk through the slots; only the harvest differs: none, constant, or the sampled paths. The model samples the accumulated harvest at the start and the end of every slot (8 horizons). If paying its decision would brown it out, the model commits to no slot (`skipped`).

## Cost of the decisions on the device

1. **Record.** `prepare` places synthetic states every 0.5 s within the 30 s replayed by the firmware: a stored energy drawn at random and, for checkpointing, a task progress, kept only if the decision needs a prediction. It records the decision of the model in each state into `eval/target/data/tasks_data.c`, 60 decisions per task.
2. **Replay.** The firmware replays these decisions at their sample, times them and marks them on GPIO. The console counts the decisions that differ from the host: 0 is expected.
3. **Measure.** `measure.py` turns the PPK2 capture into the net energy of one decision and writes it to `eval/out/<env>/measure/tasks_energy.csv`.


`downstream` reads the cost of a decision from `eval/out/<env>/measure/tasks_energy.csv`. Without it, the decisions are free (`DEFAULT_CKPT_DECIDE_ENERGY`, `DEFAULT_TX_DECIDE_ENERGY` in [`config_downstream.h`](../eval/host/downstream/config_downstream.h)). The model pays this energy before each decision that needs a prediction, and decides with the energy left.

## Run the evaluation

`downstream` compiles the model exported by `prepare`: rebuild it after every `prepare` run.

```sh
cmake -S eval/host/downstream -B build/downstream && cmake --build build/downstream
./build/downstream/main                          # trace of the exported environment
./build/downstream/main --help
```

- **Trace**: give the same trace input as `prepare` (file, scale, `--resample`). `downstream` checks the start of its test part against the samples exported to the device, and stops if they differ.
- **Evaluation**: every policy runs its own device on the same test part. The model restarts cold at every test block, and sees every measurement, as in the evaluation.
- **Runs**: the evaluation repeats 10 times with the sampling seeds of the evaluation; every column is a mean ± standard deviation over the runs.
- **Duration**: a run takes under a second. The VS Code launch configuration `downstream` builds it, runs it under the debugger, then plots the results.

### Report

`eval/out/<env>/downstream/report.txt` holds one table per task, one line per policy.

**Checkpointing**

| Group | Columns |
|---|---|
| Execution | Tasks completed (and % of the oracle), failures, computation lost (s), and `lost %`: the reduction of the lost computation relative to the oracle (positive: less lost than the oracle) |
| Decisions | Decisions, checkpoints, `missed` (no checkpoint, then a failure), `useless` (checkpoint, the task would have ended), and `ckpt acc %`: the share of decisions neither missed nor useless |
| Energy | Computation, checkpoints and restores, model decisions, total, and energy per completed task |

**Transmission**

| Group | Columns |
|---|---|
| Announcements | Announcements, `missed` (device off), `skipped` (the model cannot pay its decision) |
| Slots | Committed, served, broken (count and % of the resolved slots, served or broken: the slots of the last announcement may outlast the trace) |
| Energy | `decide cost %`: share of the energy spent (receptions and decisions) that goes to the decisions |
| Net slots | `served − λ × broken` for λ = 1 and λ = 2, and the harvested energy per net slot |

The **utility** of a transmission policy weighs a broken promise at a price λ, in served slots:

U(λ) = (served − λ × broken) / served by the oracle, in %.

The report gives U as a line `a − λ b` per policy, the break-even price λ₀ = a / b beyond which the policy is worse than not transmitting, and the interval of λ where the model has the highest utility after the oracle.

### Plots

```sh
gnuplot -p eval/host/downstream/plots/plot_ckpt.gp eval/host/downstream/plots/plot_tx.gp eval/host/downstream/plots/plot_utility.gp
```

The plots go to `eval/out/<env>/downstream/plots/`:

| Plot | Content |
|---|---|
| `ckpt_NN.png` | One checkpointing window of 20 s: harvest, then the stored energy of `model`, `always` and `oracle` with their checkpoints, completed tasks and lost computation |
| `tx_NN.png` | One announcement: harvest with the slots of the oracle, the model and `held`, then their stored energies |
| `utility.png` | U(λ) of every policy, and the interval where the model is best |