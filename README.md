# Viscum

Viscum predicts the distribution of the harvested power, and of the energy accumulated up to a horizon, on a battery-free device. It cuts the power trace into motifs, groups them into regimes, learns the sequence of regimes with n-grams, and samples paths of motifs to predict quantiles at several horizons.

This repository holds the library, a minimal demo, and the evaluation of the paper *Viscum: Short-Term Energy Prediction for Battery-Free Devices*.

## Repository

```text
viscum/      the library: C11, no dynamic allocation, no OS        → docs/library.md
demo/        a minimal, standalone use of the library              → docs/demo.md
eval/        the evaluation of the paper                           → docs/evaluation.md, docs/downstream.md
├── host/    host tools: prepare (training, accuracy), downstream (task simulation), tuning, robustness sweeps, device scripts, paper figures
├── shared/  code built for the host and the device, including energy environments configs (env/)
├── target/  firmware of the nRF52
├── data/    the four preprocessed power traces
└── out/     results of the paper, one folder per environment
docs/        documentation
```

Every command must be run from the repository root.

## Documentation

| Page | For |
|---|---|
| [docs/library.md](docs/library.md) | Building the library, training a model, running and deploying it on a device |
| [docs/demo.md](docs/demo.md) | The demo, and how to start a project from it |
| [docs/evaluation.md](docs/evaluation.md) | Energy environments, accuracy against the baselines, cost on the device, tuning |
| [docs/downstream.md](docs/downstream.md) | The checkpointing and transmission trace-driven evaluations |

## Requirements

| Use | Requirements |
|---|---|
| Library and demo | a, Linux distribution, CMake ≥ 3.13, a C11 compiler |
| Evaluation on the host | as above, Python 3, gnuplot |
| Measurements on the device | nRF52, nRF Connect SDK v3.4.1, Power Profiler Kit II |

## Quick start

Build and run the demo:

```sh
cmake -S viscum -B build/viscum && cmake --build build/viscum
cmake -S demo -B build/demo && cmake --build build/demo
./build/demo/main
```

Evaluate Viscum on one energy environment:

```sh
python3 eval/host/select/select_env.py jogging_0
cmake --build build/prepare && ./build/prepare/main
```

The report is in `eval/out/jogging_0/prepare/report.txt`.

## VS Code

[`.vscode/launch.json`](.vscode/launch.json) already holds one launch configuration per step, in the *Run and Debug* view.

| Launch | Runs |
|---|---|
| `demo` | the demo |
| `select` | `select_env.py`: choose the energy environment |
| `prepare` | `prepare`, then its gnuplot figures |
| `downstream` | the task simulation, then its gnuplot figures |
| `tune`, `robust`, `paper` | the tuning, the robustness sweeps, the paper figures (options asked at launch) |
| `deploy` | build the firmware, then `run.py`: flash the board and save its console |
| `measure` | `measure.py`: energy from the PPK2 capture |

The C launches build their program first, in Debug, and run it under gdb (C/C++ extension). The Python launches need the Python Debugger extension.
