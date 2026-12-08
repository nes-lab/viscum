"""Helpers shared by the host scripts (run from the project root)."""

import glob
import os
import re
import subprocess
import sys

OUT_DIR = "eval/out"                # OUT_DIR/<env>/<step>/ (as config_host.h)
COMMON_DIR = f"{OUT_DIR}/common"    # results not tied to one environment
DATA_DIR = "eval/data"              # traces <env>.csv
ENV_DIR = "eval/shared/env"          # environment headers env_<name>.h
DEVICE_DIR = "eval/target/data"      # prepare export (as config_host.h)
EXPORT_FLAGS = f"{DEVICE_DIR}/viscum_model_flags.cmake"
VISCUM_SOURCE_DIR = "viscum"                 # CMake source of the library
PREPARE_SOURCE_DIR = "eval/host/prepare"          # CMake source of prepare
PREPARE_CACHE = "build/prepare/CMakeCache.txt"   # holds VISCUM_ENV (select_env.py)
VISCUM_CONFIG = "viscum/viscum_config.h"     # read by read_defines
CONFIG_HOST = "eval/host/common/config_host.h"    # read by read_defines
CONFIG_DOWNSTREAM = "eval/host/downstream/config_downstream.h"   # read by read_defines
CONFIG_TARGET = "eval/target/config_target.h"     # read by read_defines

# Numeric #define: (name, literal) with int/float suffixes dropped
DEFINE = re.compile(r"^#define\s+(\w+)\s+(0[xX][0-9a-fA-F]+|[0-9]+(?:\.[0-9]*)?(?:[eE][+-]?[0-9]+)?)[uUlLfF]*(?=\s|$)", re.M)


def out_dir(env, sub):
    """Results folder of step sub for environment env."""
    return f"{OUT_DIR}/{env}/{sub}"


def _read_env(path, pattern, hint, required):
    """Environment name matched by pattern (one group) in path; exit with hint if missing and required, else None."""
    try:
        with open(path) as f:
            m = re.search(pattern, f.read(), re.M)
    except OSError:
        m = None
    if m is None and required:
        sys.exit(f"no energy environment in {path}: {hint}")
    return m.group(1) if m else None


def env_header(env):
    """Header of environment env."""
    return f"{ENV_DIR}/env_{env}.h"


def trace_file(env):
    """Trace file of environment env."""
    return f"{DATA_DIR}/{env}.csv"


def all_envs():
    """Sorted names of all environments."""
    paths = glob.glob(f"{ENV_DIR}/env_*.h")
    return sorted(os.path.basename(p)[len("env_"):-len(".h")] for p in paths)


def read_defines(path):
    """Numeric #defines of a C header as {name: literal text} (parse with int(v, 0) or float(v)); expressions are skipped.
    Exit if unreadable."""
    try:
        with open(path) as f:
            return dict(DEFINE.findall(f.read()))
    except OSError as e:
        sys.exit(f"cannot read {path}: {e.strerror}")


def define(defines, name, path):
    """defines[name]; exit if missing."""
    if name not in defines:
        sys.exit(f"{path}: no numeric #define {name}")
    return defines[name]


def selected_env(required=True):
    """Environment selected for prepare (PREPARE_CACHE), even before it runs."""
    return _read_env(PREPARE_CACHE, r"^VISCUM_ENV:\w+=(\w+)$", "run select_env.py first", required)


def export_env(required=True):
    """Environment of the last prepare export (the one compiled by downstream and the device)."""
    return _read_env(EXPORT_FLAGS, r"^set\(VISCUM_ENV (\w+)\)", "run prepare first", required)


def ask(prompt, parse, what):
    """Ask until parse(answer) is not None and return it; None on empty input."""
    while True:
        try:
            answer = input(prompt).strip()
        except EOFError:
            answer = ""
        if not answer:
            return None
        value = parse(answer)
        if value is not None:
            return value
        print(f"invalid {what}: {answer}")


def ask_choice(items, what, empty, current=None):
    """List items and return the one chosen by number or name; None on empty input (empty: what that means, shown in the prompt)."""
    for k, name in enumerate(items, 1):
        print(f"  {k}. {name}{'  (current)' if name == current else ''}")

    def parse(answer):
        if answer.isdigit() and 1 <= int(answer) <= len(items):
            return items[int(answer) - 1]
        return answer if answer in items else None
    return ask(f"{what} (1-{len(items)} or name, empty: {empty}): ", parse, what)


def run_or_exit(cmd):
    """Run cmd quietly; exit with its output on failure."""
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(f"{' '.join(cmd)} failed:\n{r.stdout}{r.stderr}")


def cmake(source, build, build_type, defines=(), compile=True):
    """Configure build from source (defines: NAME=value), then build if compile; exit on failure."""
    run_or_exit(["cmake", "-S", source, "-B", build, f"-DCMAKE_BUILD_TYPE={build_type}", *(f"-D{d}" for d in defines)])
    if compile:
        run_or_exit(["cmake", "--build", build])
