#!/usr/bin/env python3
"""Select the energy environment: build the library, configure build/prepare with -DVISCUM_ENV=<name>, swap eval/target/data/ with its archive in eval/out/<env>/export/.
Run from the project root (no NAME: ask):
    python3 eval/host/select/select_env.py [NAME]
"""

import os
import shutil
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
import environment  # noqa: E402

VISCUM_BUILD_DIR = "build/viscum"   # imported by build/prepare (viscumTargets.cmake)
BUILD_DIR = "build/prepare"
BUILD_TYPE = "Debug"   # as the VS Code tasks
ARCHIVE_DIR = "export"      # out_dir holding an environment's archived export


def swap_export(env):
    """Archive DEVICE_DIR under its environment, restore env's archive into it; return a status message."""
    current = environment.export_env(required=False)
    if current == env:
        return f"{environment.DEVICE_DIR} already exported for {env}"

    # Archive the current export (replaces the old archive)
    if current is not None:
        archive = environment.out_dir(current, ARCHIVE_DIR)
        shutil.rmtree(archive, ignore_errors=True)
        shutil.copytree(environment.DEVICE_DIR, archive)

    # Restore the archive of env, if any
    archive = environment.out_dir(env, ARCHIVE_DIR)
    if not os.path.exists(os.path.join(archive, os.path.basename(environment.EXPORT_FLAGS))):
        return (f"warning: no archive {archive}, {environment.DEVICE_DIR} still exported for {current or 'nothing'}: "
                f"run prepare before downstream or the device")
    # shutil.copy, not copy2: fresh mtimes, else make/CMake would keep stale objects from the previous export in build/downstream and build/target
    shutil.rmtree(environment.DEVICE_DIR, ignore_errors=True)
    shutil.copytree(archive, environment.DEVICE_DIR, copy_function=shutil.copy)
    return f"{environment.DEVICE_DIR} restored from {archive} (export of an earlier prepare run)"


def main():
    # --- Environments and current one ---
    envs = environment.all_envs()
    if not envs:
        sys.exit(f"no environment in {environment.ENV_DIR} (run from the project root)")
    current = environment.selected_env(required=False)

    # --- Environment from the argument, else ask ---
    if len(sys.argv) > 1:
        env = sys.argv[1]
        if env not in envs:
            sys.exit(f"unknown environment {env}: one of {', '.join(envs)}")
    else:
        env = environment.ask_choice(envs, "environment", "unchanged", current)
        if env is None:
            print(f"unchanged: {current or 'not configured'}")
            return

    # --- Build the library, configure build/prepare, swap the export ---
    environment.cmake(environment.VISCUM_SOURCE_DIR, VISCUM_BUILD_DIR, BUILD_TYPE)
    environment.cmake(environment.PREPARE_SOURCE_DIR, BUILD_DIR, BUILD_TYPE, [f"VISCUM_ENV={env}"], compile=False)
    print(f"{BUILD_DIR} configured for {env}")
    print(swap_export(env))


if __name__ == "__main__":
    main()
