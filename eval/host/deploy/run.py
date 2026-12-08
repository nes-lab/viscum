#!/usr/bin/env python3
"""Flash build/target and save its console to eval/out/<env>/deploy/report.txt (<env>: last prepare export).
Run from the project root:
    eval/host/deploy/ncs_python.sh eval/host/deploy/run.py [port]
"""

import os
import subprocess
import sys
import time

import serial
from serial.tools import list_ports

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
import environment  # noqa: E402

SEGGER_VID = 0x1366
BAUD = 115200
BUILD_DIR = "build/target"
LOG_FILE = "report.txt"       # in the deploy folder of the environment
TIMEOUT = 120.0     # s allowed without a console line


def find_console():
    """Return the J-Link VCOM0 device (lowest SEGGER USB interface)."""
    ports = sorted((p for p in list_ports.comports() if p.vid == SEGGER_VID), key=lambda p: p.location or p.device)
    if not ports:
        sys.exit("no J-Link console found (board connected?); give the port as argument")
    return ports[0].device


def main():
    # --- Log file and console port ---
    log_file = os.path.join(environment.out_dir(environment.export_env(), "deploy"), LOG_FILE)
    port_name = sys.argv[1] if len(sys.argv) > 1 else find_console()   # not the PPK2 ports
    print(f"console on {port_name}")

    # --- Open console and log, flash (the board restarts) ---
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    with serial.Serial(port_name, BAUD, timeout=0.5) as port, open(log_file, "w") as log:
        port.reset_input_buffer()
        subprocess.run(["west", "flash", "-d", BUILD_DIR], check=True)

        # Echo and save the console from the replay start to its end
        deadline = time.monotonic() + TIMEOUT
        started = False
        while time.monotonic() < deadline:
            line = port.readline().decode(errors="replace").rstrip("\r\n")
            started = started or line.startswith("target: replay")  # skip pre-restart output
            if not started or not line:
                continue
            deadline = time.monotonic() + TIMEOUT
            print(line, flush=True)
            log.write(line + "\n")
            if line.startswith("target: done") or line.startswith("target: invalid"):
                break
        else:
            sys.exit(f"no console line on {port_name} for {TIMEOUT:.0f} s before the end of the replay")
    print(f"console saved to {log_file}")


if __name__ == "__main__":
    main()
