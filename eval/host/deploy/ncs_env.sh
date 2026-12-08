#!/bin/bash
# Run a command in the nRF Connect SDK toolchain environment:
#   eval/host/deploy/ncs_env.sh west build ...
# Override paths with NCS_TOOLCHAIN and ZEPHYR_BASE.
NCS_VERSION=v3.4.1
TC=${NCS_TOOLCHAIN:-$HOME/ncs/toolchains/8285d8ad56}
[ -f "$TC/environment.json" ] || { echo "ncs_env.sh: no toolchain in $TC (NCS_TOOLCHAIN)" >&2; exit 1; }
eval "$(python3 - "$TC" <<'PY'
import json, sys, os, shlex
tc = sys.argv[1]
env = json.load(open(os.path.join(tc, "environment.json")))
for v in env["env_vars"]:
    if v["type"] == "relative_paths":
        val = ":".join(os.path.join(tc, p) for p in v["values"])
    else:
        val = v.get("value", "")
    if v.get("existing_value_treatment") == "prepend_to":
        print(f'export {v["key"]}={shlex.quote(val)}:"${{{v["key"]}}}"')
    else:
        print(f'export {v["key"]}={shlex.quote(val)}')
PY
)"
export ZEPHYR_BASE=${ZEPHYR_BASE:-$HOME/ncs/$NCS_VERSION/zephyr}
exec "$@"
