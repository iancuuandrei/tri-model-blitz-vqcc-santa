#!/bin/bash
set -euo pipefail
test -s tenrun.proof.json
test -s tenrun.independent.json
test -s best.sa10_winter_A_389197.json
# Stop only our own slower 12-bit comparison after the replacement has both proofs.
old=99618
if test -r "/proc/$old/cmdline"; then
    c=$(tr '\0' ' ' < "/proc/$old/cmdline")
    wd=$(readlink "/proc/$old/cwd")
    if [[ "$wd" == "$PWD" && "$c" == *"/.venv/bin/python -u admit.py best " ]]; then
        kill -TERM "$old"
        for k in {1..20};do
            test ! -d "/proc/$old" && break
            sleep 1
        done
    fi
    if test -r "/proc/$old/cmdline" && tr '\0' ' ' < "/proc/$old/cmdline" | grep -q 'admit.py best';then exit 2;fi
fi
exec env FE76_CPUS=14,15 bash ws.sh admit tenrun

