"""Apply qv2_m4 frozen_entry patches to /tmp/dqi_neon_m4/build/code without launching build_np.py, then run exact stage profiler."""
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

WORK = Path("/tmp/dqi_neon_m4")
BUILD = WORK / "build"
REPO = WORK / "repo"
KIT = REPO / "runs/20261119T035200Z-dqi-split-finish/jet_terminal17_kit"
OUT = Path("/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_infotheory_adaptive")

# 1. Intercept subprocess.run inside build_whole_aligned so frozen_entry applies ALL patches to build/code/*
#    and stops right before invoking build_np.py!
orig_run = subprocess.run
def stop_before_build_np(cmd, *args, **kw):
    cmd_str = " ".join(map(str, cmd)) if isinstance(cmd, (list, tuple)) else str(cmd)
    if "build_np.py" in cmd_str:
        print(f"Intercepted build_np.py launch cleanly: {cmd_str}", flush=True)
        raise SystemExit(0)
    return orig_run(cmd, *args, **kw)

subprocess.run = stop_before_build_np

# Run frozen_entry.py in-process up to build_np.py
sys.argv = [
    str(KIT / "frozen_entry.py"),
    "--src", str(BUILD / "src"),
    "--official", str(REPO / "official/2026-10-27"),
    "--out", str(BUILD),
]
try:
    exec(compile((KIT / "frozen_entry.py").read_text(), str(KIT / "frozen_entry.py"), "exec"),
         {"__name__": "__main__", "__file__": str(KIT / "frozen_entry.py")})
except SystemExit as e:
    if e.code not in (0, None):
        raise

# Also extract dqi_source_zip into BUILD/conf_build once
cb = BUILD / "conf_build"
shutil.rmtree(cb, ignore_errors=True)
cb.mkdir(parents=True)
with zipfile.ZipFile(BUILD / "src/dqi_source_zip") as z:
    z.extractall(cb)
ROOT = cb / "dqi_source/src"
off = ROOT / "pro1_controller_bundle/1_task/official"
off.mkdir(parents=True, exist_ok=True)
shutil.copy(REPO / "official/2026-10-27/kickmix/kickmix.so", off / "kickmix.so")
vdir = ROOT / "pro1_controller_bundle/1_task/verifiers/dqi"
vdir.mkdir(parents=True, exist_ok=True)
shutil.copy(REPO / "official/2026-10-27/verifiers/dqi/verify_submission_dqi.py", vdir / "verify_submission_dqi.py")

print("Patched /tmp/dqi_neon_m4/build/code & extracted conf_build! Now running profile_qv2_stages.py ...", flush=True)
subprocess.run = orig_run
# Run profile_qv2_stages.py in a clean child process so sys.modules/globals are spotless!
r = subprocess.run([sys.executable, "-u", str(OUT / "experiments/profile_qv2_stages.py")], check=False)
sys.exit(r.returncode)
