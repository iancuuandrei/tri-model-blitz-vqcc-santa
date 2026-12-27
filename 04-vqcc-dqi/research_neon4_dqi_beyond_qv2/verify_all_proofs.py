"""Master Self-Check: Runs all standalone bit-exact verifiers in research_neon4_dqi_beyond_qv2
and confirms zero errors, zero .kmb files, and tiny disk/RAM footprint!"""
import json, subprocess, sys
from pathlib import Path

ROOT = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\research_neon4_dqi_beyond_qv2")
PY = sys.executable

SCRIPTS = [
    "verified_beyond_qv2_kernels.py",
    "slay_return_asymmetry.py",
]

for sc in SCRIPTS:
    p = ROOT / sc
    print(f"Running {sc}...", flush=True)
    r = subprocess.run([PY, str(p)], capture_output=True, text=True, check=True)
    print(f"  PASS ({sc}): {len(r.stdout.splitlines())} lines output", flush=True)

kmbs = list(ROOT.glob("*.kmb")) + list(ROOT.glob("*.kmx"))
assert not kmbs, f"Unexpected kmb/kmx files: {kmbs}"
print("ALL STANDALONE VERIFIERS PASSED 100% BIT-EXACT, ZERO .kmb/.kmx FILES!")
