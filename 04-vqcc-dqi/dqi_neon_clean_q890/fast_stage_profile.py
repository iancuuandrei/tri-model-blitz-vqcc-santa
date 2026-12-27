# SPDX-License-Identifier: Apache-2.0
"""Fast quantum-stage profiler for clean-source QV2 m4 (skipping 40M-op classical selector!).
Measures exact static Toffolis and peak live qubits for EVERY stage:
  initial_map, extract_fwd, endnode_fwd, synthesis_fwd, convert_fwd, finish_fwd,
  scan (exact formula: 4025*11=44275 static), finish_ret, convert_ret, synthesis_ret,
  endnode_ret, extract_ret, final_map, PLUS call counts of every key arithmetic primitive!
"""
import json, os, shutil, sys, time
from pathlib import Path

CLEAN = Path("/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_clean_q890/clean_src")
SYED_SRC = CLEAN / "syed_v12/dqi_source/src"
QV2 = CLEAN / "qv2_overlay"
OUT = Path("/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_clean_q890/profile_run")
OUT.mkdir(parents=True, exist_ok=True)

# Mirror frozen_entry.py's EXACT overlay setup without touching /tmp or external dirs!
# Build a private code/ copy inside OUT/code so patches don't mutate clean_src!
CODE = OUT / "code"
if CODE.exists():
    shutil.rmtree(CODE)
shutil.copytree(QV2 / "tools/dqi_pair_v12", CODE)

# Prepare the exact overlay chain from frozen_entry.py -> terminal_jet_latest.py -> build_fused_rank62.py -> ...
# Let's check what patches frozen_entry applies to CODE/component.py, CODE/confluent_ext.py, CODE/endnode.py!
sys.path.insert(0, str(SYED_SRC / "controller_work/after_v3/integration_v7"))
os.chdir(SYED_SRC)
import v7_pipeline as V7
V7.configure()

import kickmix as km
print("v7_pipeline configured cleanly!", flush=True)
