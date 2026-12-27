#!/usr/bin/env python3
"""Apply clean-source Lane A (affine last DIV2 carry, -2 Tof) + Lane I (w8 S-dial, -1 Tof -2 T)
to our clean-source V155+norm_p1free circuit, then run our exact 3,133,452-input HiGHS LP refit!"""
import os
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

WORK = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_v155_q35_tools")
TOOLS = WORK / "v155_src/tools"
sys.path.insert(0, str(TOOLS))
import invsqrt_lib as lib

in_kmx = WORK / "post_cap39_p1free/s5_hop_tfold.kmx"
mid_kmx = WORK / "m1_q39_laneAI_raw.kmx"
mid_kmb = WORK / "m1_q39_laneAI_raw.kmb"
out_kmb = WORK / "m1_q39_laneAI_lp.kmb"

header, ops = lib.parse_kmx(str(in_kmx))
print(f"Loaded {in_kmx}: {len(ops)} ops", flush=True)

# 1. Lane A: replace the exact last DIV2 carry MAJ (CCX q25 q21 q32 -> CX q32 q31, forward + undo) with CX q25 q31!
ops1 = []
laneA_hits = 0
i = 0
while i < len(ops):
    cur = ops[i]
    if cur == ("CCX", (25, 21, 32), None, None, None) and i + 8 <= len(ops):
        body = ops[i:i + 8]
        m = body[6][2]
        expected = [
            cur,
            ("CX", (25, 32), None, None, None),
            ("CX", (21, 32), None, None, None),
            ("CX", (32, 31), None, None, None),
            ("CX", (21, 32), None, None, None),
            ("CX", (25, 32), None, None, None),
            ("HMR", (32,), m, None, None),
            ("CZ", (25, 21), None, m, None),
        ]
        if body == expected:
            assert sum(m == op[2] or m == op[3] for op in ops) == 2
            ops1.append(("CX", (25, 31), None, None, None))
            laneA_hits += 1
            i += 8
            continue
    ops1.append(cur)
    i += 1
print(f"Lane A replacements: {laneA_hits} (expected 2)", flush=True)
assert laneA_hits == 2

# 2. Lane I: replace the 12-op w8 T-gadget in END and insert the 5-op S-dial right after CCX q33 q1 q24; X q1 in NORM!
# Find w8 T-gadget by pattern: Z_POW q6 (0.25+eps); CX q24 q23; CCX q23 q28 q21; CX q24 q23; Z_POW q21 0.25; CX q21 q6; Z_POW q6 1.75; CX q21 q6; HMR q21 bm; CX q24 q23; CZ q23 q28 if bm; CX q24 q23
w8_idx = None
for j in range(len(ops1) - 12):
    if (ops1[j][0] == "Z_POW" and ops1[j][1] == (6,) and ops1[j][4] > Fraction(1, 4) and ops1[j][4] < Fraction(1, 3)
        and ops1[j + 1] == ("CX", (24, 23), None, None, None)
        and ops1[j + 2] == ("CCX", (23, 28, 21), None, None, None)
        and ops1[j + 4] == ("Z_POW", (21,), None, None, Fraction(1, 4))
        and ops1[j + 6] == ("Z_POW", (6,), None, None, Fraction(7, 4))
        and ops1[j + 8][0] == "HMR" and ops1[j + 8][1] == (21,)):
        w8_idx = j
        break
assert w8_idx is not None, "w8 T-gadget not found!"
ang_old = ops1[w8_idx][4]
ang_new = (ang_old - Fraction(1, 4)) % 2

# Find NORM cut: right after CCX q33 q1 q24; X q1 (when q24 = Q_11, q32 = P_9, q33 = P_10!)
norm_cut = None
for j in range(100, 200):
    if ops1[j] == ("CCX", (33, 1, 24), None, None, None) and ops1[j + 1] == ("X", (1,), None, None, None):
        norm_cut = j + 2
        break
assert norm_cut is not None, "NORM cut not found!"
print(f"Lane I: norm_cut={norm_cut}, w8_idx={w8_idx}", flush=True)

dial_ops = [
    ("CX", (32, 24), None, None, None),
    ("CX", (33, 24), None, None, None),
    ("Z_POW", (24,), None, None, Fraction(1, 2)),
    ("CX", (33, 24), None, None, None),
    ("CX", (32, 24), None, None, None),
]
ops2 = ops1[:norm_cut] + dial_ops + ops1[norm_cut:w8_idx] + [("Z_POW", (6,), None, None, ang_new)] + ops1[w8_idx + 12:]
lib.write_kmx(str(mid_kmx), header, ops2)
print(f"Wrote {mid_kmx} ({len(ops2)} ops)", flush=True)

# Convert kmx -> kmb via fast kickmix CLI in WSL
wsl_in = "/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_v155_q35_tools/m1_q39_laneAI_raw.kmx"
wsl_mid = "/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_v155_q35_tools/m1_q39_laneAI_raw.kmb"
wsl_out = "/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_v155_q35_tools/m1_q39_laneAI_lp.kmb"
subprocess.run(["wsl", "/mnt/d/tri-model-blitz/00-alphaevolve-arena/sota_infra/bin/kickmix", "kmx2kmb", "--in", wsl_in, "--out", wsl_mid], check=True)

# Run our exact 3,133,452-input HiGHS LP refitter!
sys.path.insert(0, str(WORK))
import exact_lp_refit as LP
LP.refit_kmb(mid_kmb, out_kmb)

# Verify on vqk!
subprocess.run(["wsl", "/mnt/d/tri-model-blitz/00-alphaevolve-arena/sota_infra/bin/vqk", "verify", "invsqrt", wsl_out, "--shots-per-x", "1", "--threads", "2"], check=True)
