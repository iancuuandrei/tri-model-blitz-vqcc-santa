#!/usr/bin/env python3
"""Run V155 clean-source width step (early-retire + xpair + relabel) and inspect exact live wires at peaks."""
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

WORK = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_v155_q35_tools")
TOOLS = WORK / "v155_src/tools"

raw_kmx = WORK / "v155_cap39_raw.kmx"
early_kmx = WORK / "v155_cap39_early.kmx"
xpair_kmx = WORK / "v155_cap39_xpair.kmx"
relabel_kmx = WORK / "v155_cap39_relabel.kmx"

t0 = time.time()
print("=== 1. r63_inv_ghost_early.py ===", flush=True)
subprocess.run([sys.executable, "-B", str(TOOLS / "r63_inv_ghost_early.py"),
                str(raw_kmx), str(early_kmx), "q18,q19,q20,q21"], check=True)

print("=== 2. inv_i39_xpair.py ===", flush=True)
subprocess.run([sys.executable, "-B", str(TOOLS / "inv_i39_xpair.py"),
                str(early_kmx), str(xpair_kmx)], check=True)

print("=== 3. Static liveness analysis (exact per-op live count & peak wires) ===", flush=True)
# Compute static liveness directly from xpair_kmx (HMR/R kills wire; first touch births it; x reg alive at start/end)
lines = xpair_kmx.read_text().splitlines()
x_wires = set()
ops = []
for ln in lines:
    tok = ln.split()
    if not tok:
        continue
    if tok[0] == "APPEND_TO_REGISTER":
        x_wires.add(int(tok[1][1:]))
    elif tok[0] in ("REGISTER", "INFO_TAG") or tok[0].startswith("#"):
        continue
    else:
        ops.append(tok)

# Track last use of each wire before reset/end, and birth (first use after reset/start)
# Better: compute exact intervals where wire is live between reset/HMR and next touch!
# Note: in kickmix, a qubit starts at |0> (except x_wires), becomes live on first touch, and returns to |0> on HMR/R or uncompute!
# For quick exact check, run inv_i39_relabel.py (which uses Sim on all 3.13M inputs? Wait: check how fast relabel is!)
print(f"Total ops in xpair_kmx: {len(ops)}", flush=True)

# Fast exact interval check using 4096 random inputs (instant < 1s!) to see EVERY wire alive at EVERY peak!
import numpy as np
sys.path.insert(0, str(TOOLS))
import invsqrt_lib as L
import invsqrt_gen_circ as C

header, parsed_ops = L.parse_kmx(str(xpair_kmx))
parsed_ops = [op for op in parsed_ops if op[0] != "INFO_TAG"]
nq = 1 + max(q for op in parsed_ops for q in op[1])

rng = np.random.default_rng(42)
xs = np.unique(np.concatenate([
    np.arange(1, 257, dtype=np.uint64),
    np.arange(3133452 - 255, 3133453, dtype=np.uint64),
    rng.integers(1, 3133453, 4096, dtype=np.uint64),
]))
sims = [C.Sim(xs, nq, hmr="zero"), C.Sim(xs, nq, hmr="one"), C.Sim(xs, nq, hmr="rand", seed=1)]
macro, depth, start, wires = [], 0, None, set()
for i, op in enumerate(parsed_ops):
    if op[0] == "PUSH_CONDITION":
        if depth == 0:
            start, wires = i, set()
        depth += 1
    elif op[0] == "POP_CONDITION":
        depth -= 1
        if depth == 0:
            macro.append((start, i, wires))
    elif depth:
        wires |= set(op[1])
    else:
        macro.append((i, i, set(op[1])))

busy_from = {q: 0 for q in x_wires}
segs = []
for a, b, ws in macro:
    for q in ws:
        busy_from.setdefault(q, a)
    for sim in sims:
        sim.run(parsed_ops, a, b + 1)
    for q in ws:
        if all(not (sim.q[q].any() if hasattr(sim.q[q], "any") else sim.q[q]) for sim in sims):
            segs.append((q, busy_from.pop(q), b))
end = len(parsed_ops) - 1
for q, s in busy_from.items():
    segs.append((q, s, end))

# Compute live count per op and list peak runs
live_cnt = np.zeros(len(parsed_ops), dtype=np.int32)
for q, s, e in segs:
    live_cnt[s:e+1] += 1
peak = int(live_cnt.max())
print(f"Sampled-exact peak live width: {peak} (ops at peak: {int((live_cnt == peak).sum())}, at {peak-1}: {int((live_cnt == peak-1).sum())}, at {peak-2}: {int((live_cnt == peak-2).sum())})", flush=True)

# Print contiguous runs at >= 37
for thr in (39, 38, 37):
    idx = np.flatnonzero(live_cnt >= thr)
    if len(idx) == 0:
        print(f"Level >= {thr}: 0 ops")
        continue
    splits = np.where(np.diff(idx) > 1)[0] + 1
    runs = np.split(idx, splits)
    print(f"Level >= {thr}: {len(idx)} ops in {len(runs)} runs; top 5 longest runs:", flush=True)
    for r in sorted(runs, key=lambda a: -len(a))[:8]:
        op_mid = int(r[len(r)//2])
        alive = sorted([q for q, s, e in segs if s <= op_mid <= e])
        print(f"  ops {int(r[0])}..{int(r[-1])} (len {len(r)}, max={int(live_cnt[r].max())}) alive({len(alive)})={alive}")

# Relabel using first-fit colouring (fast!)
import inv_i39_relabel as RL
lab = RL.relabel(segs, x_wires, nq)
by_wire = {}
for (q, s, e), l in lab.items():
    by_wire.setdefault(q, []).append((s, e, l))
for v in by_wire.values():
    v.sort()

def label_at(q, i):
    for s, e, l in by_wire.get(q, []):
        if s <= i <= e:
            return l
    raise AssertionError((q, i))

new_ops = [(nm, tuple(label_at(q, i) for q in qs), bit, cond, ang) for i, (nm, qs, bit, cond, ang) in enumerate(parsed_ops)]
L.write_kmx(str(relabel_kmx), header, new_ops)
print(f"Relabelled to {1 + max(lab.values())} qubits -> {relabel_kmx} in {time.time()-t0:.1f}s", flush=True)
