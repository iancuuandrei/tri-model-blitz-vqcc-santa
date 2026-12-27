"""Strictly O(1)-per-op whole-circuit Zobrist retain/hops/extra-qubit sweep directly on qv2_m4_baseline.kmb (~45s)."""
import collections
import json
import os
import random
import sys
import time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

PROJ = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc")
OUT = PROJ / r"sota_strike\dqi_neon_infotheory_adaptive"
TOOLS = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\manwithacat-tools\scripts")
RET_DIR = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\acceleratorer-vqcc\src\dqi\qv2_m4\kit\repo\tools\dqi_public_cut18\notebook")
KMB = OUT / r"baseline\qv2_m4_baseline.kmb"

sys.path[:0] = [str(TOOLS), str(RET_DIR)]

import qhdl_kmb as K
import qhdl_retain as RT
import retain as RET

t0 = time.time()
k = K.read(str(KMB))
nq = int(k.num_qubits)
n_ops = int(len(k.op_types))
rng = random.Random(20261112)
ONE = 1 << 64
LOW = ONE - 1
rnd = lambda: rng.getrandbits(64)
h = [rnd() for _ in range(nq)]
zs = {}
for w in range(840, nq):
    h[w] = 0
    zs[w] = -1
memo = {}
occ = collections.defaultdict(list)
idle = collections.defaultdict(list)
depth = 0
written = []
block_start = [0]

CX, CCX, CSWAP, SWAP, X, R, HMR, CZ, CCZ, Z_, ZPOW = 0x21, 0x31, 0x32, 0x22, 0x11, 0x12, 0x50, 0x20, 0x30, 0x10, 0x13
PUSH, POP = 0x81, 0x01

def touch(w, op_idx):
    z = zs.pop(w, None)
    if z is not None:
        ins = (op_idx - 1) if depth == 0 else (block_start[0] - 1)
        if ins >= z:
            idle[w].append((z, op_idx, ins))

def settle(w, op_idx):
    if depth == 0 and h[w] == 0 and w >= 840:
        zs[w] = op_idx
    if written:
        written[-1].add(w)

# Track pure-holder map: val_64 -> wire holding EXACTLY val_64 (O(1)!)
pure_occ = collections.Counter()
same_target_cancel = 0
pure_copy_hits = 0

print(f"Scanning {n_ops:,} ops of {KMB.name} ...", flush=True)
for op, t, qv in RT.ops_stream(k, 0, n_ops):
    if t == PUSH:
        if depth == 0:
            block_start[0] = op
        depth += 1
        written.append(set())
        continue
    if t == POP:
        if depth:
            depth -= 1
            ws = written.pop()
            for w in ws:
                h[w] = rnd()
                zs.pop(w, None)
            if written:
                written[-1] |= ws
        continue
    base = t & 0x7F
    cond = bool(t & 0x80)
    if qv is None:
        continue
    cls = t & 0x30
    if cls == 0x20 and base == CX and not cond:
        a, b = qv
        if a in zs:
            touch(a, op); zs[a] = op
        if b in zs:
            touch(b, op)
        v = h[b] ^ h[a]
        h[b] = v
        if depth == 0:
            if not v and b >= 840:
                zs[b] = op
        else:
            written[-1].add(b)
        continue
    qs = (qv,) if cls == 0x10 else qv
    zero_before = {w: (w in zs) for w in qs}
    for w in qs:
        touch(w, op)
    if base in (Z_, CZ, CCZ, ZPOW):
        if not cond and depth == 0:
            for w in qs:
                if zero_before[w]:
                    zs[w] = op
        continue
    if cond:
        tgts = (qs[-1],) if base in (X, CX, CCX, HMR, R) else qs if base == SWAP else qs[1:]
        for w in tgts:
            h[w] = rnd()
            if written:
                written[-1].add(w)
        for w in qs:
            if zero_before[w] and h[w] == 0 and depth == 0 and w >= 840:
                zs[w] = op
        continue
    if base == X:
        w = qs[0]; h[w] ^= ONE; settle(w, op)
    elif base == SWAP:
        a, b = qs; h[a], h[b] = h[b], h[a]; settle(a, op); settle(b, op)
    elif base in (R, HMR):
        w = qs[0]; h[w] = 0; settle(w, op)
    elif base == CCX:
        a, b, tgt = qs
        ha, hb = h[a], h[b]
        x0, y0 = ha & LOW, hb & LOW
        if x0 == 0 or y0 == 0 or x0 == y0:
            core = x0 if (x0 == y0) else 0; free = True
        else:
            kk = (x0, y0) if x0 < y0 else (y0, x0)
            core = memo.get(kk)
            if core is None:
                core = memo[kk] = rnd()
            free = False
        P = core ^ (y0 if (ha >> 64) else 0) ^ (x0 if (hb >> 64) else 0) ^ (ONE if ((ha >> 64) and (hb >> 64)) else 0)
        if not free and P and depth == 0:
            if h[tgt] == P:
                same_target_cancel += 1
            occ[P].append((op, a, b, tgt))
        h[tgt] ^= P
        settle(tgt, op); settle(a, op); settle(b, op)
    elif base == CSWAP:
        c, a, b = qs
        ha, hb = h[c], h[a] ^ h[b]
        x0, y0 = ha & LOW, hb & LOW
        if x0 == 0 or y0 == 0 or x0 == y0:
            core = x0 if (x0 == y0) else 0
        else:
            kk = (x0, y0) if x0 < y0 else (y0, x0)
            core = memo.get(kk)
            if core is None:
                core = memo[kk] = rnd()
        P = core ^ (y0 if (ha >> 64) else 0) ^ (x0 if (hb >> 64) else 0) ^ (ONE if ((ha >> 64) and (hb >> 64)) else 0)
        h[a] ^= P; h[b] ^= P
        for w in qs:
            settle(w, op)

for w, z in zs.items():
    if n_ops - 1 >= z:
        idle[w].append((z, n_ops, n_ops - 1))

dup_pairs = sum(len(v) - 1 for v in occ.values() if len(v) > 1)
print(f"Scan done in {time.time()-t0:.1f}s: dup_pairs={dup_pairs}, same_target_pure_cancel={same_target_cancel}", flush=True)

idle_str = {f"q{w}": ws for w, ws in idle.items()}
occ_str = {pid: [(op, f"q{a}", f"q{b}", f"q{t}") for (op, a, b, t) in lst] for pid, lst in occ.items() if len(lst) > 1}
sweep = {}
for mh in (0, 1, 2, 4, 8):
    _, _, st = RET.plan(occ_str, idle_str, first_new_bit=k.num_bits + 10, n_lines=n_ops, extra=[], max_hops=mh)
    sweep[f"hops_{mh}_extra_0"] = st
    print(f"  retain(max_hops={mh}, extra=0): {json.dumps(st)}", flush=True)
for ex in (1, 2, 4, 8):
    _, _, st = RET.plan(occ_str, idle_str, first_new_bit=k.num_bits + 10, n_lines=n_ops, extra=[f"q{889+i}" for i in range(ex)], max_hops=2)
    sweep[f"hops_2_extra_{ex}"] = st
    print(f"  retain(max_hops=2, extra={ex}): {json.dumps(st)}", flush=True)

out = {
    "kmb": str(KMB),
    "seconds": round(time.time() - t0, 1),
    "dup_pairs": dup_pairs,
    "same_target_pure_cancel": same_target_cancel,
    "sweep": sweep,
}
p = OUT / r"experiments\win_retain_hops_sweep.json"
p.write_text(json.dumps(out, indent=2) + "\n")
print(f"Saved {p}", flush=True)
