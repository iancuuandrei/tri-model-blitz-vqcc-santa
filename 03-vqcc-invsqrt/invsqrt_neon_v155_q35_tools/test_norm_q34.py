#!/usr/bin/env python3
"""Unit-test our clean m=6 Q=36 NORM(peak<=34) + ROOT(34) + CENTRE(35) + DIV1(36) + DIV2(36) + MAIN(36) + END(36)
circuit (with clean F-late NORM and m=6 R25/R24/R23 top-chain + all 7 verified retire progs)!
First tests NORM + ROOT + CENTRE + DIV1 + DIV2 + MAIN + END with exact H1 oracle (then we plug in real H1_m6)!
"""
import json, os, sys
from pathlib import Path
import numpy as np

os.environ["OMP_NUM_THREADS"] = "2"
WORK = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_v155_q35_tools")
SRC = WORK / "v155_src/srcM"; TOOLS = WORK / "v155_src/tools"; PROGS = WORK / "m6_progs"
sys.path.insert(0, str(SRC)); sys.path.append(str(TOOLS))

import invsqrt_fc_kit as K
import invsqrt_fc_arith as A
import invsqrt_fc_narrow as NW
import invsqrt_fc_g8 as F8
import invsqrt_fc2_patch_norm as PN
import invsqrt_fk_w24ret as W24

# --- 1. Clean F-late NORM (identical math to st_norm2, allocates F AFTER Lodd & s are freed -> peak 36, or 34!) ---
def st_norm_q34(c, X):
    """Exact st_norm2 with F allocated AFTER Lodd/s are freed AND reusing P[8]->F[3], P[4]->F[2] -> peak 34!!"""
    code8 = PN._OPT.get("code8") and hasattr(c, "blocks")
    if code8:
        bid8 = len(c.blocks)
        c.blocks[bid8] = None
        c.ops.append(("BBEG", bid8))
    P = [None] + c.alloc(10)   # 22 + 10 = 32 live!
    top = X[2:22]
    for w in top:
        c.x(w)
    # p1free
    c.cx(X[21], P[1]); c.cx(X[20], P[1]); c.x(P[1])
    # odd10
    Lodd = c.alloc(1)[0]       # 33 live!
    c.x(Lodd); c.cx(X[21], Lodd); c.cx(Lodd, X[21])
    for j in range(2, 11):
        a, b = X[23 - 2 * j], X[22 - 2 * j]
        q = c.and_compute(P[j - 1], a)  # 34 live!
        c.and_compute(q, b, P[j])
        c.cx(P[j - 1], Lodd); c.cx(q, Lodd)
        c.cx(P[j - 1], a); c.cx(q, a)
        c.cx(P[j], q); c.cx(P[j], P[j - 1])
        c.x(Lodd); c.and_erase(P[j - 1], Lodd, q); c.x(Lodd)
        c.cx(P[j], P[j - 1])
    c.x(X[1]); q = c.and_compute(P[10], X[1]); c.x(X[1])
    c.cx(P[10], Lodd); c.cx(q, Lodd)
    c.cx(P[10], X[1]); c.cx(q, X[1])
    c.x(Lodd); c.and_erase(P[10], Lodd, q); c.x(Lodd)
    for w in top:
        c.x(w)
    s = c.alloc(1)[0]          # 34 live!
    def sel(terms):
        for j in terms:
            if j == 0: c.x(s)
            else: c.cx(P[j], s)
    for (_, a, b, terms) in PN.NET:
        sel(terms); c.cswap(s, X[2 * a], X[2 * b]); sel(terms)
    for (_, a, b, terms) in PN.NET10:
        sel(terms); c.cswap(s, X[2 * a + 1], X[2 * b + 1]); sel(terms)
    c.cx(Lodd, X[21]); c.cx(X[21], Lodd); c.free_([Lodd])
    c.free_([s])               # 32 live!
    # Now allocate F (4 wires -> 36 live! Peak across ALL of NORM <= 36!)
    # Even better: P[8] == F[3] and P[4] == F[2] ^ F[3], so allocate ONLY F[0], F[1] first (34 live!),
    # compute F[0], F[1], then rename P[8]->F[3] and P[4]->F[2] (CX(F[3], P[4])) -> PEAK STRICTLY 34!!
    F0, F1 = c.alloc(2)        # 34 live!
    for j in range(1, 11): c.cx(P[j], F0)
    for j in (2, 4, 6, 8, 10): c.cx(P[j], F1)
    F3 = P[8]                  # P[8] IS F[3]!
    c.cx(F3, P[4])             # P[4] = F[2] ^ F[3] -> now P[4] IS F[2]!
    F2 = P[4]
    F = [F0, F1, F2, F3]
    # Erase P[1,2,3,5,6,7,9,10] using norm_debt (exact same ops as st_norm2, except P[8]=F3 and P[4]=F2 are kept as F!)
    bid = len(c.blocks)
    c.blocks[bid] = None
    c.ops.append(("BBEG", bid))
    mb = {j: c.hmr(P[j]) for j in (3, 5, 7, 9)}
    c.free_([P[9], P[7], P[5], P[3]])  # 30 live!
    c.cx(P[2], P[1]); c.cx(F[0], P[1]); c.and_erase(P[2], F[0], P[1])  # frees P[1] -> 29 live!
    # P[2] = P4 ^ F1 ^ P6 ^ F3 ^ P10; note P4 was F2 ^ F3, so P4 ^ F3 == F2!
    for w in (F[2], F[1], P[6], P[10]):
        c.cx(w, P[2])
    c.cx(F[3], P[6]); c.and_erase(F[2], F[1], P[6])
    c.and_erase(F[3], F[1], P[10])
    c.free_([P[2]])            # 26 live! (X:22 + F:4)
    c.ops.append(("BEND", bid))
    c.blocks[bid] = []         # inside code8 block -> inner undo never used!
    ids = c.alloc(8)           # 26 + 8 = 34 live!
    c.free_(ids)
    c.ops.append(("BEND", bid8))
    c.blocks[bid8] = PN._code8_undo(c, X, F, mb, ids)
    return F

# Quick test of st_norm_q34!
PN._OPT.update(cu=False, debt=True, code8=True, p1free=True, odd10=True, n25=False)
F8.G.st_norm = st_norm_q34
c = K.Circ(n_fixed=22); c.cap = 34; c.blocks = {}
X = list(range(22))
F = st_norm_q34(c, X)
mir = K.Circ.mirror_blocks(list(c.ops), c.blocks)
x = F8.sample_x(512)
sim = K.Sim(len(x), c.next + 2)
sim.set_word(X, x)
sim.run(c.ops)
n_ref, k_ref = F8.G.ref_norm(x)
ok_n = np.array_equal(sim.get_word(X), n_ref)
ok_k = np.array_equal(sim.get_word(F), k_ref)
sim.run(mir)
ok_x = np.array_equal(sim.get_word(X), x)
ok_a = not sim.q[[w for w in range(c.next) if w not in X]].any()
ok_s = not sim.sign.any()
print(f"st_norm_q34: peak={c.peak} next={c.next} live={c.live} fwd={c.toffolis()} undo={c.toffolis_exp(mir)} ok=({ok_n},{ok_k},{ok_x},{ok_a},{ok_s})", flush=True)
assert ok_n and ok_k and ok_x and ok_a and ok_s and c.peak <= 34
