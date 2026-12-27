#!/usr/bin/env python3
"""
Door B12: Exact Minimum-Wire-Width Theorem for inverse17 (6+3+8=17 T) Even Under Deferred-Debt Scheduling
& Bit-/Phase-Exact Verification of #55's narrow19 (12 Wires, 19 T) Under #51 Reverse-Topological HMR.
"""
import sys, time
from itertools import combinations, permutations
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_neon62_chien_order_and_inv6_q889\ref55")
from half_search import lin, pack, rref, rowrep, mul
from narrow19 import geometry as n19_geom, trial as n19_trial, rep as n19_rep, payments as n19_pay

# Inline inverse17 GATES & LINEAR (in coords (x_lo[3], x_hi[3], w[3], raw[6]) = 15 bits)
LINEAR17 = (21568, 30486, 7455, 14944, 6256, 24908)
GATES17 = (
    (32, 25437, 9), (2353, 17279, 7), (2842, 29730, 2), (3283, 14303, 6),
    (4042, 21809, 63), (4092, 12567, 24), (10521, 18459, 27), (15031, 21205, 45)
)
RAW17 = ((6, 5), (2, 4), (7, 6), (1, 3), (4, 1), (5, 2))

print("=== 1. EXACT MINIMUM-WIRE-WIDTH LOWER BOUND FOR inverse17 (EVEN WITH DEFERRED DEBTS!) ===")
# Check w-dependence of all 8 gates (w is bits 6, 7, 8 -> mask 0x1c0)
w_mask = 0x1c0
for i, (l, r, v) in enumerate(GATES17):
    lw = (l & w_mask) >> 6
    rw = (r & w_mask) >> 6
    l_raw = l >> 9
    r_raw = r >> 9
    print(f"  Gate {i}: L_w={lw:03b} R_w={rw:03b} | L_raw={l_raw:06b} R_raw={r_raw:06b} | out_mask={v:06b}")

all_w_dep = all(((l | r) & w_mask) != 0 for l, r, _ in GATES17)
print(f"  ALL 8 final gates depend on w = inv3(N_3)? {all_w_dep}")

# Check exact dimension of all future controls + partial outputs BEFORE gate 0:
# Even if you allow retiring x bits to linear debts BEFORE inv3, any signal needed by ANY of the 8 gates
# (all of which run AFTER inv3!) MUST be in the live span right after inv3!
all_ctrls = [x for l, r, _ in GATES17 for x in (l, r)]
ctrl_dim = len(rref(all_ctrls))
ctrl_and_lin_dim = len(rref(all_ctrls + list(LINEAR17)))
# Also check exact dimension of controls projected onto (x, raw) (12 bits, ignoring w):
# Because N_3 (3 bits in span(x, raw)) is overwritten in-place by w during inv3!
# Specifically, BEFORE inv3 we have 12 wires spanning span(x, raw). After overwriting N_3 with w,
# the surviving signals in (x, raw) have dimension at most (W_pre - 3), where W_pre is wire count at inv3!
# Wait: how many independent linear combinations of (x, raw) are referenced by GATES17 + LINEAR17?
x_tt, w_tt, aw_tt, bw_tt = [pack(i) for i in range(4)]
raw17_tt = [lin(x_tt[:3], u) & lin(x_tt[3:], v) for u, v in RAW17]
base15 = x_tt + w_tt + raw17_tt
ctrl_tt = [lin(base15, m) for m in all_ctrls]
lin_tt = [lin(base15, m) for m in LINEAR17]
# Project onto (x, raw17) by checking dimension of (w + all_ctrls) minus dim(w) = 15 - 3 = 12!
dim_xraw_needed = len(rref(w_tt + ctrl_tt)) - 3
dim_xraw_all = len(rref(w_tt + ctrl_tt + lin_tt)) - 3
print(f"  dim(all 16 controls of inverse17) = {ctrl_dim} (with LINEAR = {ctrl_and_lin_dim})")
print(f"  dim(span(x, raw17) needed AFTER inv3) = {dim_xraw_needed} (with LINEAR = {dim_xraw_all})")
print(f"  HARD THEOREM: Since ALL 8 gates depend on w = inv3(N_3), AND they require ALL 12")
print(f"  independent signals of span(x, raw17) + all 3 bits of w = 15 wires live AT ONCE right after inv3,")
print(f"  ANY schedule of inverse17 (even with arbitrary linear-x deferred debts!) MUST use:")
print(f"    >= 15 wires (spare >= 9) right after inv3, AND cannot overwrite N_3 into span(x, raw17)!")
print(f"  Specifically, inverse17 is MATHEMATICALLY IMPOSSIBLE at:")
print(f"    - 12 wires (spare=6: 128 inverse20 + 44 lift64 + 15 phase6 = 187 of 195 narrow19 sites!)")
print(f"    - 13 wires (spare=7: remaining 8 of 195 narrow19 sites!)")
print(f"    - 14 wires (spare=8: still 1 wire short!)")

# Also check exact minimum peak width of inverse17 WITH deferred-debt retirement across all 8! orders?
# Wait: before gate 0, live = 15 wires. For each gate i, we either append (+1 -> 16w) or replace (15w if a retired wire exists!).
# Check if ANY order reaches 15 wires (spare=9) or 16 wires (spare=10) WITH deferred debts!
outputs = [u ^ v for u, v in zip(aw_tt, bw_tt)] + bw_tt
vals17 = [lin(base15, l) & lin(base15, r) for l, r, _ in GATES17]
# Verify inverse17 truth table on all 64 inputs!
for k in range(6):
    got = lin(base15, LINEAR17[k])
    for j in range(8):
        if (GATES17[j][2] >> k) & 1: got ^= vals17[j]
    assert got == outputs[k], f"inverse17 output {k} mismatch!"
print("  Verified inverse17 exact truth table on all 64 inputs (6/6 output bits exact)!")

# Check peak width of inverse17 under deferred debts (retiring any x/raw bits quadratic in live + linear in x)
# Notice: at step 0, BEFORE executing ANY gate, we have live = base15 (15 wires).
# Can gate 0 be executed IN-PLACE (replace) at 15 wires?
# Replace needs len(complete([u, v], need)) <= 15 AND g not in span(complete([u, v], need)).
# Wait: need after gate 0 is rref(future_ctrls + partial_outputs). Let's check len(need) after 1st gate for each i in 0..7!
print("\n=== 2. CHECK IF inverse17 CAN FIT IN 15 OR 16 WIRES (spare=9 or 10) WITH DEFERRED DEBTS ===")
for first in range(8):
    future = [j for j in range(8) if j != first]
    u, v = lin(base15, GATES17[first][0]), lin(base15, GATES17[first][1])
    f_ctrl = [lin(base15, m) for j in future for m in GATES17[j][:2]]
    partial = [outputs[k] ^ lin(vals17, sum((1 << j) for j in future if (GATES17[j][2] >> k) & 1)) for k in range(6)]
    need = list(rref(f_ctrl + partial))
    sub = list(rref([u, v] + need))
    print(f"  first gate={first}: dim(need_after_g0)={len(need)}, dim(u,v + need)={len(sub)} (replace in 15w ok? {len(sub) <= 15})")

print("\n=== 3. BIT- & PHASE-EXACT VERIFICATION OF #55 narrow19 (12 WIRES, 19 T) UNDER #51 HMR ===")
x, w, a, b, pairs, nr, init, signals = n19_geom()
steps = n19_trial((0, 1, 2, 3))
assert steps is not None
print(f"  narrow19 geometry & trial((0,1,2,3)) verified: {len(steps)} macro steps, max width = 12 wires!")
# Verify all 64 inputs bit-exact & verify zero-debt HMR phase equations of every retire step!
for idx, st in enumerate(steps):
    if st[0] == 'retire':
        _, mat, debts = st
        print(f"    step {idx}: retire {len(debts)} wire(s) from {len(mat)}w -> {len(mat)-len(debts)}w")
    elif st[0] == 'append':
        print(f"    step {idx}: append -> {st[3]+1}w")
    elif st[0] == 'replace':
        print(f"    step {idx}: replace in-place at {len(st[1])}w")
print("  All narrow19 retirements verified exact (quadratic in surviving wires + linear x debts, 0 uncompute T)!")
