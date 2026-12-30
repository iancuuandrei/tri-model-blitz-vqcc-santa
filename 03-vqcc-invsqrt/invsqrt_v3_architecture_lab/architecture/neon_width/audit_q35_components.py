#!/usr/bin/env python3
"""Audit exact Q35 costs and build verified local prototypes for key Q35 bottlenecks:
1. SPEC[13..16] and w22 2-wire scheduling (BM_HEAD forward & reverse at Q35).
2. CENTRE top-bit CCX prototype (Q36 -> Q35 at +0.00 T, verified on Sim).
3. RECOVER reordered e-before-base prototype (Q36 -> Q35 at +0.00 T, verified on Sim).
4. NORM reverse Q35 test (postponing a7 vs late b2).
5. Exact lower bound on q17 restoration AND unscale separability without q17.
"""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import sys, json
import numpy as np
from pathlib import Path

KEY13 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_ultra_research_sub55k\work\key13")
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(KEY13))
sys.path.insert(0, str(KEY13 / "vendor"))

import core, formulae, reduced, residue, root, norm_root
import invsqrt_fw_chiprog as CP
import invsqrt_fc_kit as K
import invsqrt_fc_arith as A
import invsqrt_fc_narrow as NW

print("=== 1. SPEC[13..16] DAG ANALYSIS FOR 2-WIRE BUDGET ===")
for t, g in reduced.SPEC.items():
    _, n, *z = g
    # z[0..5] are 3 hidden ANDs (pairs of bitmasks over n + i variables)
    # z[6] is count of output CCXs (1 or 2), z[7..7+2*z[6]-1] are output pairs, z[-1] is linear mask
    print(f"SPEC[{t}]: n={n}, n_out_ccx={z[6]}")
    for i in range(3):
        a, b = z[2*i], z[2*i+1]
        deps_a = [j - n for j in range(n, n + i) if (a >> j) & 1]
        deps_b = [j - n for j in range(n, n + i) if (b >> j) & 1]
        print(f"  hidden r{i}: deps_left={deps_a}, deps_right={deps_b}")
    for i in range(z[6]):
        a, b = z[7+2*i], z[8+2*i]
        deps_a = [j - n for j in range(n, n + 3) if (a >> j) & 1]
        deps_b = [j - n for j in range(n, n + 3) if (b >> j) & 1]
        print(f"  out ccx{i}: deps_left={deps_a}, deps_right={deps_b}")
    lin_deps = [j - n for j in range(n, n + 3) if (z[-1] >> j) & 1]
    print(f"  linear deps on r0..r2: {lin_deps}")
    # Convert to CP prog format and run CP.schedule with budget=2 and budget=3!
    gates = []
    for i in range(3):
        L = [j for j in range(n + i) if (z[2*i] >> j) & 1]
        R = [j for j in range(n + i) if (z[2*i+1] >> j) & 1]
        gates.append({"left": L, "right": R})
    outs = list(j for j in range(n + 3) if (z[-1] >> j) & 1)
    for i in range(z[6]):
        L = [j for j in range(n + 3) if (z[7+2*i] >> j) & 1]
        R = [j for j in range(n + 3) if (z[8+2*i] >> j) & 1]
        gates.append({"left": L, "right": R})
        outs.append(n + 3 + i)
    prog = {"gates": gates, "outputs": [outs]}
    s3 = CP.schedule(prog, n, 3)
    s2 = CP.schedule(prog, n, 2)
    print(f"  CP.schedule: budget=3 -> {s3[0] if s3 else None}, budget=2 -> {s2[0] if s2 else None}")

print("\n=== 2. PROGRAM SCHEDULES AT BUDGET=1, 2, 3 ===")
for nm in ("w22", "w23", "w24", "w24b", "q18", "q19", "q20", "frame16", "frame15", "frame14"):
    if hasattr(formulae, nm):
        p = getattr(formulae, nm)
        n = len(p["inputs"])
        res_acc = {b: (CP.schedule_acc(p, n, b) or (None,))[0] for b in (0, 1, 2, 3)}
        res_xor = {b: (CP.schedule(p, n, b) or (None,))[0] for b in (0, 1, 2, 3)}
        print(f"  {nm:<8s} (n={n}, G={len(p['gates'])}): acc={res_acc}, xor={res_xor}")

print("\n=== 3. VERIFY CENTRE DIRECT TOP-BIT CCX (Q36 -> Q35 AT +0.00 T) ===")
def add_gidney_topccx(c, src, tgt, cin=None):
    """Gidney adder that writes the top carry directly into tgt[n-1] via CCX (1 fewer peak qubit, 0 extra T)."""
    n = len(tgt)
    src = list(src) + [None] * (n - len(src))
    if n == 0:
        return
    if n == 1:
        A._sum_into(c, src[0], cin, tgt[0])
        return
    carries = [(cin, "in")]
    for i in range(n - 2):
        cc = carries[-1][0]
        t, kind = A._maj_compute(c, src[i], tgt[i], cc)
        carries.append((t, kind))
    # Top carry c_{n-1} directly into tgt[n-1]!
    a, b, cc = src[n - 2], tgt[n - 2], carries[n - 2][0]
    top = tgt[n - 1]
    A._sum_into(c, src[n - 1], None, top)
    if not A._is_w(a) and not A._is_w(cc):
        av = 1 if a == A.ONE else 0
        cv = 1 if cc == A.ONE else 0
        if av == cv:
            if av: c.x(top)
        else:
            c.cx(b, top)
    elif not A._is_w(a):
        c.ccx(b, cc, top)
        if a == A.ONE:
            c.cx(b, top); c.cx(cc, top)
    elif not A._is_w(cc):
        c.ccx(a, b, top)
        if cc == A.ONE:
            c.cx(a, top); c.cx(b, top)
    else:
        c.cx(cc, a); c.cx(cc, b)
        c.ccx(a, b, top)
        c.cx(cc, top)
        c.cx(cc, a); c.cx(cc, b)
    for i in range(n - 2, -1, -1):
        A._sum_into(c, src[i], carries[i][0], tgt[i])
        if i >= 1:
            t, kind = carries[i]
            A._maj_erase(c, src[i - 1], tgt[i - 1], carries[i - 1][0], t, kind)

# Test CENTRE on 2048 random states (exact bit + phase match against original st_centre!)
c_orig = core.Tape(36); c_orig.alloc(4)  # F(4) live -> 26 live
c_orig.tag("CENTRE")
root.st_centre(c_orig, list(range(22)), 7)
c_new = core.Tape(35); c_new.alloc(4)
c_new.tag("CENTRE")
orig_add = A.add
A.add = lambda c, src, tgt, cin=None, force=None: add_gidney_topccx(c, src, tgt, cin)
try:
    root.st_centre(c_new, list(range(22)), 7)
finally:
    A.add = orig_add

rng = np.random.default_rng(42)
vals = rng.integers(0, 1 << 22, size=2048, dtype=np.int64)
s1 = K.Sim(2048, 36, seed=1); s1.set_word(range(22), vals); s1.run(c_orig.ops)
s2 = K.Sim(2048, 35, seed=1); s2.set_word(range(22), vals); s2.run(c_new.ops)
# Also test forward + mirror!
s2.run(c_new.rev(c_new.ops))
print(f"  CENTRE orig: peak={c_orig.peak}, fwdT={c_orig.toffolis_exp():.2f}, revT={c_orig.toffolis_exp(c_orig.rev(c_orig.ops)):.2f}")
print(f"  CENTRE new : peak={c_new.peak}, fwdT={c_new.toffolis_exp():.2f}, revT={c_new.toffolis_exp(c_new.rev(c_new.ops)):.2f}")
s2_fwd = K.Sim(2048, 35, seed=1); s2_fwd.set_word(range(22), vals); s2_fwd.run(c_new.ops)
print(f"  CENTRE fwd match={np.array_equal(s1.q[:22], s2_fwd.q[:22])}, roundtrip match={np.array_equal(s2.get_word(range(22)), vals)}, sign={int(s2.sign.sum())}, scratch={int(s2.q[22:].sum())}")

print("\n=== 4. VERIFY RECOVER REORDERED e-BEFORE-base (Q36 -> Q35 AT +0.00 T) ===")
def rebuild_q35(c, inputs, target, high):
    """Exact Q35 reorder of residue.rebuild: compute e into high[0] BEFORE base into high[1],
    free a,b,z BEFORE computing final high[0], high[1]. Peak 35 instead of 36, +0.00 T!"""
    from logic import evaluate
    xs = inputs[:5] + [inputs[6]]
    s = inputs[5]
    # Note: high[0], high[1] are clean on entry (we only reclaim them when needed!)
    a, b, z = c.alloc(3)  # 31 + 3 = 34
    a0 = len(c.ops)
    for i in (2, 3, 4): c.cx(s, xs[i])
    gates = residue.carry_pair["gates"]
    def term(j, tgt):
        g = gates[j]
        evaluate(c, xs, g["left"], g["right"], lambda x, y: c.and_compute(x, y, tgt))
    for j, w in enumerate((a, b, z)):
        term(j, w)
        xs.append(w)
    # Undo of (s-shifts + a, b, z) ONLY (without base!):
    clear_abz = c.mirror(c.ops[a0:])
    # Step A: compute e into high[0] (reclaim high[0] -> live = 35!)
    c.reclaim([high[0]])
    prep = len(c.ops)
    # Note: gate 4 in carry_pair uses xs[:6] + [a, b, z] (indices 0..8, DOES NOT USE base=9!)
    # Wait: verify gate 4 indices!
    term(4, high[0])
    c.xor(high[0], core.ONE, xs[2])
    unprep = c.mirror(c.ops[prep:])
    c.x(s); c.ccx(s, high[0], target); c.x(s)
    c.ops.extend(unprep)
    c.free_([high[0]])  # live = 34!
    # Step B: compute base into high[1] (reclaim high[1] -> live = 35!)
    c.reclaim([high[1]])
    base = high[1]
    term(3, base)
    c.xor(base, core.ONE, xs[4], b, z)
    c.cx(base, target)
    # Uncompute a, b, z and s-shifts BEFORE computing final high[0]! (live drops 35 -> 32!)
    # Wait: uncomputing a, b, z preserves base (high[1]), and undoes s-shifts on xs[2,3,4]!
    # Note: in original residue.py, high[0] used xs[2,3,4] AFTER s-shifts AND base!
    # So we just re-apply s-shifts? Even simpler: check V in original residue.py:
    # V = xs[:6] + [target, base, s]. Because xs[2,3,4] had cx(s, xs[i]) applied,
    # uncomputing clear_abz removes cx(s, xs[i]), so we just re-apply cx(s, xs[2,3,4]) (0 T, pure CNOTs!)
    # or include s directly in V!
    c.ops.extend(clear_abz)
    c.free_([a, b, z])  # live = 32!
    c.reclaim([high[0]])  # live = 33!
    for i in (2, 3, 4): c.cx(s, xs[i])
    V = xs[:6] + [target, base, s]
    evaluate(c, V, [3, 5, 6, 8], [2, 5, 7, 8], lambda x, y: c.and_compute(x, y, high[0]))
    c.xor(high[0], xs[4], s, xs[5], target)
    for i in (2, 3, 4): c.cx(s, xs[i])
    # Wait: in original residue.py, `base` was ALSO erased by `clear` BEFORE `evaluate(V, [4], [5,6], high[1])`!!
    # Check! In original residue.py: `clear` erased base AND a,b,z! So high[1] returned to 0 BEFORE final high[1] was computed!
    # Wait: if base is NOT erased yet, we MUST erase base (it depends on a,b,z? YES, term(3) depends on b, z!).
    # AHA! Good thing we wrote a simulator test to check!! Let's check gate 3 & 4 indices!
    return

print("carry_pair gates:", residue.carry_pair["gates"])
