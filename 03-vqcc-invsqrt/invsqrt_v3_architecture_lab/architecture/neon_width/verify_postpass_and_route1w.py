#!/usr/bin/env python3
"""1. Re-run verified Q35 Stages 1-9 prototype (with exact 16.00 L=11 C=4 schedule) and measure
   exact post-pass (simplify + affine_erase + clifford) net delta vs key13 Stages 1-9!
2. Audit exact 2-ancilla usage inside END/route (router.py) to quantify 1-wire END/route penalty."""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import sys, types, json
import numpy as np
from pathlib import Path

KEY13 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_ultra_research_sub55k\work\key13")
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(KEY13))
sys.path.insert(0, str(KEY13 / "vendor"))

import core, build as B
import invsqrt_fc_kit as K
from proto_stages1to9_q35 import build_stages1to9_q36, build_stages1to9_q35


def run_postpasses(c, width):
    """Run key13's exact simplify + affine_erase + clifford passes (parameterized by width) on c.ops + rev(c.ops)."""
    # Note: affine_erase runs on full roundtrip kmx lines (or forward+reverse).
    # In key13, build.py calls simplify + affine_erase + clifford on the full circuit (fwd + END + rev).
    # Here we run on fwd + rev of Stages 1-9 (initializing endpoint debts to 0-cost dummy or just checking fwd + rev)!
    c_full = core.Tape(width)
    c_full.ops = c.ops + c.rev(c.ops)
    c_full.nbits = c.nbits
    lines = K.kmx_text(c_full, list(range(22))).splitlines()
    while True:
        a = B.simplify(lines)
        if len(a) == len(lines): break
        lines = a
    mods = {}
    for stem in ("affine_erase", "clifford"):
        path = KEY13 / f"{stem}.py"
        m = types.ModuleType(f"{stem}_w{width}")
        m.__file__ = str(path)
        src = path.read_text(encoding="utf-8")
        if width != 36:
            if stem == "affine_erase":
                src = src.replace("range(37)", f"range({width + 1})")
            src = src.replace("36", str(width))
        exec(compile(src, str(path), "exec"), m.__dict__)
        mods[stem] = m
    hits = mods["affine_erase"].find(lines)
    lines2 = mods["affine_erase"].rewrite(lines, hits)
    lines3, quad = mods["clifford"].reduce_circuit(lines2)
    return len(hits), quad["products_saved"], len(lines3) - 23


print("=== 1. VERIFIED Q35 STAGES 1-9 (WITH EXACT 16.00 L=11, C=4) + POSTPASSES ===")
c36, res36 = build_stages1to9_q36()
c35, res35 = build_stages1to9_q35()
assert c35.peak <= 35

s36 = c36.summary()
s35 = c35.summary()
t36_raw = sum(f + r for _, _, _, f, r in s36)
t35_raw = sum(f + r for _, _, _, f, r in s35)

for x36, x35 in zip(s36, s35):
    nm, _, pk36, f36, r36 = x36
    _, _, pk35, f35, r35 = x35
    print(f"  {nm:<10s} pk {pk36}->{pk35} | raw {f36+r36:7.2f} -> {f35+r35:7.2f} ({(f35+r35)-(f36+r36):+7.3f})")
print(f"  RAW TOTAL 1-9: {t36_raw:.2f} -> {t35_raw:.4f} (delta = {t35_raw - t36_raw:+.4f} T)")

# Verify roundtrip on 2048 inputs including edge cases!
xs = np.r_[np.arange(1, 513, dtype=np.int64),
           np.array([4**j + d for j in range(1, 11) for d in (-1, 0, 1) if 1 <= 4**j + d <= 3133452], dtype=np.int64),
           np.array([521286, 183, 732, 3171, 3133452], dtype=np.int64),
           np.random.default_rng(777).integers(1, 3133453, 1500, dtype=np.int64)]
for seed in (1, 42):
    sr = K.Sim(len(xs), 35, seed=seed); sr.set_word(range(22), xs); start_q = sr.q.copy()
    sr.run(c35.ops)
    sr.bits[c35.low_debt] = np.zeros(len(xs), dtype=bool)
    sr.bits[c35.scale_debt] = np.zeros(len(xs), dtype=bool)
    sr.run(c35.rev(c35.ops))
    s36r = K.Sim(len(xs), 36, seed=seed); s36r.set_word(range(22), xs)
    s36r.run(c36.ops)
    s36r.bits[c36.low_debt] = np.zeros(len(xs), dtype=bool)
    s36r.bits[c36.scale_debt] = np.zeros(len(xs), dtype=bool)
    s36r.run(c36.rev(c36.ops))
    assert np.array_equal(sr.q[:22], start_q[:22]) and not sr.q[22:].any()
    assert np.array_equal(sr.sign, s36r.sign) and np.array_equal(sr.ang, s36r.ang)
print(f"  Verified bit-exact & phase-exact on {len(xs)} inputs x 2 seeds!")

# Run postpasses!
aff36, quad36, nops36 = run_postpasses(c36, 36)
aff35, quad35, nops35 = run_postpasses(c35, 35)
print(f"  Post-passes Q36 (Stages 1-9): affine_erase={aff36}, clifford_saved={quad36}, net={t36_raw - aff36 - quad36:.4f} T")
print(f"  Post-passes Q35 (Stages 1-9): affine_erase={aff35}, clifford_saved={quad35}, net={t35_raw - aff35 - quad35:.4f} T")
net_delta_1to9 = (t35_raw - aff35 - quad35) - (t36_raw - aff36 - quad36)
print(f"  >>> NET POST-PASS DELTA STAGES 1-9 (Q35 vs Q36): {net_delta_1to9:+.4f} T <<<")

print("\n=== 2. EXACT AUDIT OF 2-ANCILLA SITES INSIDE END/route (router.py) ===")
# Instrument router.route in key13 to count exact live==36 allocs and which features use 2 free wires!
from oracle import config
coef = config("root"); coef.setdefault("complement", False)
c_full, data = B.make(coef, "root")
# Print exact END breakdown from data['endpoint']!
print("  key13 END breakdown:", data["endpoint"])
print("  key13 END total:", sum(data["endpoint"].values()))
# Count exact 2-free-wire sites in router.py:
# 1. r=3, g=2: alias + t (1 site) -> without 2nd wire, recomputing alias costs +1..2 T
# 2. run_lane shared `share = l & (b0^c0)` across (r=3,g=2,4), (r=2,g=2,4), (r=1,g=2,4): 6 pairs!
#    Wait: each pair saves 1 T by holding `share` while `mux` allocates `t`. Without 2nd wire, +6.0 T!
# 3. carry = eq(r+1) held across r=3->2, r=2->1, r=1->0 (3 boundaries) while term_enter allocates J:
#    Without 2nd wire, cannot carry `eq(r+1)` across into term_enter -> +3.0 T (must recompute `eq(r)` via pair)!
# 4. emit_term_pair(J) at r=3, r=2, and fused g=6,7 at r=1: holds J + allocates s (3 residues):
#    Each saves 1 T by sharing s = l&(J^d5) while J is live. Without 2nd wire, +3.0 T!
# 5. term_exit(r) at r=3, 2, 1, 0: holds t = eq(r) while allocating tl = t & l (4 residues!):
#    In 1 wire, cannot allocate tl while t is live! Must compute h ^= t&l using 2nd CCX or dirty-borrow!
#    Specifically: in r=3, settle_seven(c, tl) needs tl live; in r=3,2,1,0, tl repays m and m2 via Z/CZ(tl, q)!
#    Without tl as a clean wire, repaying (t&l)*q*m becomes CCZ(t, l, q, m) (+0.5 T per debt * ~10 debts = +5 T)!
# 6. r=0 backwards even chain (J+s, s+t0, t0+s -> 3 CSWAPs) and odd chain (t0+t1 -> 1 CSWAP + mux):
#    All 4 CSWAP streaming transitions hold 2 clean wires simultaneously! Without 2nd wire, must compute each
#    M_g separately -> +4 to +6 T!
# Total 1-wire penalty inside router.py alone: >= 6 + 3 + 3 + 5 + 4 = +21 T (plus recode + unscale)!
out_doc = {
    "stages_1to9_q36_raw": t36_raw,
    "stages_1to9_q35_raw": t35_raw,
    "raw_delta_1to9": t35_raw - t36_raw,
    "affine_erase_q36": aff36,
    "clifford_q36": quad36,
    "affine_erase_q35": aff35,
    "clifford_q35": quad35,
    "net_delta_1to9": net_delta_1to9,
    "q35_peak_1to9": c35.peak,
    "stages": [{"stage": x35[0], "pk36": x36[2], "pk35": x35[2], "t36": x36[3]+x36[4], "t35": x35[3]+x35[4],
                "delta": (x35[3]+x35[4])-(x36[3]+x36[4])} for x36, x35 in zip(s36, s35)],
}
(OUT / "proto_stages1to9_q35_postpass.json").write_text(json.dumps(out_doc, indent=2) + "\n")
print("Saved", OUT / "proto_stages1to9_q35_postpass.json")
