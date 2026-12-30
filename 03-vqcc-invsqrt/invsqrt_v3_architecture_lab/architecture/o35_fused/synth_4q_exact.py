# SPDX-License-Identifier: Apache-2.0
"""Verify exact bit-by-bit match to o35_curve's on-disk H_<name>.npy tables AND
synthesize minimum-AND circuits (with <= 3 live ancillas per row!) for:
  - 4q_2and_nocap62  (j61_L6_h3_i7_4q2and_nocap, j61_L7_h5_4q2and_nocap_ubm1, j61_L6_h6_4q2and_nocap_ubm1)
  - 4q_2and_orig_cap60 (j61_L7_h5_4q2and_Hge0_cap60, j61_L6_h6_4q2and_Hge0_cap60)
  - 4q_1and_nocap62  (j61_L6_h6_4q1and_nocap_ubm1)
  - 4q_lin_nocap62   (j61_L6_h6_4qlin_nocap_ubm1)
  - 4qP_2and_nocap62 (j61_L6_h6_4qP2_nocap62_ubm1)"""
import os, sys, json
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
CURVE = HERE.parent / "o35_curve"
sys.path.insert(0, str(CURVE))
from screen_v2 import z_bits
from explore_sweet_spots import folded_square_partial_h

bm = json.loads((CURVE / "j61_backend_masks.json").read_text())

def eval_cubic_spec(Z, spec):
    z1 = Z[1]; sgn = 1 - 2 * z1
    m = [None] + [1 - (z1 ^ Z[k + 1]) for k in range(1, 9)]
    m1, m2, m3, m4, m5, m6, m7 = m[1], m[2], m[3], m[4], m[5], m[6], m[7]
    q = 2 * m1 + m2
    p34 = m3 & m4; p35 = m3 & m5
    feats = {"1": np.ones_like(m1), "m3": m3, "m4": m4, "m5": m5, "m6": m6, "m7": m7, "p34": p34, "p35": p35}
    mag = np.zeros_like(m1)
    for qi in range(4):
        qd = spec["quarters"][str(qi)]
        val = np.zeros_like(m1)
        for fk, coef in qd.items():
            if coef:
                val = val + int(coef) * feats[fk]
        mag = np.where(q == qi, val, mag)
    if spec["even_u"]:
        return 2 * sgn * mag
    return sgn * mag

print("=== 1. VERIFY 0-BIT MISMATCH AGAINST ALL 9 ON-DISK H_<name>.npy IN o35_curve ===")
for name, ent in bm.items():
    cm = ent["curve_meta"]
    L = cm["L"]; B = cm["B"]; nh = cm["nh_keep"]; ub = cm["ub"]; cap = cm["c3_cap"]
    half_n = 1 << (B - 1)
    tg = np.arange(-half_n, half_n, dtype=np.int64)
    Z = z_bits(tg, B)
    sq, ni, nh_act, _ = folded_square_partial_h(Z, B, 27 - 2 * L, nh, max_i=cm["max_i"])
    c3 = eval_cubic_spec(Z, cm["cubic_spec"])
    if cap < 900:
        c3 = np.minimum(c3, cap)
    H_calc = ((sq + c3 + ub) & ~1) >> 1
    H_disk = np.load(ent["H_npy"])
    assert np.array_equal(H_calc, H_disk), f"MISMATCH on {name}!"
    C_sq = int(sq[-1])
    print(f"  OK {name:32s} | L={L} nh={nh} C_sq={C_sq} ub={ub:+d} cap={cap:3d} | H=[{H_disk.min()},{H_disk.max()}] | even_u={cm['cubic_spec']['even_u']}")

# 2. Inspect exact algebraic structure of each unique cubic (on all 128 m1..m7):
print("\n=== 2. EXACT ALGEBRAIC ANALYSIS OF EACH ON-DISK CUBIC ===")
idx = np.arange(128, dtype=np.int64)
m1 = (idx >> 6) & 1; m2 = (idx >> 5) & 1; m3 = (idx >> 4) & 1
m4 = (idx >> 3) & 1; m5 = (idx >> 2) & 1; m6 = (idx >> 1) & 1; m7 = idx & 1
q = 2 * m1 + m2; p34 = m3 & m4; p35 = m3 & m5
feats = {"1": np.ones_like(m1), "m3": m3, "m4": m4, "m5": m5, "m6": m6, "m7": m7, "p34": p34, "p35": p35}

seen_specs = {}
for name, ent in bm.items():
    cn = ent["curve_meta"]["cubic_name"]
    if cn not in seen_specs:
        seen_specs[cn] = ent["curve_meta"]["cubic_spec"]

def anf_monomials(fb, nvars=7):
    a = fb.copy() & 1
    for i in range(nvars):
        step = 1 << i
        for j in range(0, 1 << nvars, 2 * step):
            a[j + step:j + 2 * step] ^= a[j:j + step]
    return np.flatnonzero(a)

def fmt_anf(fb, varnames=("m1","m2","m3","m4","m5","m6","m7")):
    nz = anf_monomials(fb, len(varnames))
    terms = []
    for mask in nz:
        if mask == 0:
            terms.append("1")
        else:
            vs = [varnames[i] for i in range(len(varnames)) if (mask >> (len(varnames)-1-i)) & 1]
            terms.append("*".join(vs))
    return " ^ ".join(terms) if terms else "0"

for cn, spec in seen_specs.items():
    mag = np.zeros_like(m1)
    for qi in range(4):
        qd = spec["quarters"][str(qi)]
        val = np.zeros_like(m1)
        for fk, coef in qd.items():
            if coef: val = val + int(coef) * feats[fk]
        mag = np.where(q == qi, val, mag)
    if spec["even_u"]:
        mag = 2 * mag
    print(f"\n--- {cn} (even_u={spec['even_u']}, max={mag.max()}) ---")
    for qi in range(4):
        print(f"  q={qi}: { {k:v for k,v in spec['quarters'][str(qi)].items() if v} }")
    # Print per-bit AND per-quarter ANFs!
    for b in range(5, -1, -1):
        fb = (mag >> b) & 1
        if not np.any(fb): continue
        q_strs = []
        for qi in range(1, 4):
            sub = fb[q == qi]  # 32 entries over m3..m7!
            q_strs.append(f"q{qi}:[{fmt_anf(sub, ('m3','m4','m5','m6','m7'))}]")
        print(f"  b{b}: " + "  |  ".join(q_strs))

# 3. Check exact max early sums for L=6 and L=7 on all 2^20 inputs!
print("\n=== 3. CHECK MAX EARLY SUMS (BEFORE c1) ON ALL 2^20 INPUTS ===")
for L in (6, 7):
    B = 20 - L; half_n = 1 << (B - 1)
    tg = np.arange(-half_n, half_n, dtype=np.int64)
    Z = z_bits(tg, B)
    def row_val(i):
        v = np.zeros_like(tg)
        for e in range(L + 2):
            j = 14 - i - e
            if i < j <= B:
                bit = Z[i] ^ Z[j] ^ (1 if i == 1 else 0)
                v += bit << e
        return v
    r6 = row_val(6); r5 = row_val(5); r4 = row_val(4)
    # Cubic (64 - c3) >> 1 in P-units (max ~63):
    c3 = eval_cubic_spec(Z, seen_specs["4q_2and_nocap62"])
    # Check 64 - c3 in P-units = (64 - c3) >> 1 (max 63), and WITHOUT 32*s (max 31):
    cub_full = (64 - c3) >> 1
    cub_lo5 = cub_full - 32 * Z[1]
    lmax = (1 << L) - 1
    print(f"  L={L} (limit 2^(L+1)={1<<(L+1)}):")
    print(f"    max(L_bar + r5 + r6)                 = {lmax + int((r5+r6).max())}")
    print(f"    max(L_bar + r5 + r6 + cub_lo5)       = {lmax + int((r5+r6+cub_lo5).max())}")
    print(f"    max(L_bar + r5 + r6 + cub_full)      = {lmax + int((r5+r6+cub_full).max())}")
    print(f"    max(L_bar + r5 + r6 + r4)            = {lmax + int((r5+r6+r4).max())}")
    print(f"    max(L_bar + r5 + r6 + r4 + cub_lo5)  = {lmax + int((r5+r6+r4+cub_lo5).max())}")
    print(f"    max(L_bar + r5 + r6 + r4 + cub_full) = {lmax + int((r5+r6+r4+cub_full).max())}")
    # Also check with 3 carry-ins (+3):
    print(f"    max(L_bar + r5 + r6 + r4 + cub_full + 3) = {lmax + int((r5+r6+r4+cub_full).max()) + 3}")
