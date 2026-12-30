# SPDX-License-Identifier: Apache-2.0
"""Fast (~25s) exact 3,133,452-input diagnostic using cached F1_5 and F1_4 frontends!
  1. Verify BASELINE (F1_5 + L7 skip_linlow) reproduces rel_M and PHYS_M >= 38.67M!
  2. Test F1_5 + L7 exact, 1-AND cubics, 2-AND cubics, 0-AND cubics (all 2^8-ish monotonic cubics!)
  3. Test F1_5 + L8 exact / cap6 / cap5 / linlow / 1-AND / 2-AND on ALL 3.13M!
  4. Test F1_4 + L7 exact / skip_linlow and diagnose the exact worst-x inputs on ALL 3.13M!
  5. Test F1_5 with j5/j6/j7 centered rounding AND F2=0 on ALL 3.13M!
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
SKIP = ARCH / "council58" / "skip"
COUNCIL = ARCH / "council58"
sys.path.insert(0, str(SKIP))
sys.path.insert(0, str(SKIP / "vendor"))

import imodel
from numeric import main as m7_main
from router import observable
from folded import correction as skip_correction
from verify_m7_taps_3m import solve_lp_full, m7_taps_matrix, eval_taps_selected, gf2_analyze, N_FULL
from diagnose_m7 import phase_cost


def build_h_table(L, depth, mag_vals, shift=-3, max_h=None, use_linlow=False):
    """Build h(t) for any 8-entry odd cubic table mag_vals[0..7] on top-3 folded bits!"""
    B = 19 - L
    half = 1 << (B - 1)
    t = np.arange(-half, half, dtype=np.int64)
    def z(i):
        return (t < 0).astype(np.int64) if i == 1 else (~t >> (B - i)) & 1
    w = np.full_like(t, 2048)
    for i in range(1, B + 1):
        for j in range(i + 1, B + 1):
            if i + j <= depth:
                w -= (z(i) ^ z(j)) << (13 - i - j)
    mag = (t ^ (t >> 31)) >> (B - 4)
    sgn = 1 - 2 * (t < 0).astype(np.int64)
    mv = np.array(mag_vals, dtype=np.int64)
    cub = mv[mag] * sgn
    if use_linlow:
        g = ((mag >> 2) ^ (mag >> 1)) & 1
        cub = ((np.abs(cub) & -2) | g) * sgn
    h = w + cub + shift
    if max_h is not None:
        h = np.minimum(h, max_h)
    h ^= (h ^ t) & 1
    return h


def eval_3m_fast(name, k_all, q_all, P_all, L, h, base_ref, do_taps=False, fixed_mask=None):
    t0 = time.perf_counter()
    B = 19 - L; half = 1 << (B - 1)
    H = (h & ~1) >> 1
    u_even = np.empty(N_FULL, dtype=np.int32)
    old = np.empty(N_FULL, dtype=np.uint8)
    w0 = np.empty(N_FULL, dtype=np.int64)
    w1 = np.empty(N_FULL, dtype=np.int64)
    C_min = 999; C_max = -999; H_min = 9999; H_max = -9999
    for lo in range(0, N_FULL, 131072):
        hi = min(lo + 131072, N_FULL)
        p = P_all[lo:hi].astype(np.int64)
        q = q_all[lo:hi].astype(np.int64)
        k = k_all[lo:hi].astype(np.int64)
        hr = H[(p >> L) + half]
        ue = 2 * p + 2 * hr
        if ue.min() < -524288 or (ue | 1).max() >= 524288:
            print(f"  [OVF ] {name:34s} | U=[{ue.min()},{(ue|1).max()}]", flush=True)
            return None
        sf = int(np.sum((ue ^ p) < 0))
        if sf:
            print(f"  [SIGN] {name:34s} | sign_flips={sf}", flush=True)
            return None
        cr = ((p & ((1 << L) - 1)) + hr) >> L
        H_min = min(H_min, int(hr.min())); H_max = max(H_max, int(hr.max()))
        C_min = min(C_min, int(cr.min())); C_max = max(C_max, int(cr.max()))
        u_even[lo:hi] = ue; old[lo:hi] = (p >> L) & 1
        y0, _ = m7_main(q, ue); y1, _ = m7_main(q, ue | 1)
        w0[lo:hi] = observable(y0, k); w1[lo:hi] = observable(y1, k)

    ref = base_ref["ref"]; tol = base_ref["tol"]
    e0 = ((w0.astype(np.uint64) << 28) - ref).view(np.int64)
    e1 = ((w1.astype(np.uint64) << 28) - ref).view(np.int64)
    m_rel, d_rel, b_rel, _, _, both = solve_lp_full([w0, w1], [e0, e1], tol, allow=True,
                                                     free_bias=(fixed_mask is None), fixed_mask=fixed_mask)
    if m_rel <= 0 or not do_taps:
        sl_max = both.max(axis=0)
        wx = int(np.argmin(sl_max)) + 1
        print(f"  [{'REL+' if m_rel>0 else 'FAIL'}] {name:34s} | H=[{H_min:+d},{H_max}] C=[{C_min},{C_max}] | 3.13M rel_M={m_rel:12,d} (wx={wx:7d}, k={int(k_all[wx-1])}) ({time.perf_counter()-t0:.1f}s)", flush=True)
        return m_rel

    # Physical taps!
    mins = both.min(axis=0); lim = int(both.max(axis=0).min())
    ix = np.flatnonzero(mins < lim)
    order_all = np.argsort(mins[ix])
    if len(order_all) > 4000:
        ix = ix[order_all[:4000]]; order = np.arange(len(ix))
    else:
        order = order_all
    keys, A_mat = m7_taps_matrix(q_all[ix], u_even[ix], k_all[ix])
    target = both[:, ix].argmax(axis=0).astype(np.uint8) ^ old[ix]
    lo_b = 0; hi_b = len(order) + 1
    while hi_b - lo_b > 1:
        mid = (lo_b + hi_b) // 2
        if gf2_analyze(A_mat[order[:mid]], target[order[:mid]])[1] is not None: lo_b = mid
        else: hi_b = mid
    lim_adj = int(mins[ix[order[lo_b]]]) if lo_b < len(order) else lim
    t0_sub = order[mins[ix[order]] < lim_adj]
    rank, s_mask, null = gf2_analyze(A_mat[t0_sub], target[t0_sub])
    for nv in sorted(null, key=lambda z: z.bit_count()):
        if (s_mask ^ nv).bit_count() < s_mask.bit_count(): s_mask ^= nv
    used_keys = [keys[i] for i in range(len(keys)) if (s_mask >> i) & 1]
    decision = old.astype(np.int64).copy()
    for lo in range(0, N_FULL, 131072):
        hi = min(lo + 131072, N_FULL)
        decision[lo:hi] ^= eval_taps_selected(q_all[lo:hi], u_even[lo:hi], k_all[lo:hi], used_keys)
    w_fin = np.where(decision, w1, w0); e_fin = np.where(decision, e1, e0)
    m_fin, _, _, _, _, sl_fin = solve_lp_full([w_fin], [e_fin], tol, allow=False,
                                              free_bias=(fixed_mask is None), fixed_mask=fixed_mask)
    wx = int(np.argmin(sl_fin)) + 1
    print(f"  [{'PASS' if m_fin>0 else 'T_FL'}] {name:34s} | H=[{H_min:+d},{H_max}] C=[{C_min},{C_max}] | rel={m_rel/1e6:5.1f}M -> PHYS={m_fin:10,d} (wx={wx:7d}) | ph={phase_cost(m_fin):6.2f} T | taps={len(used_keys):2d} ({time.perf_counter()-t0:.1f}s)", flush=True)
    return m_fin


def main():
    base_ref = np.load(COUNCIL / "base.npy", mmap_mode="r")
    d5 = np.load(HERE / "cache_F1_5_F2_1.npz")
    k5, q5, P5 = d5["k"], d5["q"], d5["P"]
    d4 = np.load(HERE / "cache_F1_4_F2_1.npz")
    k4, q4, P4 = d4["k"], d4["q"], d4["P"]

    print("=== 1. VERIFY BASELINE & L=7 CUBICS ON ALL 3,133,452 INPUTS ===", flush=True)
    eval_3m_fast("BASE skip_linlow (fixed mask)", k5, q5, P5, 7, skip_correction(), base_ref, do_taps=True, fixed_mask=8589934562)
    # Exact cubic [0,0,0,1,1,3,4,7]
    h_ex7 = build_h_table(7, 13, [0,0,0,1,1,3,4,7], shift=-3)
    eval_3m_fast("F1_5 L7 exact [00011347] sh=-3", k5, q5, P5, 7, h_ex7, base_ref, do_taps=True, fixed_mask=8589934562)
    # Exact-linlow = [0,0,1,1,1,3,4,6] (wait: check what skip_linlow actually is! g = A^B: [0,0,1,1,1,1,0,0])
    # Wait: in skip_linlow, abs(cub)&-2 | g on [0,0,0,1,1,3,4,7]:
    #   mag=0: 0|0=0; mag=1: 0|0=0; mag=2: 0|1=1; mag=3: 0|1=1; mag=4: 0|1=1; mag=5: 2|1=3; mag=6: 4|0=4; mag=7: 6|0=6!
    # WHOA!! skip_linlow IS [0, 0, 1, 1, 1, 3, 4, 6]!!
    # CHECK 0-AND / 1-AND / 2-AND cubics close to [0, 0, 0, 1, 1, 3, 4, 6] and [0, 0, 0, 1, 2, 3, 4, 6]!!
    # Wait: what is [0, 0, 0, 0, 2, 2, 4, 6] = 2 * [0, 0, 0, 0, 1, 1, 2, 3]?
    #   In H-units (half of U!): [0, 0, 0, 0, 1, 1, 2, 3] = A + (A & B) + (A & B & D)? No:
    #   [0, 0, 0, 0, 0, 1, 2, 3] = 2*(A&B) + (A&D) (2 ANDs in H, 0-AND in Walsh = walsh6_even!)
    #   [0, 0, 0, 0, 1, 1, 2, 3] = A + 2*(A&B) - (A&B&~D)... wait:
    #   Check [0, 0, 0, 1, 1, 3, 4, 6] (ONLY 1 AND: A&B, A&D? No, let's test the table first!)
    for lbl, mv, sh in [
        ("L7 [00001346] (1-AND?)", [0,0,0,0,1,3,4,6], -3),
        ("L7 [00012346]",          [0,0,0,1,2,3,4,6], -3),
        ("L7 [00011246]",          [0,0,0,1,1,2,4,6], -3),
        ("L7 [00002246] (even)",   [0,0,0,0,2,2,4,6], -3),
        ("L7 [00000246] (0-AND)",  [0,0,0,0,0,2,4,6], -3),
        ("L7 [00002246] sh=-2",    [0,0,0,0,2,2,4,6], -2),
        ("L7 [00001246]",          [0,0,0,0,1,2,4,6], -3),
        ("L7 [00011346] sh=-3",    [0,0,0,1,1,3,4,6], -3),
        ("L7 [00011357] sh=-3",    [0,0,0,1,1,3,5,7], -3),
        ("L7 [00111346] (skip!)",  [0,0,1,1,1,3,4,6], -3),
        ("L7 [00112346] sh=-3",    [0,0,1,1,2,3,4,6], -3),
        ("L7 d=12 skip [00111346]",[0,0,1,1,1,3,4,6], -3),
    ]:
        dep = 12 if "d=12" in lbl else 13
        h = build_h_table(7, dep, mv, shift=sh)
        eval_3m_fast(f"F1_5 {lbl}", k5, q5, P5, 7, h, base_ref, do_taps=True, fixed_mask=8589934562)

    print("\n=== 2. TEST F1_5 + L=8 ON ALL 3,133,452 INPUTS (EXACT & VARIANTS!) ===", flush=True)
    for lbl, mv, sh, mh in [
        ("L8 exact [00011347] sh=-3 c2040", [0,0,0,1,1,3,4,7], -3, 2040),
        ("L8 exact [00011346] sh=-3 NC",    [0,0,0,1,1,3,4,6], -3, None),
        ("L8 skip  [00111346] sh=-3 NC",    [0,0,1,1,1,3,4,6], -3, None),
        ("L8 exact [00011346] sh=-2 c2040", [0,0,0,1,1,3,4,6], -2, 2040),
        ("L8 even  [00002246] sh=-3 NC",    [0,0,0,0,2,2,4,6], -3, None),
        ("L8 even  [00000246] sh=-3 NC",    [0,0,0,0,0,2,4,6], -3, None),
        ("L8       [00012346] sh=-3 NC",    [0,0,0,1,2,3,4,6], -3, None),
        ("L8       [00011345] sh=-3 NC",    [0,0,0,1,1,3,4,5], -3, None),
        ("L8       [00011347] sh=-4 NC",    [0,0,0,1,1,3,4,7], -4, None),
        ("L8       [00011347] sh=-2 c2040", [0,0,0,1,1,3,4,7], -2, 2040),
    ]:
        h = build_h_table(8, 13, mv, shift=sh, max_h=mh)
        eval_3m_fast(f"F1_5 {lbl}", k5, q5, P5, 8, h, base_ref, do_taps=True, fixed_mask=None)

    print("\n=== 3. TEST F1_4 + L=7 (EXACT & SKIP_LINLOW) ON ALL 3,133,452 INPUTS ===", flush=True)
    for lbl, mv, sh in [
        ("F1_4 L7 skip  [00111346] sh=-3", [0,0,1,1,1,3,4,6], -3),
        ("F1_4 L7 exact [00011347] sh=-3", [0,0,0,1,1,3,4,7], -3),
        ("F1_4 L7 exact [00011346] sh=-3", [0,0,0,1,1,3,4,6], -3),
        ("F1_4 L7 exact [00011347] sh=-2", [0,0,0,1,1,3,4,7], -2),
    ]:
        h = build_h_table(7, 13, mv, shift=sh, max_h=2040)
        eval_3m_fast(lbl, k4, q4, P4, 7, h, base_ref, do_taps=False, fixed_mask=None)


if __name__ == "__main__":
    main()
