# SPDX-License-Identifier: Apache-2.0
"""15-second probe of:
  1. ALL (j10_cin, j11_cin, ext_inv) centering rules for DIV2_dm1 (-14.0 T!) and DIV2_m17 (-2.0 T!)
     on a15, a16, a17 (60k killer set + x=1..15 check + ALL 3.13M on survivors!).
  2. Check exact k(x) for x=1..15 and whether DIV2_dm1 passes x>=16 vs x=1..15!
  3. Exact row-by-row cost breakdown of skip/folded.py (FIVE, LIFT, RECOVER) & skip/front.py (DIV2).
  4. Exact truth table & Boolean AND-count of L=8 (8+1) (c1, c2) on 6 bits (fold(T, 4), c0, L[7])!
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

import core, front, folded, scale, imodel
from numeric import main as m7_main
from router import observable
from diagnose_m7 import N_FULL
from sweep_m7_telescoping import div1_m7_param
from screen_q36_mega_wins import build_h_custom
from run_fast_lut_3m import eval_curve_3m, fast_lp_3m
from run_lightning_3m import eval_curve_sub


def div2_m7_center(Q, D, mux_upto=11, j10="z10", j11="v0", ext_inv=False):
    V = D.astype(np.int64) << 1
    z = {1: (V < 0).astype(np.int64)}
    def dig(pos, j):
        i = pos - (9 - j)
        if i == 0 or i == 8: return np.ones_like(V)
        if 1 <= i <= 7: return (Q >> (i - 1)) & 1
        return np.zeros_like(V)
    for j in range(1, 19):
        p = (9 - j) if j <= 9 else (0 if j <= 11 else -1)
        T = np.zeros_like(V)
        for pos in range(p, 19):
            T = T + (dig(pos, j) << (pos + 1))
        if j <= 9: cin = 0
        elif j == 10:
            if j10 == "z10": cin = z[10]
            elif j10 == "1-z10": cin = 1 - z[10]
            elif j10 == "0": cin = 0
            elif j10 == "1": cin = 1
        elif j == 11:
            if j11 == "v0": cin = dig(-1, 11)
            elif j11 == "1-v0": cin = 1 - dig(-1, 11)
            elif j11 == "z11": cin = z[11]
            elif j11 == "1-z11": cin = 1 - z[11]
            elif j11 == "0": cin = 0
            elif j11 == "1": cin = 1
        elif j <= mux_upto:
            cin = np.where(z[j] == 1, dig(-2, j), dig(-3, j))
        else:
            cin = dig(-2, j)
        ext = ((1 ^ z[11] ^ (Q & 1)) if ext_inv else (z[11] ^ (Q & 1))) if j == 12 else 0
        V_new = V + ext - (1 - 2 * z[j]) * (T + (cin << (p + 1)))
        bits = (18 if j == 1 else 19 - j) + 1
        lo_lim = -(1 << (bits - 1)); hi_lim = (1 << (bits - 1)) - 1
        w = int(np.sum((V_new < lo_lim) | (V_new > hi_lim)))
        if w > 0:
            return None, None, w
        V = imodel._wrap(V_new, bits)
        z[j + 1] = (V < 0).astype(np.int64)
    _, P = imodel.quotient(z)
    return z, P, 0


def audit_skip_five_div2():
    print("=== 1. EXACT ROW-BY-ROW COST OF skip DIV2, FIVE, LIFT, RECOVER ===", flush=True)
    c = core.Tape(36)
    c.variant = 'root'; c.fold_e_phase = c.bit()
    F, d, v = front.front_start(c)
    D = front.div1(c, d, v)
    F = scale.saturate(c, F, D, v)
    i_d2 = len(c.ops); b_d2 = len(c.blocks)
    P = front.div2(c, D, v)
    i_five = len(c.ops); b_five = len(c.blocks)
    U = folded.h1(c, P)
    i_end = len(c.ops); b_end = len(c.blocks)
    print(f"  DIV2 raw: fwd={c.toffolis_exp(c.ops[i_d2:i_five]):.2f}, rev={c.toffolis_exp(c.rev(c.ops[i_d2:i_five])):.2f}")
    for idx, bid in enumerate(range(b_d2, b_five)):
        i0 = next(i for i, o in enumerate(c.ops) if o == ("BBEG", bid))
        i1 = next(i for i, o in enumerate(c.ops) if o == ("BEND", bid))
        cf = c.toffolis_exp(c.ops[i0:i1+1]); cr = c.toffolis_exp(c.blocks[bid])
        print(f"    DIV2 blk {idx:2d}: fwd={cf:5.2f} rev={cr:6.2f} sum={cf+cr:6.2f}")
    print(f"  FIVE+LIFT+RECOVER raw: fwd={c.toffolis_exp(c.ops[i_five:i_end]):.2f}, rev={c.toffolis_exp(c.rev(c.ops[i_five:i_end])):.2f}")
    for idx, bid in enumerate(range(b_five, b_end)):
        i0 = next(i for i, o in enumerate(c.ops) if o == ("BBEG", bid))
        i1 = next(i for i, o in enumerate(c.ops) if o == ("BEND", bid))
        cf = c.toffolis_exp(c.ops[i0:i1+1]); cr = c.toffolis_exp(c.blocks[bid])
        print(f"    MID  blk {idx:2d}: fwd={cf:5.2f} rev={cr:6.2f} sum={cf+cr:6.2f}")


def probe_div2_dm1_centering():
    print("\n=== 2. EXHAUSTIVE (j10, j11, ext_inv) CENTERING SCAN FOR DIV2_dm1 (-14T!) & m17 (-2T!) ===", flush=True)
    base_ref = np.load(COUNCIL / "base.npy")
    ref_arr = base_ref["ref"]; tol_arr = base_ref["tol"]
    nr = np.load(HERE / "cache_nr_m7.npz")
    k_all, q_all, dr_all = nr["k"], nr["q"], nr["dr"]
    code_arr = np.array([0, 1, 2], dtype=np.int64)
    print(f"  x=1..15 k values: {[(x, int(k_all[x-1]), int(q_all[x-1])) for x in range(1, 16)]}")

    rng = np.random.default_rng(7)
    idx_s = np.unique(np.r_[np.arange(0, 4096), rng.integers(0, N_FULL, 30000)])
    k_s = k_all[idx_s]; q_s = q_all[idx_s]; dr_s = dr_all[idx_s]
    ref_s = ref_arr[idx_s]; tol_s = tol_arr[idx_s]
    H6 = [(1,12),(2,11),(3,10),(4,9),(5,8),(6,7)]
    h7 = build_h_custom(7, H6, [0,0,0,1,1,3,4,6], shift=-3)
    d_zero = np.zeros(33, dtype=np.int64)

    for au in (17, 16, 15):
        s1, _, wr = div1_m7_param(q_s.astype(np.int64), dr_s.astype(np.int64), adapt_upto=au)
        assert wr == 0
        D_s = imodel.div2_dividend(s1, np.zeros(len(idx_s), dtype=np.int64)) ^ code_arr[np.maximum(0, k_s.astype(np.int64) - 7)]
        for mu in (11, 17):
            hits = []
            for j10 in ("z10", "1-z10", "0", "1"):
                for j11 in ("v0", "1-v0", "z11", "1-z11", "0", "1"):
                    for ei in (False, True):
                        _, P_sc, w2 = div2_m7_center(q_s.astype(np.int64), D_s, mux_upto=mu, j10=j10, j11=j11, ext_inv=ei)
                        if w2 > 0:
                            continue
                        m_all, _, _ = eval_curve_sub(k_s, q_s, P_sc, 7, h7, ref_s, tol_s, d_zero, 0)
                        # Also check x>=16 only!
                        m16, _, _ = eval_curve_sub(k_s[15:], q_s[15:], P_sc[15:], 7, h7, ref_s[15:], tol_s[15:], d_zero, 0)
                        hits.append((m_all, m16, j10, j11, ei))
            hits.sort(reverse=True)
            print(f"  a{au} mu={mu} ({len(hits)} zero-wrap): TOP 5:")
            for m_all, m16, j10, j11, ei in hits[:5]:
                print(f"    j10={j10:5s} j11={j11:5s} ext={str(ei):5s} | 34k_ALL={m_all/1e6:+8.2f}M | 34k_x>=16={m16/1e6:+8.2f}M", flush=True)


def analyze_l8_truth_table():
    print("\n=== 3. EXACT 6-BIT TRUTH TABLE OF L=8 (8+1) (c1, c2) ON a16_m18 ===", flush=True)
    nr = np.load(HERE / "cache_nr_m7.npz")
    k_all, q_all, dr_all = nr["k"], nr["q"], nr["dr"]
    code_arr = np.array([0, 1, 2], dtype=np.int64)
    P16 = np.empty(N_FULL, dtype=np.int32)
    for lo in range(0, N_FULL, 524288):
        hi = min(lo + 524288, N_FULL)
        s1, _, _ = div1_m7_param(q_all[lo:hi].astype(np.int64), dr_all[lo:hi].astype(np.int64), adapt_upto=16)
        D_c = imodel.div2_dividend(s1, np.zeros(hi - lo, dtype=np.int64)) ^ code_arr[np.maximum(0, k_all[lo:hi].astype(np.int64) - 7)]
        _, P_c, _ = div2_m7_center(q_all[lo:hi].astype(np.int64), D_c, mux_upto=18)
        P16[lo:hi] = P_c
    H5 = [(2,11),(3,10),(4,9),(5,8),(6,7)]
    h8 = build_h_custom(8, H5, [0,0,0,1,1,2,4,6], shift=-3, min_h=0)
    H8 = (h8 & ~1) >> 1
    T = P16.astype(np.int64) >> 8
    L = P16.astype(np.int64) & 255
    hr = H8[T + 1024]
    S = L + hr
    L_new = S & 255
    C = S >> 8
    T_new = T + C
    c0 = C & 1; c1 = (C >> 1) & 1; c2 = (C >> 2) & 1
    l7 = (L_new >> 7) & 1

    # Check BOTH FWD (fold(T_old, 4), c0, L_new[7]) AND REV (fold(T_new, 4), c0, L_new[7])!
    for mode, Tv in [("FWD (T_old)", T), ("REV (T_new)", T_new)]:
        sgn = (Tv < 0).astype(np.int64)
        mag = Tv ^ (-sgn)
        top4 = mag >> 6  # 4 bits: b3=A, b2=B, b1=D, b0=E
        key = (top4 << 2) | (c0 << 1) | l7
        c1_map = np.full(64, -1, dtype=np.int64)
        c2_map = np.full(64, -1, dtype=np.int64)
        bad1 = 0; bad2 = 0
        for kv in np.unique(key):
            m = (key == kv)
            u1 = np.unique(c1[m]); u2 = np.unique(c2[m])
            if len(u1) > 1: bad1 += 1
            else: c1_map[kv] = u1[0]
            if len(u2) > 1: bad2 += 1
            else: c2_map[kv] = u2[0]
        care = int(np.sum(c1_map >= 0))
        print(f"  {mode} (4-bit mag + c0 + L7 = 6 bits): care={care}/64, col_c1={bad1}, col_c2={bad2}")
        # Print compact table by mag4 (0..15)!
        for m4 in range(16):
            row = []
            for c0v in (0, 1):
                for l7v in (0, 1):
                    kv = (m4 << 2) | (c0v << 1) | l7v
                    v1, v2 = c1_map[kv], c2_map[kv]
                    row.append(f"{'.' if v2<0 else v2}{'.' if v1<0 else v1}")
            print(f"    mag4={m4:2d} ({m4:04b}): (c0,L7)=00:{row[0]} 01:{row[1]} 10:{row[2]} 11:{row[3]}")
    # Check if FWD and REV truth tables are IDENTICAL on all overlapping care inputs!
    sgn_o = (T < 0).astype(np.int64); mag_o = (T ^ (-sgn_o)) >> 6
    sgn_n = (T_new < 0).astype(np.int64); mag_n = (T_new ^ (-sgn_n)) >> 6
    k_o = (mag_o << 2) | (c0 << 1) | l7
    k_n = (mag_n << 2) | (c0 << 1) | l7
    # Build joint care map
    c1_j = np.full(64, -1, dtype=np.int64); c2_j = np.full(64, -1, dtype=np.int64)
    joint_col = 0
    for kv in range(64):
        m = (k_o == kv) | (k_n == kv)
        if not np.any(m): continue
        u1 = np.unique(np.r_[c1[k_o == kv], c1[k_n == kv]])
        u2 = np.unique(np.r_[c2[k_o == kv], c2[k_n == kv]])
        if len(u1) > 1 or len(u2) > 1:
            joint_col += 1
    print(f"  JOINT FWD+REV SAME-FUNCTION COLLISIONS ON 6 BITS: {joint_col}!!")


if __name__ == "__main__":
    t0 = time.perf_counter()
    audit_skip_five_div2()
    probe_div2_dm1_centering()
    analyze_l8_truth_table()
    print(f"\nDone in {time.perf_counter()-t0:.1f}s")
