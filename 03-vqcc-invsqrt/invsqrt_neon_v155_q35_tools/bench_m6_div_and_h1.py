#!/usr/bin/env python3
"""Benchmark m=6 DIV1+DIV2 (F1=4 levJ vs F1=5 std) AND test improved H1_m6 (cub in U-units + q0+e chi decomposition)."""
import math
import os
import sys
import time
from pathlib import Path
import numpy as np

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

WORK = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_v155_q35_tools")
SRC = WORK / "v155_src/srcM"
TOOLS = WORK / "v155_src/tools"
if len(sys.argv) < 2:
    sys.argv.append(str(SRC))
sys.path.insert(0, str(SRC))
sys.path.append(str(TOOLS))

import invsqrt_fc_g8 as F8
import invsqrt_fc_gen as G
import invsqrt_fc_kit as K
import invsqrt_fc2_patch_norm as PN
import r37_inv_40_model as RM
import r54_inv_tail_dc as DC

# --- PART 1: Measure exact DIV1+DIV2 Toffoli counts (fwd + undo) at m=6, cap=36 and cap=35 ---
print("=== PART 1: Exact m=6 NORM+ROOT+CENTRE+DIV1+DIV2 counts ===", flush=True)
base_norm = dict(fc2=["norm"], norm_odd10=1, norm_p1free=1, norm_debt=1, norm_code8=1,
                 narrow=1, opt=1, nocorr=1, hx=0, fe=0, tk=0, c2=0)
PN.apply(F8, base_norm)

def test_div(label, cfg_extra, env_lev=""):
    old_lev = os.environ.get("R56_LEV")
    if env_lev:
        os.environ["R56_LEV"] = env_lev
    else:
        os.environ.pop("R56_LEV", None)
    cfg = dict(base_norm, **cfg_extra)
    try:
        F8._REL.clear()
        rel = F8.relations(cfg)
        c, regs = F8.build(cfg, ["root", "centre", "div1", "div2"], relations=rel)
        fwd_t = c.toffolis()
        mir = K.Circ.mirror_blocks(list(c.ops), c.blocks) if c.blocks else K.Circ.mirror(list(c.ops))
        und_t = c.toffolis_exp(mir)
        # quick correctness check on 256 samples
        x = F8.sample_x(256)
        sim = K.Sim(len(x), c.next + 2)
        sim.set_word(regs["X"], x)
        sim.run(c.ops)
        yc = sim.get_word(regs["U"], signed=True)
        yr, _, _, _, _ = F8.ref_U(x, cfg)
        ok_y = bool(np.array_equal(yc, yr))
        sim.run(mir)
        ok_x = bool(np.array_equal(sim.get_word(regs["X"]), x))
        others = [w for w in range(c.next) if w not in regs["X"]]
        ok_a = bool(not sim.q[others].any())
        ok_s = bool(not sim.sign.any())
        held1 = len(regs.get("held1", []))
        held2 = len([w for w in regs["u2"] if w not in [regs["dig2"][k_] for k_ in regs["ord2"]] and w not in regs.get("clr2", [])])
        print(f"  {label:28s}: peak={c.peak} live={c.live} held=({held1},{held2}) fwd={fwd_t:.1f} undo={und_t:.1f} tot={fwd_t+und_t:.1f} "
              f"stages={c.stage_counts()} ok=({ok_y},{ok_x},{ok_a},{ok_s})", flush=True)
    except Exception as e:
        import traceback
        print(f"  {label:28s}: ERROR {type(e).__name__}: {e}", flush=True)
        traceback.print_exc()
    finally:
        if old_lev is not None:
            os.environ["R56_LEV"] = old_lev
        else:
            os.environ.pop("R56_LEV", None)

# F1=5 std (a=12, ZERO level rows!)
test_div("m6 F1=5 std cap36", dict(m=6, F1=5, cap=36, sched1=[0,0,1,2,3,4,5], sched2=[0,0,1,2,3,4,5], bt=5), env_lev="")
test_div("m6 F1=5 std cap35", dict(m=6, F1=5, cap=35, sched1=[0,0,1,2,3,4,5], sched2=[0,0,1,2,3,4,5], bt=5), env_lev="")
# F1=4 std (a=11, 1 level-1 row!) with R56_LEV=J
test_div("m6 F1=4 std levJ cap36", dict(m=6, F1=4, cap=36, sched1=[0,0,0,1,2,3,4], sched2=[0,0,0,1,2,3,4], bt=5), env_lev="J")
test_div("m6 F1=4 std levJ cap35", dict(m=6, F1=4, cap=35, sched1=[0,0,0,1,2,3,4], sched2=[0,0,0,1,2,3,4], bt=5), env_lev="J")
# F1=4 ex (a=11, level-2 rows!) with R56_LEV=J
test_div("m6 F1=4 ex  levJ cap36", dict(m=6, F1=4, cap=36, sched1=[0,0,0,0,1,2,3], sched2=[0,0,0,0,1,2,3], bt=5), env_lev="J")
test_div("m6 F1=4 ex  levJ cap35", dict(m=6, F1=4, cap=35, sched1=[0,0,0,0,1,2,3], sched2=[0,0,0,0,1,2,3], bt=5), env_lev="J")
# F1=4 zero-level? sched=[0,0,1,2,3,4,5] with a=11 (F1=4!) - check if accurate enough!
test_div("m6 F1=4 nolev cap36", dict(m=6, F1=4, cap=36, sched1=[0,0,1,2,3,4,5], sched2=[0,0,1,2,3,4,5], bt=5), env_lev="")

# --- PART 2: Exact H1_m6 (cub in U-units before >> 1!) & q0(Z,s) + 1-bit e chi check! ---
print("\n=== PART 2: Upgraded H1_m6 (1-guard U-unit R, cub in U-units, q0+e chi!) ===", flush=True)
x = np.arange(1, 3133452 + 1, dtype=np.int64)
tgt, tol = G.target_tol(x)
n6, k6, Q6, d6, delta6 = F8.ref_chain(x, 6)

def rot_eq(mg, nrot=33):
    if mg is None or mg <= 0:
        return None
    eps = math.pi * mg / 2.0 ** 64 / nrot
    return nrot * (0.56 * math.log2(1.0 / eps) + 5.3) / 4.0

def lp_eval(Y, k_arr, N=26, drop_lsb=False):
    if Y.min() < (1 << 26) or Y.max() >= (1 << 27):
        return -1e30, False, None
    fire, ang, fixed = DC.ring_fast(Y, k_arr, N)
    if drop_lsb:
        fire = fire[1:]
        ang = ang[1:]
    tot = fixed.copy()
    for a_, f_ in zip(ang, fire):
        tot += np.where(f_ == 1, np.uint64(a_), np.uint64(0))
    err = (tot - tgt).view(np.int64).astype(np.float64)
    fire_c = np.vstack([fire, np.ones((1, len(err)), dtype=np.uint8)])
    mg, conv, bnd, _ = DC.lp_dv(err, tol, fire_c, rounds=80)
    return mg, conv, rot_eq(mg, fire.shape[0])

def test_h1_u(label, y, K_bits, nb, cbits, qbits=5, par=1, slot_mode=True, sh_extra=0):
    """Test 1-guard-bit U-unit H1:
      slot_mode=True (F1=4): y is 20-bit signed, U = 2*(y + h_half) + slot, R = [Gd, L_K, c0] in units of U!
      slot_mode=False (F1=5): y is 21-bit signed, U = y + h_u, R = [Gd, L_K, c0] in half-units of U!
    """
    Lbits = K_bits + (1 if slot_mode else 0)
    T = y >> K_bits
    L_K = y & ((1 << K_bits) - 1)
    Tt = np.arange(-(1 << nb), 1 << nb, dtype=np.int64)
    s_t = (Tt < 0).astype(np.int64)
    Tf_t = np.where(s_t == 1, ~Tt, Tt) & ((1 << nb) - 1)
    yt = (Tt.astype(np.float64) + 0.5) * float(1 << Lbits)
    h_id = RM.f_ideal(yt) - yt  # in units of U!
    seen = np.zeros(len(Tt), dtype=bool)
    seen[T + (1 << nb)] = True
    t_t = ((Tt & 1) ^ par) if slot_mode else np.zeros_like(Tt)

    # Units of Gd:
    #   slot_mode=True : Gd = 1 unit of U (= 1/2 of h_half). Pair weight in U is 3 * 2^{i+j - sh_g}, sh_g = 28 - 2*Lbits.
    #   slot_mode=False: Gd = 1/2 unit of U. Pair weight in half-U is 3 * 2^{i+j - sh_g}, sh_g = 27 - 2*Lbits.
    sh_g = (28 if slot_mode else 27) - 2 * Lbits
    lin_sh = nb - sh_g
    A_g = (3 << lin_sh) * Tf_t
    npairs = 0
    alt = 0
    for j in range(nb):
        for i in range(j):
            if i + j >= sh_g:
                A_g = A_g - (3 << (i + j - sh_g)) * (((Tf_t >> i) ^ (Tf_t >> j)) & 1)
                npairs += 1
            elif i + j == sh_g - 1:
                w = 2 if (alt % 2 == 0) else 1
                alt += 1
                A_g = A_g - w * (((Tf_t >> i) ^ (Tf_t >> j)) & 1)
                npairs += 1
            elif sh_extra and i + j == sh_g - 2:
                A_g = A_g - (((Tf_t >> i) ^ (Tf_t >> j)) & 1)
                npairs += 1
    # Residual in units of Gd!
    target_g = (h_id - t_t) if slot_mode else (2.0 * h_id)
    res_g = target_g - A_g
    idx_p = (1 << nb) + Tf_t
    idx_n = (1 << nb) - 1 - Tf_t
    odd_g = 0.5 * (res_g[idx_p] - res_g[idx_n])
    even_g = 0.5 * (res_g[idx_p] + res_g[idx_n])

    # Cubic table in units of Gd (NO pre-rounding loss!) + optional 1-bit linear interpolation or qbits
    tc = Tf_t >> (nb - cbits)
    tq = Tf_t >> (nb - qbits)
    cub_tab = np.zeros(1 << cbits, dtype=np.int64)
    for ci in range(1 << cbits):
        mk = seen & (tc == ci)
        if mk.any():
            cub_tab[ci] = int(round(odd_g[mk].mean()))
    q_tab = np.zeros(1 << qbits, dtype=np.int64)
    for qi in range(1 << qbits):
        mk = seen & (tq == qi)
        if mk.any():
            q_tab[qi] = int(round(even_g[mk].mean()))

    # Sum in Gd units, then >> 1 (for slot_mode: 1 Gd = 1/2 h_half; for non-slot: 1 Gd = 1/2 h_u)!
    tot_g = A_g + np.where(s_t == 1, -1, 1) * cub_tab[tc] + q_tab[tq] + 1
    h_step = np.maximum(tot_g >> 1, 0)
    if slot_mode:
        err_u = (2 * h_step + t_t - h_id)[seen]
        hh = h_step[T + (1 << nb)]
        slot = (T & 1) ^ par
        Ls = L_K + hh
        C = Ls >> K_bits
        Lpp = Ls & ((1 << K_bits) - 1)
        c0 = C & 1
        Tp = T + C
        U = 2 * (y + hh) + slot
        c0_bad = int((c0 != ((Tp & 1) ^ slot ^ par)).sum())
        inj = len(np.unique(U)) == len(np.unique(y))
    else:
        err_u = (h_step - h_id)[seen]
        hu = h_step[T + (1 << nb)]
        Ls = L_K + hu
        C = Ls >> K_bits
        Lpp = Ls & ((1 << K_bits) - 1)
        c0 = C & 1
        Tp = T + C
        U = y + hu
        c0_bad = 0
        inj = len(np.unique(U)) == len(np.unique(y))

    Y = RM.main_rows(U, d6, 6, 5, 1, "zero")
    mg33, _, r33 = lp_eval(Y, k6, 26, False)
    mg32, _, r32 = lp_eval(Y, k6, 26, True)
    s33 = f"{r33:.2f}" if r33 else "FAIL"
    s32 = f"{r32:.2f}" if r32 else "FAIL"

    # Check q0(Z, s) + e decomposition of ch = C >> 1!
    # Look at exact algebraic decomposition:
    # C = floor((L_K + h_step(T)) / 2^K) = (h_step(T) >> K) + carry_bit(L_K, h_step(T) & (2^K - 1))
    # WAIT A SECOND!!
    # h_step(T) = 2^K * Q_h(T) + R_h(T), where Q_h(T) = h_step(T) >> K!
    # So C = Q_h(T) + b_ovf, where b_ovf in {0, 1}!
    # AND c0 = C & 1 = (Q_h(T) & 1) ^ b_ovf -> SO b_ovf = c0 ^ (Q_h(T) & 1)!!
    # THEREFORE: C = Q_h(T) + (c0 ^ (Q_h(T) & 1))  EXACTLY WITH ZERO ERROR AND ZERO L_K BITS!!
    # WAIT A MINUTE!! IS THAT TRUE?!?!?!
    Qh = h_step[T + (1 << nb)] >> K_bits
    b_ovf = c0 ^ (Qh & 1)
    C_from_Qh = Qh + b_ovf
    exact_fwd = int((C_from_Qh != C).sum())
    # What about in terms of Tp (for the UNDO)?
    # Note Tp = T + C! Can we recover C >> 1 from (Tp, c0) WITHOUT ANY L_K BITS?!
    Qh_p = h_step[Tp + (1 << nb)] >> K_bits
    diff_undo = (C >> 1) - ((Qh_p + (c0 ^ (Qh_p & 1))) >> 1)
    print(f"  {label:24s} np={npairs:2d} cub=[{cub_tab.min()},{cub_tab.max()}] err=[{err_u.min():+.2f},{err_u.max():+.2f}] "
          f"C=[{C.min()},{C.max()}] c0b={c0_bad} inj={inj}", flush=True)
    print(f"      33r: mg={mg33:11.0f} ({s33}) | 32r: mg={mg32:11.0f} ({s32}) | "
          f"Qh_fwd_err={exact_fwd} undo_diff=[{diff_undo.min()},{diff_undo.max()}]", flush=True)

# Test F1=4 ex (a=11)
_, q1_ex, _ = DC.div_trace(delta6 << 4, d6, 11, [0,0,0,0,1,2,3])
_, P_ex, _ = DC.div_trace(q1_ex, d6, 11, [0,0,0,0,1,2,3])
y_ex = -((P_ex + 1) >> 1)
test_h1_u("F1=4 ex K=7 c7", y_ex, K_bits=7, nb=12, cbits=7, qbits=5, slot_mode=True)
test_h1_u("F1=4 ex K=7 c6", y_ex, K_bits=7, nb=12, cbits=6, qbits=5, slot_mode=True)
test_h1_u("F1=4 ex K=6 c7", y_ex, K_bits=6, nb=13, cbits=7, qbits=5, slot_mode=True)
test_h1_u("F1=4 ex K=6 c6", y_ex, K_bits=6, nb=13, cbits=6, qbits=5, slot_mode=True)

# Test F1=4 std (a=11)
_, q1_st, _ = DC.div_trace(delta6 << 4, d6, 11, [0,0,0,1,2,3,4])
_, P_st, _ = DC.div_trace(q1_st, d6, 11, [0,0,0,1,2,3,4])
y_st = -((P_st + 1) >> 1)
test_h1_u("F1=4 std K=7 c7", y_st, K_bits=7, nb=12, cbits=7, qbits=5, slot_mode=True)
test_h1_u("F1=4 std K=6 c7", y_st, K_bits=6, nb=13, cbits=7, qbits=5, slot_mode=True)

# Test F1=4 nolev (a=11, sched=[0,0,1,2,3,4,5])
_, q1_nl, _ = DC.div_trace(delta6 << 4, d6, 11, [0,0,1,2,3,4,5])
_, P_nl, _ = DC.div_trace(q1_nl, d6, 11, [0,0,1,2,3,4,5])
y_nl = -((P_nl + 1) >> 1)
test_h1_u("F1=4 nolev K=6 c7", y_nl, K_bits=6, nb=13, cbits=7, qbits=5, slot_mode=True)

# Test F1=5 std (a=12, ZERO level rows!)
_, q1_5, _ = DC.div_trace(delta6 << 5, d6, 12, [0,0,1,2,3,4,5])
_, P_5, _ = DC.div_trace(q1_5, d6, 12, [0,0,1,2,3,4,5])
y_5 = -((P_5 + 1) >> 1)
test_h1_u("F1=5 std K=8 c7", y_5, K_bits=8, nb=12, cbits=7, qbits=5, slot_mode=False)
test_h1_u("F1=5 std K=7 c7", y_5, K_bits=7, nb=13, cbits=7, qbits=5, slot_mode=False)
