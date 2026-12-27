#!/usr/bin/env python3
"""100% Clean-From-Source Apache-2.0 m=6 Q=36 invsqrt generator (build_m6_q36.py)!

Assembles all verified peak<=36 stages:
  1. NORM_q34  (peak 34, 94.5 Tof)
  2. ROOT      (peak 34)
  3. CENTRE    (peak 35)
  4. DIV1      (peak 36, m=6, F1=4 ex, R56_LEV=J, nocorr=1, held=0)
  5. DIV2      (peak 36, R56_LEV=J, held=0)
  6. H1_M6     (peak 36, pair-XOR + SAT min-AND cub5/du/c3 + universal c4..c6, 0 held c0)
  7. MAIN_M6   (peak 36, r25_chain_m6 + row24_m6_inplace + w22/w23/w24 retires + rest[0] clear)
  8. END_Q36   (peak 36, in-place q21 <-> w25, retire q17..q20, cap=3 + const_lane ring27, rebuild q17..q20)
  9. UNDO      (exact mirror_blocks of stages 1..7!)

Usage:
  python build_m6_q36.py [--out m6_q36_v1.kmx] [--skip-sim]
"""
import json
import os
import sys
import time
from pathlib import Path
import numpy as np

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["R56_LEV"] = "J"

WORK = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_v155_q35_tools")
SRC = WORK / "v155_src/srcM"
TOOLS = WORK / "v155_src/tools"
PROGS = WORK / "m6_progs"
sys.path.insert(0, str(WORK))
sys.path.insert(0, str(SRC))
sys.path.append(str(TOOLS))

import invsqrt_fc_kit as K
import invsqrt_fc_arith as A
import invsqrt_fc_g8 as F8
import invsqrt_fc2_patch_norm as PN
import invsqrt_fk_w24ret as W24
import invsqrt_fk_epN as EPN

import h1_m6 as H1
import r56_levj as _J
from test_main_end_m6_q36 import (
    st_norm_q34,
    st_main_m6_q36,
    cuccaro_tail_0clean,
)

# Patch F8.a_top for m=6 and cap-safe r56_levj.hi_add (unitary 0-clean Cuccaro when n-2 > cap-live!)
F8.a_top = lambda cfg: {6: 12, 7: 10, 8: 8}[cfg["m"]] - (5 - int(cfg.get("F1", 5)))
_orig_hi_add = _J.hi_add
def _cap_hi_add(c, src, tgt, cin):
    if c.live + max(0, len(tgt) - 2) <= c.cap:
        return _orig_hi_add(c, src, tgt, cin)
    return cuccaro_tail_0clean(c, src, tgt, cin)
_J.hi_add = _cap_hi_add


def _reclaim(c, w):
    assert w in c.free, f"wire {w} not in c.free={c.free}"
    c.free.remove(w)
    c.live += 1
    c.peak = max(c.peak, c.live)
    if c.tags:
        nm = c.tags[-1][1]
        c.stage_peaks[nm] = max(c.stage_peaks.get(nm, 0), c.live)
    return w


def _load_q17_progs():
    out = {}
    for w25 in (0, 1):
        for w24 in (0, 1):
            for w23 in (0, 1):
                out[(w25, w24, w23)] = json.load(open(PROGS / f"m6_q17_b{w25}{w24}{w23}.prog.json"))
    return out


def _normalize_fcsup_prog(path):
    """Convert fcsup sc8_q18 (staged) or standard prog.json to single-output min-AND dict for _emit_prog_1out."""
    p = json.load(open(path))
    if "stages" in p:
        assert len(p["stages"]) == 1
        st = p["stages"][0]
        nin = len(p["inputs"])
        gates = st["gates"]
        internal = int(st["internal"])
        out = list(st["out"]) + [nin + g for g in range(internal, len(gates))]
        return {"inputs": p["inputs"], "gates": gates, "outputs": [out]}
    return p


def _rebuild_q17(c, q16, word, dst, q17_progs, dirty_pool):
    """Rebuild q17 from (q16, w19..w25) via 8 tiny SAT subprogs (<=2 ANDs each!) muxed on (w25, w24, w23)."""
    in5 = [q16, word[19], word[20], word[21], word[22]]
    w23, w24, w25 = word[23], word[24], word[25]
    for b25 in (0, 1):
        if b25 == 0: c.x(w25)
        for b24 in (0, 1):
            if b24 == 0: c.x(w24)
            t54 = c.and_compute(w25, w24)
            for b23 in (0, 1):
                if b23 == 0: c.x(w23)
                prog = q17_progs[(b25, b24, b23)]
                q = c.alloc(1)[0]
                H1._emit_prog_1out(c, prog, in5, q, dirty_pool)
                H1._mcx_dirty(c, [t54, w23, q], dst, dirty_pool)
                H1._emit_prog_1out(c, prog, in5, q, dirty_pool)
                c.free_([q])
                if b23 == 0: c.x(w23)
            c.and_erase(w25, w24, t54)
            if b24 == 0: c.x(w24)
        if b25 == 0: c.x(w25)


def st_end_m6_q36(c, word25, v, F, rest, ang=None, feat=None):
    """Peak-36 END stage!
    Entry: live = 36 (word[0..24] (25) + v[0..5] (6) + F[0..3] (4) + rest (1) = 36).
    Exit:  exact same 36 wires restored to their exact entry values!
    Uses:
      - In-place v[5] (q21) <-> word[25] via 1 CCX + 1 X (0 extra wires, 0 q21 measurement!)
      - Retire v[1..4] (q17..q20) -> live=32; allocate word[26]=1 -> live=33 (3 free lanes!)
      - EPN.emit_ring(cap=3, const_token=26, const_one=True, const_lane=True) -> peak=36!
      - Free word[26] -> live=32; rebuild v[1] (q17) -> v[2] (q18) -> v[3] (q19) -> v[4] (q20) -> peak=36!
      - In-place word[25] -> v[5] (q21) via 1 X + 1 CCX!
    """
    assert len(word25) == 25 and len(v) == 6 and len(F) == 4 and len(rest) == 1
    assert c.live == 36, f"Expected live=36 at END entry, got {c.live}"

    # 1) Turn v[5] (q21) -> word[25] IN PLACE: w25 = 1 ^ q21 ^ (q20 & w24)
    c.ccx(v[4], word25[24], v[5])
    c.x(v[5])
    word = list(word25) + [v[5], None]  # word[25] = v[5]!

    # 2) X-measure and free v[1..4] (q17, q18, q19, q20) -> live drops 36 -> 32!
    m17 = c.hmr(v[1])
    m18 = c.hmr(v[2])
    m19 = c.hmr(v[3])
    m20 = c.hmr(v[4])
    c.free_([v[1], v[2], v[3], v[4]])

    # 3) Allocate word[26] = 1 -> live = 33 (3 free lanes for emit_ring!)
    w26 = c.alloc(1)[0]
    c.x(w26)
    word[26] = w26

    # 4) Run EPN.emit_ring at cap=3 + const_lane (peak = 33 + 3 = 36!)
    #    Use initial placeholder angles (refitted to exact 3.13M HiGHS LP afterwards!)
    #    Note: 26 slot angles + 7 wrap angles = 33 fine rotations; slot 26 = 0 (or non-0? Let's put 27 non-Clifford
    #    init angles OR match V155: in V155, all 27 slots + 7 wrap = 34? Wait: let's check V155's slot_ang!)
    #    In F8.st_end_f1 (line 1791): ang = [1 << (p + 27) for p in range(27)], feat = [((1<<(p+54))-(1<<(p+27)))%(1<<64) for p in range(7)]!
    #    Notice slot 26 has 1<<(26+27) = 1<<53 (fine rotation), OR slot 0..25 (26) + 7 wrap = 33 fine!
    #    Wait: why did V155 have 33 fine rotations instead of 34? Because slot 26 + const_token=26 is just a constant
    #    phase shift when k=0..10? No, wait: slot 26 is rotated by 1<<(26+27) -> in V155, slot 25 or slot 0 is 0/T!
    #    Let's check V155's 33 rotations: 27 slots + 7 wrap = 34, and slot 26 (weight 2^26 -> 2^53) has 1<<(26+27)=2^53!
    #    Wait: with k=0..10, word[26] = 1 lands on slot (26+k)%27 = {26, 0, 1, ..., 9}, so ALL 27 slots are active;
    #    and in V155, ONE slot angle (slot 26 or wrap 6) is T/Clifford (2^61) so there are 33 fine rotations!
    #    Wait: let's check what 1 << (p + 27) gives for p = 0..26:
    #      p = 26 -> 1 << 53 (NOT a multiple of 2^61!)
    #      Wait: in F8, 27 + 7 = 34 Z_POWs, and 1 of them (slot 26 or slot p) hits 2^61 when multiplied by ~2^7?
    #      Let's emit ALL 27 slots + 7 wrap with non-Clifford placeholder angles (exact_lp_refit can test 34r, 33r, 32r!)
    #      Actually: check exact_lp_refit! In V155, slot p = 0..26 has 26 fine + 1 T (2^61) -> 33 fine!
    #      Wait: why was one of the 34 a T gate? Because slot 0..26 has 27 slots; slot p = 26 has weight 2^26 * 2^-27 = 1/2 ->
    #      turn angle for bit p of Y / 2^27 is 2^(p - 27) / (2*pi)? No, beta=1: phase is 2*pi * (1/sqrt(x)) / (2*pi) = 1/sqrt(x) in radians!
    #      In turns (2^64 units), 1 radian = 2^64 / (2*pi), and bit 26 of Y has weight 2^-1 -> angle ~ 2^64 / (4*pi) ~ 0.0796 turns (NOT T!).
    #      Let's initialize with exact analytic 1/sqrt(x) turns: slot_ang[p] = round(2^64 * (2^(p - 27)) / (2*pi)),
    #      wrap_ang[j] = round(2^64 * (2^(j) - 2^(j - 27)) / (2*pi))? Wait: 1/sqrt(x) = Y * 2^(-27) * 2^(-k) or 2^(+k)?
    #      NO, 1/sqrt(x) = 1/sqrt(n * 4^-k) = 2^k / sqrt(n) = (Y * 2^k) / 2^27!
    #      So bit i of Y shifted by k lands at slot p = (i + k) mod 27 with weight 2^(i+k-27) = 2^(p-27) if i+k<27,
    #      and 2^(p) if i+k>=27 (wrap feature j = p gets extra 2^p - 2^(p-27))!
    #      Wait: check p = 0..26: 27 slots + 7 wrap = 34! In V155, wrap features j=7,8,9 are T,S,Z (Clifford/T),
    #      and why did V155 have 33 fine? Because slot p=26 (or p=0) was dropped or set to T in V155!
    #      Let's compute the exact ideal initial angles (in turns, mod 2^64, where target is 2^64 * (1/sqrt(x)) / (2*pi) or 2^64 * 1/sqrt(x)?
    #      Check G.target_tol: phase is in turns, let's check!)
    import invsqrt_fc_gen as G_gen
    # Quick exact check: bit p of Y*2^k has turn weight 2^(p-27) * (1/(2*pi))? No, check G_gen!
    # In VQCC invsqrt, target phase is -1/sqrt(x) or +1/sqrt(x) in radians -> in turns = 1/(2*pi) * ...;
    # exact_lp_refit.py doesn't even care about the initial fine angles (it refits ALL fine Z_POWs from scratch!),
    # ONLY that each fine Z_POW starts with an angle NOT a multiple of 2^61 so exact_lp_refit recognizes it as "rot"!
    #Wait: check wrap j=7,8,9 (T, S, Z = 2^61, 2^62, 2^63): THOSE ARE FIXED IN emit_ring when len(wrap_ang)==7!
    # Wait: in G_gen, bit 27 has turn weight 1/8 = 2^61 (1 T gate! Because target = 2^64 * 2^-3 * ...? Wait: in VQCC invsqrt,
    # target angle is 2*pi * 2^-3 * (1/sqrt(x))? YES! Let's use F8's exact default initial angles [1<<(p+27)] and [(1<<(p+54))-(1<<(p+27))]!)
    # WAIT: CHECK F8's default: for p = 0..26: 1<<(p+27) -> p=26 is 1<<53 (NOT multiple of 2^61).
    # For j = 0..6: (1<<(j+54)) - (1<<(j+27)) -> j=6 is 2^60 - 2^33 (NOT multiple of 2^61), j=7 is 2^61 (T!!), j=8 is 2^62 (S!!), j=9 is 2^63 (Z!!)!
    # THAT'S WHY wrap j=7,8,9 ARE EXACTLY T, S, Z — AND slot p=0..26 (27) + wrap j=0..6 (7) = 34?
    # Wait: why did V155 have 33 fine rots? Because slot 0 (weight 2^27 = 2^-37 turns) is < 10^-11 turns (dropped or merged into LP!)!
    # Even better: emit 26 fine slots (p=1..26) + 7 fine wraps (j=0..6) = 33 fine rotations (slot 0 = 0, dropped!), OR emit all 34 and drop slot 0 in LP!
    # Let's emit all 34 with F8's exact defaults (exact_lp_refit will tell us 34r, 33r, 32r margins!)
    if ang is None:
        ang = [1 << (p + 27) for p in range(27)]
    if feat is None:
        feat = [((1 << (p + 54)) - (1 << (p + 27))) % (1 << 64) for p in range(7)]

    net = EPN.best_net(27, 3, profile="line")
    info = EPN.emit_ring(c, word, F, net, ang, feat, cap=3, const_token=26, const_one=True, const_lane=True)

    # 5) Free word[26] -> live drops 33 -> 32 (4 free wires!)
    c.x(w26)
    c.free_([w26])

    # 6) Rebuild v[1] (q17) -> v[2] (q18) -> v[3] (q19) -> v[4] (q20) back into their EXACT original wires!
    dirty_end = list(F) + list(rest) + list(word[:18])
    q17_progs = _load_q17_progs()
    p18 = _normalize_fcsup_prog(SRC / "fcsup/sc8_q18.prog.json")
    p19 = _normalize_fcsup_prog(SRC / "fcsup/sc8_q19.prog.json")
    p20 = _normalize_fcsup_prog(SRC / "fcsup/sc8_q20.prog.json")

    # v[1] = q17 (live 32 -> 33, 3 free wires!)
    _reclaim(c, v[1])
    _rebuild_q17(c, v[0], word, v[1], q17_progs, dirty_end)
    c.z(v[1], m17)

    # v[2] = q18 (live 33 -> 34, 2 free wires!)
    _reclaim(c, v[2])
    in18 = [v[1], word[20], word[21], word[22], word[23], word[24], word[25]]
    H1._emit_prog_1out(c, p18, in18, v[2], dirty_end)
    c.z(v[2], m18)

    # v[3] = q19 (live 34 -> 35, 1 free wire!)
    _reclaim(c, v[3])
    in19 = [v[2], word[21], word[22], word[23], word[24], word[25]]
    H1._emit_prog_1out(c, p19, in19, v[3], dirty_end)
    c.z(v[3], m19)

    # v[4] = q20 (live 35 -> 36, 0 free wires -> 2-gate dirty toggle on F[0]!)
    _reclaim(c, v[4])
    in20 = [v[2], v[3], word[23], word[24], word[25]]
    H1._emit_prog_1out(c, p20, in20, v[4], dirty_end)
    c.z(v[4], m20)

    # 7) Turn word[25] (v[5]) -> q21 IN PLACE (live = 36, exact entry state restored!)
    c.x(v[5])
    c.ccx(v[4], word[24], v[5])

    return info


def build_m6_q36_circuit():
    """Assemble the complete clean-source m=6 Q=36 circuit."""
    t0 = time.time()
    # Configure NORM + DIV1 + DIV2 cleanly
    PN._OPT.update(cu=False, debt=True, code8=True, p1free=True, odd10=True, n25=False)
    F8.G.st_norm = st_norm_q34
    cfg = dict(
        m=6, F1=4, fe=0, hx=0, tk=0, bt=5, br=5, c2=0, cap=36, narrow=1, opt=1, nocorr=1,
        sched1=[0, 0, 0, 1, 2, 3, 4],
        sched2=[0, 0, 0, 1, 2, 3, 4],
        fc2_src=str(SRC),
        _w22ret="w22_k6_m7_bw.json", _uret=1,
    )
    W24._STATE["uret"] = True
    W24._STATE["cfg"] = cfg
    W24._install_uret(F8, K)

    F8._REL.clear()
    rel = F8.relations(cfg)
    c, regs = F8.build(cfg, ["root", "centre", "div1", "div2"], relations=rel)
    X = regs["X"]
    v = regs["v"]
    F = regs["F"]
    y = regs["U"]
    assert len(y) == 20 and len(v) == 6 and len(F) == 4 and c.live == 30 and c.peak <= 36, (c.live, c.peak)

    # H1_M6
    c.tag("H1_M6")
    U = H1.st_h1_m6(c, y, F, v)
    assert len(U) == 21 and c.live == 31 and c.peak <= 36, (c.live, c.peak)

    # MAIN_M6 (stops right after w24 rebuild -> live=36, word[0..24] + v[0..5] + F[0..3] + rest[1]!)
    # Note: reuse st_main_m6_q36 up to word[24] (don't allocate w25 inside MAIN)!
    c.tag("MAIN")
    word25, rest = _st_main_m6_to_w24(c, U, v, F, cfg)
    assert len(word25) == 25 and len(rest) == 1 and c.live == 36 and c.peak <= 36, (len(word25), len(rest), c.live, c.peak)

    fwd_ops = list(c.ops)
    nfwd = len(fwd_ops)

    # END_Q36 (restores exact 36 wires!)
    c.tag("END")
    ep_info = st_end_m6_q36(c, word25, v, F, rest)
    assert c.live == 36 and c.peak <= 36, (c.live, c.peak)

    # UNDO (exact mirror_blocks of stages 1..7!)
    c.tag("UNDO")
    mir = K.Circ.mirror_blocks(fwd_ops, c.blocks)
    c.ops.extend(mir)

    print(f"Built full m=6 Q=36 circuit in {time.time()-t0:.1f}s!", flush=True)
    print(f"  peak={c.peak} next={c.next} stage_peaks={c.stage_peaks}", flush=True)
    print(f"  stage_tofs={c.stage_counts()}", flush=True)
    tot_tof = c.toffolis_exp()
    print(f"  TOTAL expected Toffolis (incl. UNDO) = {tot_tof:.1f}, fine Z_POWs = {len(ep_info['zps'])}", flush=True)
    assert c.peak <= 36 and c.next <= 36, f"QUBIT CAP EXCEEDED: peak={c.peak} next={c.next}"
    return c, X, ep_info


def _st_main_m6_to_w24(c, U, v, F, cfg):
    """Exact copy of st_main_m6_q36 stopping right after w24 rebuild (live=36, returns word[0..24], rest[1:])."""
    from test_main_end_m6_q36 import (
        r25_chain_m6, row24_m6_inplace, cuccaro_d_m6_0clean, cuccaro_tail_0clean,
        _w24_dirty_into, _w23_1clean_into, _emit_i39bw,
    )
    assert len(U) == 21 and len(v) == 6
    m, bt, br = 6, 5, 5
    lowpos = br + 1
    Lz = [None] * (m + 1 - lowpos)
    W = c.alloc(5)

    def pos(p):
        if p <= m:
            if Lz[p - lowpos] is None:
                Lz[p - lowpos] = c.alloc(1)[0]
            return Lz[p - lowpos]
        if p <= 27:
            return U[p - m - 1]
        return W[p - 28]

    dsrc = [A.ONE] + list(v) + [A.ONE]
    Vb = list(v) + [A.ONE]

    r25_chain_m6(c, U[18], U[19], U[20], W, v)
    tgt24_8 = [pos(p) for p in range(24, 32)]
    row24_m6_inplace(c, tgt24_8, W[4], v)
    digit = {24: None, 23: W[4]}

    sig23 = digit[23]
    tgt23 = [pos(p) for p in range(23, 32)]
    A.frame(c, sig23, tgt23); cuccaro_d_m6_0clean(c, v, tgt23); A.frame(c, sig23, tgt23)
    bid23 = len(c.blocks); c.blocks[bid23] = None; c.ops.append(("BBEG", bid23))
    m1_23 = c.hmr(digit[23]); c.free_([digit[23]]); c.ops.append(("BEND", bid23))
    m2_23 = c.bit()
    cs23 = K.Circ(n_fixed=c.next)
    _w24_dirty_into(cs23, v[2], v[3], v[4], v[5], pos(31), digit[23], F[0], digit_mode=True)
    c.blocks[bid23] = list(cs23.ops) + [("Z", digit[23], m2_23), ("NEG", m2_23)]
    digit[23] = None

    sig22 = pos(31)
    tgt22 = [pos(p) for p in range(22, 31)]
    A.frame(c, sig22, tgt22); cuccaro_d_m6_0clean(c, v, tgt22); A.frame(c, sig22, tgt22)
    digit[22] = sig22
    bid22 = len(c.blocks); c.blocks[bid22] = None; c.ops.append(("BBEG", bid22))
    m1_22 = c.hmr(digit[22]); c.free_([digit[22]]); c.ops.append(("BEND", bid22))
    m2_22 = c.bit()
    t0_22 = [w for w in c.free if w != digit[22]][0]
    cs22 = K.Circ(n_fixed=c.next)
    _w23_1clean_into(cs22, v[1], v[2], v[3], v[4], v[5], pos(30), digit[22], t0_22, F[0], F[1], digit_mode=True)
    c.blocks[bid22] = list(cs22.ops) + [("Z", digit[22], m2_22), ("NEG", m2_22)]
    digit[22] = None

    _w22ret = None
    for b in range(21, br, -1):
        sig = pos(b + m + 3)
        tgt = [pos(p) for p in range(b, b + m + 3)]
        if b == 6:
            A.frame(c, sig, tgt); cuccaro_d_m6_0clean(c, v, tgt); A.frame(c, sig, tgt)
        else:
            A.fadd(c, sig, dsrc + [None], tgt)
        digit[b] = sig
        if b == 21 and cfg.get("_w22ret"):
            p22 = F8._M7RET.digit_form(json.load(open(SRC / cfg["_w22ret"])), 21, pos(23 + m))
            F8._i39_rebuild_bw = lambda pg, wd, dirty=F[0]: _emit_i39bw(pg, wd, dirty)
            _w22ret = W24._uret_retire(F8, K, c, digit[21], p22, ("w22", 21), frugal=False)
            digit[21] = None

    sig = pos(br + m + 3)
    tgt = [pos(p) for p in range(br + 1, br + m + 3)]
    A.frame(c, sig, tgt); c.x(sig)
    cuccaro_tail_0clean(c, Vb + [None] * (len(tgt) - len(Vb)), tgt, sig)
    c.x(sig); A.frame(c, sig, tgt)
    digit[br] = sig
    u = list(tgt); tw = len(u)
    for b in range(br - 1, -1, -1):
        kk = max(0, bt - b)
        u = [u[tw - 1]] + u[0:tw - 1]
        src = Vb[kk + 1:]; tgt_r = u[kk + 1:tw]
        A.frame(c, u[0], tgt_r)
        cuccaro_tail_0clean(c, src + [None] * (len(tgt_r) - len(src)), tgt_r, Vb[kk])
        A.frame(c, u[0], tgt_r)
        c.cx(v[0], u[0])
        digit[b] = u[0]
    fin = u[tw - 1]
    for b in range(0, br):
        c.cx(v[0], digit[b])

    word = [fin] + [digit.get(b) for b in range(0, 24)]  # word[0..24] (25 entries, 22..24 None for now!)
    rest = [w for w in u if w not in word]
    for j, w in enumerate(word):
        if w is not None:
            c.x(w)
    if _w22ret is not None:
        word[22] = W24._uret_rebuild(c, _w22ret)
    # Clear rest[0] = word[6] ^ v[0] ^ 1
    c.cx(word[6], rest[0]); c.cx(v[0], rest[0]); c.x(rest[0]); c.free_([rest[0]])
    rest = rest[1:]
    # Rebuild w23 (live 34 -> 35 -> 36 -> 35)
    t23 = c.alloc(1)[0]
    bid23r = len(c.blocks); c.blocks[bid23r] = None; c.ops.append(("BBEG", bid23r))
    t0_23r = c.alloc(1)[0]
    _w23_1clean_into(c, v[1], v[2], v[3], v[4], v[5], word[22], t23, t0_23r, F[0], F[1], digit_mode=False)
    c.free_([t0_23r])
    c.z(t23, m1_22); c.neg(m1_22)
    c.ops.append(("BEND", bid23r))
    c.blocks[bid23r] = [("HMR", t23, m2_22)]
    word[23] = t23
    # Rebuild w24 (live 35 -> 36)
    t24 = c.alloc(1)[0]
    bid24r = len(c.blocks); c.blocks[bid24r] = None; c.ops.append(("BBEG", bid24r))
    _w24_dirty_into(c, v[2], v[3], v[4], v[5], word[23], t24, F[0], digit_mode=False)
    c.z(t24, m1_23); c.neg(m1_23)
    c.ops.append(("BEND", bid24r))
    c.blocks[bid24r] = [("HMR", t24, m2_23)]
    word[24] = t24
    return word, rest


if __name__ == "__main__":
    out_kmx = WORK / "m6_q36_v1.kmx"
    skip_sim = "--skip-sim" in sys.argv
    for i, a in enumerate(sys.argv):
        if a == "--out" and i + 1 < len(sys.argv):
            out_kmx = Path(sys.argv[i + 1])

    c, X, ep_info = build_m6_q36_circuit()

    if not skip_sim:
        xs = np.unique(np.concatenate([
            F8.sample_x(512, seed=7),
            np.array([1, 2, 3, 4, 15, 16, 17, 64, 256, 1024, 4096, 16384, 65536, 262144, 1048576, 3133452], dtype=np.int64),
        ]))
        print(f"Simulating FULL Q=36 circuit on {len(xs)} real + edge inputs (2 random seeds)...", flush=True)
        for seed in (7, 42):
            sim = K.Sim(len(xs), c.next + 2, seed=seed)
            sim.set_word(X, xs)
            sim.run(c.ops)
            ok_x = np.array_equal(sim.get_word(X), xs)
            others = [w for w in range(c.next) if w not in X]
            ok_a = not sim.q[others].any()
            print(f"  seed={seed}: x_restored={ok_x} ancillas_clean={ok_a}", flush=True)
            assert ok_x and ok_a, f"FULL Q=36 SIM FAILED: x={ok_x} anc={ok_a}"

    print(f"Writing {out_kmx}...", flush=True)
    txt = K.kmx_text(c, X)
    out_kmx.write_text(txt, encoding="utf-8")
    print(f"Wrote {out_kmx} ({len(txt)//1024} KB, {txt.count(chr(10))} lines)!", flush=True)
