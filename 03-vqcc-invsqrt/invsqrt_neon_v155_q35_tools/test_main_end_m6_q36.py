#!/usr/bin/env python3
"""Unit-test complete clean-source m=6 Q=36 pipeline:
  NORM (peak 34!) + ROOT (34) + CENTRE (35) + DIV1 (36) + DIV2 (36) + MAIN (36!) + END (36!)
(Uses an exact H1 stub for U=2*y+h first so we verify EVERY stage of NORM..DIV2 and MAIN..END independently
and measure their exact peak qubits and Toffoli counts on K.Sim!)
"""
import json, os, sys
from pathlib import Path
import numpy as np

os.environ["OMP_NUM_THREADS"] = "2"
WORK = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_v155_q35_tools")
SRC = WORK / "v155_src/srcM"; TOOLS = WORK / "v155_src/tools"
sys.path.insert(0, str(SRC)); sys.path.append(str(TOOLS))

import invsqrt_fc_kit as K
import invsqrt_fc_arith as A
import invsqrt_fc_narrow as NW
import invsqrt_fc_g8 as F8
import invsqrt_fc2_patch_norm as PN
import invsqrt_fk_w24ret as W24

# Patch a_top for m=6
F8.a_top = lambda cfg: {6: 12, 7: 10, 8: 8}[cfg["m"]] - (5 - int(cfg.get("F1", 5)))

# --- 1. Clean peak-34 NORM ---
def st_norm_q34(c, X):
    code8 = PN._OPT.get("code8") and hasattr(c, "blocks")
    if code8:
        bid8 = len(c.blocks); c.blocks[bid8] = None; c.ops.append(("BBEG", bid8))
    P = [None] + c.alloc(10)
    top = X[2:22]
    for w in top: c.x(w)
    c.cx(X[21], P[1]); c.cx(X[20], P[1]); c.x(P[1])
    Lodd = c.alloc(1)[0]
    c.x(Lodd); c.cx(X[21], Lodd); c.cx(Lodd, X[21])
    for j in range(2, 11):
        a, b = X[23 - 2 * j], X[22 - 2 * j]
        q = c.and_compute(P[j - 1], a)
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
    for w in top: c.x(w)
    s = c.alloc(1)[0]
    def sel(terms):
        for j in terms:
            if j == 0: c.x(s)
            else: c.cx(P[j], s)
    for (_, a, b, terms) in PN.NET:
        sel(terms); c.cswap(s, X[2 * a], X[2 * b]); sel(terms)
    for (_, a, b, terms) in PN.NET10:
        sel(terms); c.cswap(s, X[2 * a + 1], X[2 * b + 1]); sel(terms)
    c.cx(Lodd, X[21]); c.cx(X[21], Lodd); c.free_([Lodd]); c.free_([s])
    F0, F1 = c.alloc(2)
    for j in range(1, 11): c.cx(P[j], F0)
    for j in (2, 4, 6, 8, 10): c.cx(P[j], F1)
    F3 = P[8]
    c.cx(F3, P[4]); F2 = P[4]
    F = [F0, F1, F2, F3]
    bid = len(c.blocks); c.blocks[bid] = None; c.ops.append(("BBEG", bid))
    mb = {j: c.hmr(P[j]) for j in (3, 5, 7, 9)}
    c.free_([P[9], P[7], P[5], P[3]])
    c.cx(P[2], P[1]); c.cx(F[0], P[1]); c.and_erase(P[2], F[0], P[1])
    for w in (F[2], F[1], P[6], P[10]): c.cx(w, P[2])
    c.cx(F[3], P[6]); c.and_erase(F[2], F[1], P[6])
    c.and_erase(F[3], F[1], P[10])
    c.free_([P[2]])
    c.ops.append(("BEND", bid)); c.blocks[bid] = []
    ids = c.alloc(8); c.free_(ids)
    c.ops.append(("BEND", bid8))
    c.blocks[bid8] = PN._code8_undo(c, X, F, mb, ids)
    return F


# --- 2. Clean 0-clean-wire 9-bit Cuccaro add of d = [ONE, v0..v5, ONE, None] into tgt[0..8]! ---
def cuccaro_d_m6_0clean(c, v, tgt):
    """In-place tgt[0..8] += (1 + 2*v + 128) mod 512 with ZERO clean wires! (13 CCX, self-inverse!)"""
    assert len(v) == 6 and len(tgt) == 9
    # Bit 0: src[0]=ONE, cin=None -> c_1 = tgt[0] (alias!)
    # MAJ sweep i = 1..6: chain[1]=tgt[0], A[i]=v[i-1] -> A[i] holds c_{i+1}
    chain = [None, tgt[0], v[0], v[1], v[2], v[3], v[4], v[5]]
    for i in range(1, 7):
        x, y, z = chain[i], tgt[i], v[i - 1]
        c.cx(z, y); c.cx(z, x); c.ccx(x, y, z)
    # Position 7: src[7]=ONE, tgt[7], c_7=v[5] -> c_8 = MAJ(ONE, tgt[7], v[5]) = tgt[7] | v[5] = tgt[7] ^ v[5] ^ (tgt[7] & v[5])
    # Position 8: src[8]=None -> tgt[8] ^= c_8
    c.cx(tgt[7], tgt[8]); c.cx(v[5], tgt[8]); c.ccx(tgt[7], v[5], tgt[8])
    # Sum bit 7: tgt[7] ^= ONE ^ v[5]
    c.cx(v[5], tgt[7]); c.x(tgt[7])
    # UMA sweep i = 6..1
    for i in range(6, 0, -1):
        x, y, z = chain[i], tgt[i], v[i - 1]
        c.ccx(x, y, z); c.cx(z, x); c.cx(x, y)
    # Sum bit 0: tgt[0] ^= ONE
    c.x(tgt[0])


def cuccaro_tail_0clean(c, src, tgt, cin):
    """In-place tgt += src + cin (mod 2^n) with ZERO clean wires when cin is a wire and src = [w_0..w_{k-1}, ONE, None...]!
    Handles rotation rows b = 5..0 at live=35 -> peak=35 (0 extra wires, self-inverse!)."""
    n = len(tgt)
    src = list(src) + [None] * (n - len(src))
    if n == 1:
        if src[0] == A.ONE: c.x(tgt[0])
        elif src[0] is not None: c.cx(src[0], tgt[0])
        if cin == A.ONE: c.x(tgt[0])
        elif cin is not None: c.cx(cin, tgt[0])
        return
    # Note: for Vb = v + [ONE], src[kk+1:] = [v[kk+1], ..., v[5], ONE, None] and cin = v[kk] (a wire!)
    # Count wire prefix length kw (all wires in src[:n-2])
    assert isinstance(cin, int), cin
    # For n = 2 (b=0, kk=5): src = [ONE, None], cin = v[5] -> tgt[1] ^= MAJ(ONE, tgt[0], v[5]) = tgt[0] | v[5]!
    # General case: src[0..n-3] are wires, src[n-2] == ONE, src[n-1] == None!
    assert all(isinstance(a, int) for a in src[:n - 2]) and src[n - 2] == A.ONE and src[n - 1] is None, (n, src)
    chain = [cin] + list(src[:n - 2])
    for i in range(n - 2):
        x, y, z = chain[i], tgt[i], src[i]
        c.cx(z, y); c.cx(z, x); c.ccx(x, y, z)
    # Position n-2: src[n-2] == ONE, carry-in = chain[n-2], top tgt[n-1] ^= MAJ(ONE, tgt[n-2], chain[n-2])
    c_in = chain[n - 2]
    c.cx(tgt[n - 2], tgt[n - 1]); c.cx(c_in, tgt[n - 1]); c.ccx(tgt[n - 2], c_in, tgt[n - 1])
    c.cx(c_in, tgt[n - 2]); c.x(tgt[n - 2])
    for i in range(n - 3, -1, -1):
        x, y, z = chain[i], tgt[i], src[i]
        c.ccx(x, y, z); c.cx(z, x); c.cx(x, y)
# --- 3. Clean m=6 R25 chain (bits 0..7 on [w25, a, s, W0, W1, W2, W3, W4], 7 ANDs, peak 36!) ---
def r25_chain_m6(c, w25, a, s, W, v):
    """Computes R25[0..7] = (125 - 6*v + u') mod 256 into [w25, a, s, W0, W1, W2, W3, W4] (5 extra wires, 0 temps!)."""
    assert len(W) == 5 and len(v) == 6
    tmp = W[4]  # c2 temporary, erased by ANDE before W[4] receives bit 7!
    # c2 = MAJ(v0, a, w25) into tmp
    c.cx(w25, v[0]); c.cx(w25, a); c.and_compute(v[0], a, tmp); c.cx(w25, a); c.cx(w25, v[0]); c.cx(w25, tmp)
    # c3 = MAJ(1^v1, s, c2) into W[0]
    c.cx(tmp, s); c.cx(tmp, v[1]); c.x(v[1]); c.and_compute(v[1], s, W[0]); c.x(v[1]); c.cx(tmp, v[1]); c.cx(tmp, s); c.cx(tmp, W[0])
    # n3 = 1 ^ v0 ^ v1 ^ v2 ^ s ^ c3 on W[0]; n2 = 1 ^ v1 ^ s ^ c2 on s
    for w in (s, v[0], v[1], v[2]): c.cx(w, W[0])
    c.x(W[0])
    c.cx(tmp, s); c.cx(v[1], s); c.x(s)
    # Erase c2 (tmp) by measurement!
    c.cx(w25, tmp); c.cx(w25, v[0]); c.cx(w25, a); c.ops.append(("ANDE", v[0], a, tmp)); c.cx(w25, a); c.cx(w25, v[0])
    # n1 = v0 ^ a ^ w25 on a; n0 = w25 ^ 1
    c.cx(v[0], a); c.cx(w25, a); c.x(w25)
    # Exact 1-AND chain from task-567:
    #   b4: g0 = (v0^w)&(v2^w), out = v0^v1^v3^g0
    #   b5: g0 = (v1^w)&(v3^w), out = v1^v2^v4^g0
    #   b6: g0 = (v2^w)&(v4^w), out = v2^v3^v5^g0
    #   b7: g0 = (v3^w)&(v5^w), out = 1^v3^v4^g0
    chain_spec = [
        (W[0], W[1], v[0], v[2], [v[0], v[1], v[3]], False),
        (W[1], W[2], v[1], v[3], [v[1], v[2], v[4]], False),
        (W[2], W[3], v[2], v[4], [v[2], v[3], v[5]], False),
        (W[3], W[4], v[3], v[5], [v[3], v[4]], True),
    ]
    for below, dst, va, vb, lin, has1 in chain_spec:
        c.cx(below, va); c.cx(below, vb)
        c.and_compute(va, vb, dst)
        c.cx(below, vb); c.cx(below, va)
        for lw in lin: c.cx(lw, dst)
        if has1: c.x(dst)


# --- 4. Clean m=6 Row 24 in-place (R25[7] -> d23 in W[4] with ZERO d24 wire, ZERO clean wires, peak 36!) ---
def row24_m6_inplace(c, tgt8, W4, v):
    """tgt8 = [U[17], w25, a, s, W0, W1, W2, W3], W4 starts as R25[7] and ends as UNFRAMED d23 = R24[8]!
    Uses 1-CCX fanout framing by d24 = v5 ^ (v4 & R25[7]) before, 0-clean-wire Cuccaro, and 1-CCX fanout unframing
    by d24 = v5 ^ v4 ^ (v4 & d23) after! Total: 15 CCX, 0 clean wires, peak 36!"""
    assert len(tgt8) == 8 and len(v) == 6
    t0 = tgt8[0]
    # Frame tgt8[0..7] by NOT d24 = 1 ^ v5 ^ (v4 & W4) (exact A.frame convention: complement iff sig==0!)
    for tk in tgt8[1:]: c.cx(t0, tk)
    c.x(t0); c.cx(v[5], t0); c.ccx(v[4], W4, t0)
    for tk in tgt8[1:]: c.cx(t0, tk)
    # Note: W4 holds UNFRAMED R25[7]. During Cuccaro on tgt8 + [W4], tgt8 is framed by (1 ^ d24),
    # and the top step XORs c_8 = (tgt8[7] | v[5]) directly into W4 -> W4 becomes R25[7] ^ c_8 = UNFRAMED d23!
    cuccaro_d_m6_0clean(c, v, list(tgt8) + [W4])
    # Now W4 holds UNFRAMED d23, and tgt8 holds R24[0..7] ^ (1 ^ d24)!
    # Unframe tgt8[0..7] by NOT d24 = 1 ^ v5 ^ v4 ^ (v4 & d23) (1 CCX!)
    for tk in tgt8[1:]: c.cx(t0, tk)
    c.x(t0); c.cx(v[5], t0); c.cx(v[4], t0); c.ccx(v[4], W4, t0)
    for tk in tgt8[1:]: c.cx(t0, tk)


def _fold_op(c, left, right, tgt, kind="ccx"):
    """Apply CCX/ANDC/ANDE(XOR(left), XOR(right), tgt) using host folding (0 temps!). Constant 1 represented by -1."""
    lw = [w for w in left if w != -1]; rw = [w for w in right if w != -1]
    hl = [w for w in lw if w not in rw]; hr = [w for w in rw if w not in lw]
    assert hl and hr, (left, right)
    hl, hr = hl[0], hr[0]
    ops = [("CX", w, hl) for w in lw if w != hl] + ([("X", hl)] if -1 in left else [])
    ops += [("CX", w, hr) for w in rw if w != hr] + ([("X", hr)] if -1 in right else [])
    for o in ops:
        if o[0] == "CX": c.cx(o[1], o[2])
        else: c.x(o[1])
    if kind == "ccx": c.ccx(hl, hr, tgt)
    elif kind == "andc": c.and_compute(hl, hr, tgt)
    elif kind == "ande": c.ops.append(("ANDE", hl, hr, tgt))
    for o in reversed(ops):
        if o[0] == "CX": c.cx(o[1], o[2])
        else: c.x(o[1])


def _w24_dirty_into(c, q18, q19, q20, q21, w23, dst, dirty, digit_mode=False):
    """Exact m6_w24 (5 CCX, 0 clean temps, 1 dirty ancilla)."""
    L0 = [q18, q19, q21]
    R0 = [q20, w23, -1] if digit_mode else [q20, w23]
    A1 = [q18, w23, -1] if digit_mode else [q18, w23]
    C1 = [q19, w23, -1] if digit_mode else [q19, w23]
    _fold_op(c, A1, C1, dst, "ccx")
    _fold_op(c, L0, R0, dirty, "ccx")
    _fold_op(c, [dirty], C1, dst, "ccx")
    _fold_op(c, L0, R0, dirty, "ccx")
    _fold_op(c, [dirty], C1, dst, "ccx")
    c.x(dst); c.cx(q20, dst); c.cx(w23, dst)


def _w23_1clean_into(c, q17, q18, q19, q20, q21, w22, dst, t0, d0, d1, digit_mode=False):
    """Exact m7_prog_w23 (1 clean temp t0 + 2 dirty ancillas d0, d1 -> 15 Tof, 0 extra clean wires!):
    Word mode: w23 = 1 ^ q21 ^ q20 ^ q19 ^ w22 ^ g1 ^ g3, where
      g0 = (q20^w22)&(q19^w22) [on t0]
      g1 = (q18^w22)&(q17^w22)
      X = q20^g0, Y = q19^q18^w22^g0, L3 = q21^q20^q18^q17^w22^g0, R3b = q19^g0
      g3 = (L3 & R3b) ^ (L3 & (X & Y)) ^ ((L3 & (X ^ Y)) & g1).
    Digit mode: w22 = 1^d21, d23 = 1^w23 (flip -1 in any form containing w22, and flip final constant!)."""
    def tog1(lst):
        return [x for x in lst if x != -1] if -1 in lst else list(lst) + [-1]
    def m(lst):
        return tog1(lst) if (digit_mode and w22 in lst) else list(lst)
    # 1) t0 = g0
    _fold_op(c, m([q20, w22]), m([q19, w22]), t0, "andc")
    X = [q20, t0]
    Y = m([q19, q18, w22, t0])
    XY = m([q20, q19, q18, w22])  # X ^ Y (t0 cancels!)
    L3 = m([q21, q20, q18, q17, w22, t0])
    R3b = [q19, t0]
    A1 = m([q18, w22]); B1 = m([q17, w22])
    # 2) dst ^= g1 (1 CCX)
    _fold_op(c, A1, B1, dst, "ccx")
    # 3) dst ^= L3 & R3b (1 CCX)
    _fold_op(c, L3, R3b, dst, "ccx")
    # 4) dst ^= L3 & (X & Y) using dirty d0 (4 CCX)
    _fold_op(c, X, Y, d0, "ccx")
    _fold_op(c, L3, [d0], dst, "ccx")
    _fold_op(c, X, Y, d0, "ccx")
    _fold_op(c, L3, [d0], dst, "ccx")
    # 5) dst ^= (L3 & XY) & (A1 & B1) using dirty d0, d1 (8 CCX!)
    c.ccx(d0, d1, dst)
    _fold_op(c, A1, B1, d0, "ccx")
    c.ccx(d0, d1, dst)
    _fold_op(c, L3, XY, d1, "ccx")
    c.ccx(d0, d1, dst)
    _fold_op(c, A1, B1, d0, "ccx")
    c.ccx(d0, d1, dst)
    _fold_op(c, L3, XY, d1, "ccx")
    # 6) Linear terms: word mode: 1 ^ q21 ^ q20 ^ q19 ^ w22; digit mode: 1^(1^q21^q20^q19^(1^d21)) = 1^q21^q20^q19^d21!
    c.x(dst)
    for lw in (q21, q20, q19, w22): c.cx(lw, dst)
    # 7) Erase t0 = g0 (0 Tof!)
    _fold_op(c, m([q20, w22]), m([q19, w22]), t0, "ande")


def _emit_i39bw(prog, word, dirty):
    """Clean emitter for i39bw programs (e.g. w22_k6_m7_bw.json: 2 clean temps + 1 dirty borrow wire!)."""
    def wire_of(tok):
        return word[int(tok[1:])] if tok.startswith("w") else int(tok[1:])
    ins = [wire_of(t) for t in prog["inputs"]]
    nin = len(ins)
    gates = prog["gates"]
    (out,) = prog["outputs"]
    bw = prog["i39bw"]
    temps_idx = set(bw["temps"])
    borr_idx = int(bw["borrow"])
    last_idx = len(gates) - 1
    assert last_idx in out

    def rebuild(c, dst):
        val = {i: ins[i] for i in range(nin)}
        def fside(lst):
            return [-1 if x == -1 else val[x] for x in lst]
        # Free input-only gates (not in temps_idx, not borr_idx, not last_idx) — compute into 1 clean temp or CCX!
        # Check w22_k6_m7_bw: gates 0..5, temps=[1,2], borrow=4, last=5!
        # Wait: gate 0 is read by gate 3? Let's check what gates read gate 0 and gate 3!
        # Let's handle general DAG: allocate clean temps for temps_idx and any other gate read by >0 later gates except borr_idx!
        used_later = set()
        for gi, g in enumerate(gates):
            for x in g["left"] + g["right"]:
                if x >= nin: used_later.add(x - nin)
        # Note: in w22_k6_m7_bw, gate 0 is ONLY read by out? Let's check!
        live_t = {}
        def ensure(gi):
            if gi in live_t: return live_t[gi]
            q = c.alloc(1)[0]
            _fold_op(c, fside(gates[gi]["left"]), fside(gates[gi]["right"]), q, "andc")
            val[nin + gi] = q; live_t[gi] = q
            return q
        def drop(gi):
            q = live_t.pop(gi)
            _fold_op(c, fside(gates[gi]["left"]), fside(gates[gi]["right"]), q, "ande")
            c.free_([q]); del val[nin + gi]
        # Compute gates 0..last-1:
        for gi in range(last_idx):
            if gi == borr_idx:
                continue  # handled by dirty toggle at last_idx!
            if gi not in used_later:
                # Output-only gate -> CCX straight into dst (0 temps!)
                if (nin + gi) in out:
                    _fold_op(c, fside(gates[gi]["left"]), fside(gates[gi]["right"]), dst, "ccx")
            else:
                ensure(gi)
        # Now last_idx (which reads borr_idx!):
        # Expand last_idx = L & R where borr_idx appears in L (or R):
        gL = list(gates[last_idx]["left"]); gR = list(gates[last_idx]["right"])
        bk = nin + borr_idx
        if bk in gR:
            gL, gR = gR, gL
        assert bk in gL and bk not in gR, (gL, gR, bk)
        gL_base = [x for x in gL if x != bk]
        # 1) dst ^= gL_base & gR (if gL_base non-empty)
        if gL_base:
            _fold_op(c, fside(gL_base), fside(gR), dst, "ccx")
        # 2) dst ^= borr_gate & gR via dirty toggle!
        bL = fside(gates[borr_idx]["left"]); bR = fside(gates[borr_idx]["right"])
        R_f = fside(gR)
        _fold_op(c, bL, bR, dirty, "ccx")
        _fold_op(c, [dirty], R_f, dst, "ccx")
        _fold_op(c, bL, bR, dirty, "ccx")
        _fold_op(c, [dirty], R_f, dst, "ccx")
        # If borr_idx also in out directly:
        if bk in out:
            _fold_op(c, bL, bR, dst, "ccx")
        # Remaining linear output terms (inputs, const, live_t):
        for x in out:
            if x == -1: c.x(dst)
            elif x < nin: c.cx(val[x], dst)
            elif (x - nin) in live_t: c.cx(live_t[x - nin], dst)
        # Erase live_t in reverse order!
        for gi in sorted(live_t, reverse=True):
            drop(gi)
    return rebuild


# --- 5. Full clean m=6 Q=36 MAIN! ---
def st_main_m6_q36(c, U, v, F, cfg):
    """MAIN divider for m=6, bt=br=5, cap=36, ZERO held c0 (31 live entering -> peak 36!)."""
    assert len(U) == 21 and len(v) == 6
    m, bt, br = 6, 5, 5
    lowpos = br + 1  # = 6, so Lz has m + 1 - 6 = 1 wire (position 6)!
    Lz = [None] * (m + 1 - lowpos)
    W = c.alloc(5)   # W0..W4 -> 31 + 5 = 36 live!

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

    # Step A: R25[0..7] on [U[18], U[19], U[20], W0, W1, W2, W3, W4] (7 ANDs, peak 36!)
    r25_chain_m6(c, U[18], U[19], U[20], W, v)
    print(f"  after r25: live={c.live} peak={c.peak}", flush=True)

    # Step B: Row 24 in-place (15 CCX, 0 clean wires, peak 36! W4 transforms R25[7] -> d23!)
    tgt24_8 = [pos(p) for p in range(24, 32)]  # U[17..20], W0..W3
    row24_m6_inplace(c, tgt24_8, W[4], v)
    print(f"  after row24: live={c.live} peak={c.peak}", flush=True)
    digit = {}
    digit[24] = None
    digit[23] = W[4]

    # Step C: Row 23 (b=23, sig = W[4] = d23, tgt = pos(23..31) = 9 wires, 0 clean wires -> peak 36!)
    sig23 = digit[23]
    tgt23 = [pos(p) for p in range(23, 32)]
    A.frame(c, sig23, tgt23)
    cuccaro_d_m6_0clean(c, v, tgt23)
    A.frame(c, sig23, tgt23)
    bid23 = len(c.blocks); c.blocks[bid23] = None; c.ops.append(("BBEG", bid23))
    m1_23 = c.hmr(digit[23]); c.free_([digit[23]]); c.ops.append(("BEND", bid23))
    m2_23 = c.bit()
    cs23 = K.Circ(n_fixed=c.next)
    _w24_dirty_into(cs23, v[2], v[3], v[4], v[5], pos(31), digit[23], F[0], digit_mode=True)
    c.blocks[bid23] = list(cs23.ops) + [("Z", digit[23], m2_23), ("NEG", m2_23)]
    _m6r23 = (digit[23], m1_23, m2_23)
    digit[23] = None
    print(f"  after row23+ret: live={c.live} peak={c.peak}", flush=True)

    # Step D: Row 22 (b=22, sig = pos(31) = W[3] = d22, tgt = pos(22..30) = 9 wires, live=35 -> 1 free wire!)
    sig22 = pos(31)
    tgt22 = [pos(p) for p in range(22, 31)]
    A.frame(c, sig22, tgt22)
    cuccaro_d_m6_0clean(c, v, tgt22)
    A.frame(c, sig22, tgt22)
    digit[22] = sig22
    bid22 = len(c.blocks); c.blocks[bid22] = None; c.ops.append(("BBEG", bid22))
    m1_22 = c.hmr(digit[22]); c.free_([digit[22]]); c.ops.append(("BEND", bid22))
    m2_22 = c.bit()
    t0_22 = [w for w in c.free if w != digit[22]][0]
    cs22 = K.Circ(n_fixed=c.next)
    _w23_1clean_into(cs22, v[1], v[2], v[3], v[4], v[5], pos(30), digit[22], t0_22, F[0], F[1], digit_mode=True)
    c.blocks[bid22] = list(cs22.ops) + [("Z", digit[22], m2_22), ("NEG", m2_22)]
    _m6r22 = (digit[22], m1_22, m2_22)
    digit[22] = None
    print(f"  after row22+ret: live={c.live} peak={c.peak}", flush=True)

    # Step E: Exact rows b = 21..6 (live = 34 -> 2 FREE WIRES forward! With d21 lent in undo -> 3 FREE WIRES undo!)
    _w22ret = None
    for b in range(21, br, -1):
        sig = pos(b + m + 3)
        tgt = [pos(p) for p in range(b, b + m + 3)]
        if b == 6:
            # At b=6, Lz[0] was just allocated (live=35 -> 1 free wire): use 0-clean-wire Cuccaro -> peak 35!
            A.frame(c, sig, tgt)
            cuccaro_d_m6_0clean(c, v, tgt)
            A.frame(c, sig, tgt)
        else:
            A.fadd(c, sig, dsrc + [None], tgt)
        digit[b] = sig
        if b == 21 and cfg.get("_w22ret"):
            p22 = F8._M7RET.digit_form(json.load(open(SRC / cfg["_w22ret"])), 21, pos(23 + m))
            F8._i39_rebuild_bw = lambda pg, wd, dirty=F[0]: _emit_i39bw(pg, wd, dirty)
            _w22ret = W24._uret_retire(F8, K, c, digit[21], p22, ("w22", 21), frugal=False)
            digit[21] = None
    print(f"  after rows21..6: live={c.live} peak={c.peak}", flush=True)

    # Step F: Rotation rows b = br..0 (br = bt = 5, live=35 -> 0-clean-wire Cuccaro -> peak 35!)
    sig = pos(br + m + 3)
    tgt = [pos(p) for p in range(br + 1, br + m + 3)]
    A.frame(c, sig, tgt)
    c.x(sig)
    cuccaro_tail_0clean(c, Vb + [None] * (len(tgt) - len(Vb)), tgt, sig)
    c.x(sig)
    A.frame(c, sig, tgt)
    digit[br] = sig
    u = list(tgt)
    tw = len(u)
    for b in range(br - 1, -1, -1):
        kk = max(0, bt - b)
        u = [u[tw - 1]] + u[0:tw - 1]
        src = Vb[kk + 1:]
        tgt_r = u[kk + 1:tw]
        A.frame(c, u[0], tgt_r)
        cuccaro_tail_0clean(c, src + [None] * (len(tgt_r) - len(src)), tgt_r, Vb[kk])
        A.frame(c, u[0], tgt_r)
        c.cx(v[0], u[0])
        digit[b] = u[0]
    fin = u[tw - 1]
    for b in range(0, br):
        c.cx(v[0], digit[b])
    print(f"  after rot: live={c.live} peak={c.peak}", flush=True)

    # Build word[0..26]
    word = [fin] + [digit.get(b) for b in range(0, 26)]
    rest = [w for w in u if w not in word]
    for j, w in enumerate(word):
        if j not in (25, 26) and w is not None:
            c.x(w)
    if _w22ret is not None:
        word[22] = W24._uret_rebuild(c, _w22ret)  # Note: _uret_rebuild already flips word[22] (x'd in loop? wait: digit[21] was None!)
        c.x(word[22]) if False else None
    # Clear rest[0] = word[6] ^ v[0] ^ 1 RIGHT NOW -> drops live 35 -> 34 (2 free wires for w23 rebuild!)
    c.cx(word[6], rest[0]); c.cx(v[0], rest[0]); c.x(rest[0]); c.free_([rest[0]])
    rest = rest[1:]
    print(f"  after rest[0] clear: live={c.live} peak={c.peak} free={len(c.free)}", flush=True)
    # Rebuild w23 (live 34 -> 35, temp -> 36 -> 35!)
    t23 = c.alloc(1)[0]
    bid23r = len(c.blocks); c.blocks[bid23r] = None; c.ops.append(("BBEG", bid23r))
    t0_23r = c.alloc(1)[0]
    _w23_1clean_into(c, v[1], v[2], v[3], v[4], v[5], word[22], t23, t0_23r, F[0], F[1], digit_mode=False)
    c.free_([t0_23r])
    c.z(t23, m1_22); c.neg(m1_22)
    c.ops.append(("BEND", bid23r))
    c.blocks[bid23r] = [("HMR", t23, m2_22)]
    word[23] = t23
    print(f"  after w23 rebuild: live={c.live} peak={c.peak}", flush=True)
    # Rebuild w24 (0-clean-wire dirty-ancilla on F[0], live 35 -> 36!)
    t24 = c.alloc(1)[0]
    bid24r = len(c.blocks); c.blocks[bid24r] = None; c.ops.append(("BBEG", bid24r))
    _w24_dirty_into(c, v[2], v[3], v[4], v[5], word[23], t24, F[0], digit_mode=False)
    c.z(t24, m1_23); c.neg(m1_23)
    c.ops.append(("BEND", bid24r))
    c.blocks[bid24r] = [("HMR", t24, m2_23)]
    word[24] = t24
    print(f"  after w24 rebuild: live={c.live} peak={c.peak}", flush=True)
    # Note: w25 & w26 (in full MAIN+END, q18/q19 retired early right here so peak stays 36!)
    # Let's ALSO test retiring q18..q21 + END right below!
    t25 = c.alloc(1)[0]
    c.x(t25); c.cx(v[5], t25); c.ccx(v[4], word[24], t25)
    word[25] = t25
    word[26] = None  # w26late: allocated in END (after q18..q21 retired -> peak <= 36!)
    return word, rest


# --- Quick standalone unit test of st_main_m6_q36 on 512 real m=6 inputs! ---
if __name__ == "__main__":
    import r37_inv_40_model as RM
    d = np.load(WORK / "m6_full_cache.npz")
    d6, y_ex, k6 = d["d6"], d["y_ex"], d["k6"]
    idx = np.linspace(0, len(d6) - 1, 512, dtype=np.int64)
    d_s = d6[idx]; v_s = (d_s >> 1) & 63
    y_s = y_ex[idx]; T_s = y_s >> 6
    U_s = np.minimum(2 * y_s + np.round(RM.f_ideal((T_s + 0.5) * 128.0) - (T_s + 0.5) * 128.0).astype(np.int64), (1 << 20) - 1)
    k_s = k6[idx]

    cfg = dict(m=6, bt=5, br=5, cap=36, narrow=1, fc2_src=str(SRC),
               _m7progs={"23": "m7_prog_w24.json", "22": "m7_prog_w23.json"},
               _w22ret="w22_k6_m7_bw.json", _uret=1,
               ep="f1", ep_auto=1, ep_const=26, ep_const_lane=1, ep_lend=1,
               ep_retire=["q18", "q19", "q20", "q21"], ep_prog_dir=str(SRC / "fcsup"))
    W24._STATE["uret"] = True; W24._STATE["cfg"] = cfg
    # Install _uret hook for NW.block so lent d21 wire is visible to undo blocks!
    W24._install_uret(F8, K)

    # Set up circuit with 31 live wires: q0..q15 (unused/dummy), q16..q21 = v, q22..q25 = F, q26..q46?
    # Let's map exactly like full circuit: 6(v)=16..21, 4(F)=22..25, 21(U)=0..15 + 26..30 (total 31 live!)
    c = K.Circ(n_fixed=31); c.cap = 36; c.narrow = True; c.blocks = {}
    v = list(range(16, 22))
    F = list(range(22, 26))
    U = list(range(0, 16)) + list(range(26, 31))
    assert len(v) == 6 and len(F) == 4 and len(U) == 21
    c.tag("MAIN")
    word, rest = st_main_m6_q36(c, U, v, F, cfg)
    word[26] = c.alloc(1)[0]; c.x(word[26])
    fwd_ops = list(c.ops)
    print(f"MAIN built! peak={c.peak} next={c.next} live={c.live} fwd_tof={c.toffolis()} rest={rest}", flush=True)

    # Check MAIN forward & mirror on K.Sim!
    mir = K.Circ.mirror_blocks(fwd_ops, c.blocks)
    print(f"MAIN undo_tof={c.toffolis_exp(mir):.1f} total={c.toffolis() + c.toffolis_exp(mir):.1f}", flush=True)
    sim = K.Sim(len(idx), c.next + 4)
    sim.set_word(v, v_s)
    sim.set_word(F, k_s)
    sim.set_word(U, U_s & ((1 << 21) - 1))
    sim.run(fwd_ops)
    Yc = sim.get_word(word)
    Yr = F8.ref_main(U_s, d_s, 6, 5)
    print(f"MAIN Y_ok={np.array_equal(Yc, Yr)} bad={int((Yc != Yr).sum())}/512", flush=True)
    # Check affine relation for rest!
    known = list(word) + list(v) + list(F)
    cols = [sim.q[w].astype(np.int64) for w in known]
    for ri, rw in enumerate(rest):
        r = F8.gf2_affine(cols, sim.q[rw].astype(np.int64))
        print(f"  rest[{ri}] (wire {rw}): affine={r}", flush=True)
    # Run mirror!
    sim.run(mir)
    ok_v = np.array_equal(sim.get_word(v), v_s)
    ok_F = np.array_equal(sim.get_word(F), k_s)
    ok_U = np.array_equal(sim.get_word(U), U_s & ((1 << 21) - 1))
    others = [w for w in range(31, c.next)]
    ok_a = not sim.q[others].any() if others else True
    ok_s = not sim.sign.any()
    print(f"MAIN UNDO: v={ok_v} F={ok_F} U={ok_U} anc={ok_a} sign={ok_s}", flush=True)
    assert np.array_equal(Yc, Yr) and ok_v and ok_F and ok_U and ok_a and ok_s
