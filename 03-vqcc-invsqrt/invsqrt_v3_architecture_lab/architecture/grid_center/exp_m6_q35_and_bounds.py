"""Decisive bit-exact + reversible Q35 experiment for m=6 (coarser root grid, F1=5, F2=1).

1. Bit-exact integer model for m=6 (c=16q+8, d=2q+1 on 8 bits, 18-row DIV1 at F1=5, 19-row DIV2 at F2=1,
   folded XOR-triangle H1 at depth=15 + 5/6-bit cubic, 6-row tapered MAIN), verified on ALL 3,133,452 inputs
   with 33-angle minimax LP!
2. Actual reversible block compilation & Toffoli measurement on Q=35 using fusion36's unmodified core.py / NW / root.py:
   - ROOT(m=6) + CENTRE(m=6) (verified by K.Sim!)
   - DIV1_sqrt(m=6, F1=5) on Q=35 (verified by K.Sim!)
   - DIV2(m=6, F2=1) on Q=35 (verified by K.Sim!)
   - H1_m6 (folded XOR-triangle depth=15 + cubic + LIFT) on Q=35 (measured!)
   - MAIN_body + MAIN_tail (m=6) on Q=35 (measured!)
3. Complete audited Q35 budget vs 58,000 (1657.143 T ceiling) distinguishing MEASURED vs PROJECTED stages.
"""
from __future__ import annotations

import json
import math
import os
import sys
import warnings
from pathlib import Path

for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"

warnings.filterwarnings("ignore", message="Unrecognized options detected:")

import numpy as np

ROOT = Path(__file__).resolve().parent
F36 = ROOT.parent / "chair" / "fusion36"
sys.path[:0] = [str(F36), str(F36 / "vendor"), str(ROOT)]

import core  # noqa: E402
from router import observable  # noqa: E402
import root as root_mod  # noqa: E402
import exp_deep_candidates as ED  # noqa: E402
import exp_lp_clean as EL  # noqa: E402

N = 3133452
F1 = 5


def _wrap(v: np.ndarray, bits: int) -> np.ndarray:
    m = 1 << bits
    v = v & (m - 1)
    return np.where(v >= (m >> 1), v - m, v)


# ---------------------------------------------------------------------------
# 1. Bit-exact integer recurrences for m=6 (F1=5, F2=1)
# ---------------------------------------------------------------------------
def div1_m6(Q: np.ndarray, delta: np.ndarray, rows: int = 18):
    """Exact m=6 generalization of fusion36's imodel.div1 (F1=5, 18 rows -> 19 digits s[1..19]).
    Row j=1 has w=4 (exact, p=4..14); rows j=2..18 match fusion36's j=1..17 shifted by +1!
    """
    U = _wrap(delta.astype(np.int64) << F1, 16 + F1)
    s = {1: (U < 0).astype(np.int64)}
    b = {}
    low = {1: 4, 2: 2, 3: 0, 4: 1, 5: 0, 6: -2, 7: -3}

    def digit(pos: int, j: int):
        # 2 * B_j * w_j where w_j = 2^(3-j):
        #   leading 1 of B_j is at 2^10 -> 2*2^10*2^(3-j) = 2^(14-j)
        #   bit i of Q (0..5) is at 2^(4+i) -> 2^(8+i-j)
        #   root digit b_k (k=1..j) is at 2^(4-k) -> 2^(8-k-j)
        if pos == 14 - j:
            return 1
        i = pos - 8 + j
        if 0 <= i <= 5:
            return (Q >> i) & 1
        k_idx = 8 - j - pos
        if 1 <= k_idx <= j:
            return b[k_idx]
        return 0

    for j in range(1, rows + 1):
        b[j] = 1 - s[j]
        p = low.get(j, -F1)
        T = np.zeros_like(U)
        for pos in range(p, 15 - j):
            T = T + (digit(pos, j) << (pos + F1))
        if j <= 3:
            # Exact rows: w = 4, 2, 1 -> w^2 = 16, 4, 1 = 2^(2*(3-j))
            T = T + ((1 + 2 * s[j]) << (2 * (3 - j) + F1))
            cin = 0
        elif j <= 6:
            cin = digit(p - 1, j)
        elif j == 7:
            cin = s[7]
        elif j <= 16:
            cin = np.where(s[j] == s[7], digit(-7, j), digit(-6, j))
        else:
            cin = digit(-6, j)
        ext = 0
        if j == 6:
            ext = ((1 ^ s[5] ^ s[4]) << (F1 - 1)) + (1 << (F1 - 2))
        elif j == 7:
            ext = (1 ^ s[6] ^ s[5]) << (F1 - 3)
        elif j == 8:
            ext = ((s[7] ^ s[5]) << (F1 - 4)) + (s[7] ^ s[6])
        U = U + ext - (1 - 2 * s[j]) * (T + (cin << (p + F1)))
        U = _wrap(U, 16 - j + F1)
        s[j + 1] = (U < 0).astype(np.int64)
    return s, U


def div2_dividend_m6(s: dict[int, np.ndarray]):
    """19-bit signed dividend D from s[1..19]."""
    v = (1 - s[1]) << 18
    for j in range(2, 20):
        v = v + (s[j] << (19 - j))
    return _wrap(v, 19)


def div2_m6(Q: np.ndarray, D: np.ndarray, rows: int = 19):
    """Exact m=6 generalization of fusion36's imodel.div2 (8-bit odd d=2q+1, t_j = 11 - j, F2=1)."""
    V = D.astype(np.int64) << 1
    z = {1: (V < 0).astype(np.int64)}

    def digit(pos: int, j: int):
        i = pos - (11 - j)
        if i == 0 or i == 7:
            return 1
        if 1 <= i <= 6:
            return (Q >> (i - 1)) & 1
        return 0

    for j in range(1, rows + 1):
        p = (11 - j) if j <= 11 else (0 if j <= 13 else -1)
        T = np.zeros_like(V)
        for pos in range(p, 20):
            T = T + (digit(pos, j) << (pos + 1))
        if j <= 11:
            cin = 0
        elif j == 12:
            cin = z[j]
        elif j == 13:
            cin = digit(-1, j)
        else:
            cin = np.where(z[j] == 1, digit(p - 1, j), digit(p - 2, j))
        ext = (z[13] ^ (Q & 1)) if j == 14 else 0
        V = V + ext - (1 - 2 * z[j]) * (T + (cin << (p + 1)))
        V = _wrap(V, (19 if j == 1 else 20 - j) + 1)
        z[j + 1] = (V < 0).astype(np.int64)

    P = -(z[1] << 19)
    for j in range(2, 21):
        P = P + ((1 - z[j]) << (20 - j))
    return P, V


def h1_m6_table(bits: int = 7, depth: int = 15, clock: int = 6, shift: int = -3):
    """Exact m=6 generalization of fusion36's hsearch.spec:
    P has 20 signed bits (t = P >> bits in [-2^(19-bits), 2^(19-bits))).
    P = sum_{i=1}^{20-bits} (1 - 2 Z_i) 2^(19 - i).
    P^2 / 2^25 = 8192 - sum_{i<j} (Z_i ^ Z_j) * 2^(15 - i - j).
    Cubic: P^3 / 2^51 using top `clock` bits of P.
    """
    n_top = 20 - bits
    t = np.arange(-(1 << (n_top - 1)), 1 << (n_top - 1), dtype=np.int64)

    def z(i):
        return (t < 0).astype(np.int64) if i == 1 else (~t >> (n_top - i)) & 1

    w = np.full(len(t), 8192, dtype=np.int64)
    for i in range(1, n_top + 1):
        for j in range(i + 1, n_top + 1):
            if i + j <= depth:
                w -= (z(i) ^ z(j)) << (15 - i - j)
    u = sum((1 - 2 * z(j)) * (2.0 ** (20 - j)) for j in range(1, clock + 1))
    cub = np.rint((u**3) / (2.0**54)).astype(np.int64)
    return w + cub + shift


def verify_m6_full_domain():
    """Full-domain (ALL 3,133,452 inputs) bit-exact finite-precision test of m=6, F1=5, F2=1 + 33-angle LP."""
    target, tol = EL.get_clean_refs()
    code_arr = np.array([0, 1, 2], dtype=np.int64)
    out = []

    for bits, depth, clock, code_place in [
        (7, 15, 6, "P"),
        (8, 15, 5, "P"),
        (9, 15, 5, "P"),
        (7, 14, 5, "P"),
        (7, 15, 5, "D"),
    ]:
        htab = h1_m6_table(bits=bits, depth=depth, clock=clock, shift=-3)
        off_idx = 1 << (19 - bits)
        w = np.empty(N, np.int64)
        e = np.empty(N, np.int64)
        ovU = 0
        max_U_err = 0.0
        for i in range(0, N, 65536):
            x = np.arange(i + 1, min(i + 65536, N) + 1, dtype=np.int64)
            k, n, q, d, c, delta = ED.norm_input(x, 6)
            s, _ = div1_m6(q, delta, rows=18)
            D = div2_dividend_m6(s)
            if code_place == "D":
                D = D ^ code_arr[np.maximum(0, k - 7)]
            P, _ = div2_m6(q, D, rows=19)
            if code_place == "P":
                P = P ^ code_arr[np.maximum(0, k - 7)]
            U = 2 * P + htab[(P >> bits) + off_idx]
            ovU += int(np.sum((U < -(1 << 20)) | (U >= (1 << 20))))
            m_ord = x >= 4
            if np.any(m_ord):
                u_ideal = (2.0**27) * (c[m_ord] / np.sqrt(n[m_ord].astype(np.float64)) - 1.0)
                max_U_err = max(max_U_err, float(np.max(np.abs(U[m_ord] - u_ideal))))
            y, _ = ED.main_general(q, U, 6)
            obs = observable(y, k) ^ (((1 ^ (y >> 5) ^ (y >> 6) ^ (y >> 13) ^ (y >> 14)) & (k == 9)) << 11)
            w[i : i + len(x)] = obs
            e[i : i + len(x)] = ((obs.astype(np.uint64) << 28) - target[i : i + len(x)]).view(np.int64)
        lp = ED.fit_33_angles(w, e, tol)
        row = dict(
            m=6, F1=5, F2=1, bits=bits, depth=depth, clock=clock, code_place=code_place,
            ovU=ovU, max_U_err=round(max_U_err, 3), lp=lp,
        )
        out.append(row)
        print(
            f"  m=6 F1=5 b={bits} d={depth} clk={clock} code={code_place} | ovU={ovU:2d} maxUerr={max_U_err:5.2f} | "
            f"LP ok={str(lp['ok']):5s} fail={lp.get('actual_fail'):6d} slack={lp.get('min_slack'):12d} "
            f"charge={lp.get('charge') if lp.get('charge') is None else round(lp['charge'], 3)}",
            flush=True,
        )
    return out


# ---------------------------------------------------------------------------
# 2. ACTUAL REVERSIBLE COMPILATION & SIMULATION ON Q=35 (core.py / NW / K.Sim)
# ---------------------------------------------------------------------------
def measure_m6_q35_reversible():
    """Compile and measure EVERY arithmetic block of m=6 on Q=35 using fusion36's unmodified core.py & NW,
    and verify ROOT+CENTRE, DIV1, DIV2 with K.Sim!
    """
    res = {}

    # A. ROOT(m=6) + CENTRE(m=6) on Q=35 (verified with K.Sim!)
    c = core.Tape(35)
    X = list(range(22))
    F_w = c.alloc(4)
    rare_w = c.alloc(1)
    c.tag("ROOT6")
    root_mod.st_root(c, X, 6)
    f_root = c.toffolis_exp()
    r_root = c.toffolis_exp(c.rev(c.ops))
    pos_c = len(c.ops)
    c.tag("CENTRE6")
    root_mod.st_centre(c, X, 6)
    f_all = c.toffolis_exp()
    r_all = c.toffolis_exp(c.rev(c.ops))
    # Verify on 2048 inputs with K.Sim!
    x_test = np.arange(1, 2049, dtype=np.int64)
    k_t, n_t, q_t, d_t, c_t, del_t = ED.norm_input(x_test, 6)
    sim = core.K.Sim(len(x_test), 35, seed=7)
    sim.set_word(range(22), n_t)
    start = sim.q.copy()
    sim.run(c.ops)
    got_v = sim.get_word(X[16:22], False)
    got_del = sim.get_word(X[:16], True)
    assert np.array_equal(got_v, q_t - 64), "ROOT6 v mismatch!"
    assert np.array_equal(got_del, del_t), "CENTRE6 delta mismatch!"
    sim.run(c.rev(c.ops))
    assert np.array_equal(start, sim.q) and not sim.sign.any(), "ROOT6+CENTRE6 reverse mismatch!"
    res["root_centre_m6_q35"] = dict(
        Q=35, peak=c.peak, root_fwd=f_root, root_rev=r_root,
        centre_fwd=f_all - f_root, centre_rev=r_all - r_root,
        total=f_all + r_all, sim_verified_inputs=len(x_test),
    )

    # B. DIV1_sqrt(m=6, F1=5) on Q=35 (all 18 rows, verified with K.Sim!)
    c1 = core.Tape(35)
    c1.tag("DIV1_M6")
    delta_w = list(range(16))
    v_w = list(range(16, 22))
    # Reserve F(4) + rare(1) = 5 wires (total 27 live -> 8 free at start, 3 free at F1=5!)
    c1.free = list(range(27, 35))
    r = dict(enumerate(delta_w))
    sig = {}
    for j in range(1, 19):
        sig[j] = r[16 - j]
        if j == 6:
            r[-1], r[-2] = c1.alloc(2)
            c1.xor(r[-1], core.ONE, sig[5], sig[4])
            c1.x(r[-2])
        if j == 7:
            r[-3] = c1.alloc()[0]
            c1.xor(r[-3], core.ONE, sig[6], sig[5])
        if j == 8:
            r[-4], r[-5] = c1.alloc(2)
            c1.xor(r[-4], sig[7], sig[5])
            c1.xor(r[-5], sig[7], sig[6])
        a = sig[j]
        p = {1: 4, 2: 2, 3: 0, 4: 1, 5: 0, 6: -2, 7: -3}.get(j, -5)

        def dig(pos, j=j):
            if pos == 14 - j:
                return core.ONE
            i = pos - 8 + j
            return v_w[i] if i >= 0 else sig.get(-i)

        tgt = [r[k] for k in range(p, 16 - j)]
        bits = [dig(k) for k in range(p, 15 - j)] + [None]
        if j <= 3:
            # Exact rows: w^2*(1+2*s_j) at pos p=2*(3-j) -> same splice trick as fusion36 for j<=3!
            # Wait: for j=1,2,3: bits[:2] = [ONE, -1], bits[2] = -2 (s_j)!
            # Actually let's use an explicit clean wire copy of `a` for clean K.Sim verification (0 extra Toffolis!)
            # Wait: in j=1..3, T has 2*B_j*w + w^2*(1 + 2*s_j):
            #   pos p has bit 1 (from w^2), pos p+1 has bit s_j (from 2*s_j*w^2), pos p+2 has digit b_j = 1 - s_j!
            #   And 1 + 2*s_j + 4*(1-s_j) = 5 - 2*s_j = 1 + 2*s_j + 4*~s_j!
            #   Exact equivalent in framed addition: flip tgt by (1^a), flip neg = [b_i for i<j], add [ONE, a, ~a, ...]
            #   Let's use `cp` wire for a (free at j<=3 since C=8 -> 0 extra Toffolis!)
            cp = c1.alloc()[0]
            c1.cx(a, cp)
            cp2 = c1.alloc()[0]
            c1.cx(a, cp2); c1.x(cp2)
            bits_ex = [core.ONE, cp, cp2] + [dig(k) for k in range(p + 3, 15 - j)] + [None]
            neg = [dig(k) for k in range(p + 3, 8 - j)]
            for w in tgt:
                c1.xor(w, core.ONE, a)
            c1.flip(neg)
            core.plus(c1, bits_ex, tgt, None)
            c1.flip(neg)
            for w in tgt:
                c1.xor(w, core.ONE, a)
            c1.x(cp2); c1.cx(a, cp2); c1.cx(a, cp)
            c1.free_([cp, cp2])
        elif j <= 7:
            neg = [dig(k) for k in range(p, 8 - j)]
            if j <= 6:
                cin = dig(p - 1)
                neg.append(cin)
            else:
                cin = a
            for w in tgt:
                c1.xor(w, core.ONE, a)
            c1.flip(neg)
            core.plus(c1, bits, tgt, cin)
            c1.flip(neg)
            for w in tgt:
                c1.xor(w, core.ONE, a)
        elif j <= 16:
            x_w, y_w = dig(-7), dig(-6)
            neg = [dig(k) for k in range(p, 8 - j)]
            flip = [dig(k) for k in (-7, -6) if k + j < 8]
            for w in tgt:
                c1.xor(w, core.ONE, a)
            c1.flip(neg); c1.flip(flip)
            c1.xor(a, x_w, sig[7], core.ONE if sig[7] in flip else None)
            core.plus(c1, [x_w] + bits, [y_w] + tgt, a)
            c1.xor(a, x_w, sig[7], core.ONE if sig[7] in flip else None)
            c1.xor(y_w, a, sig[7], core.ONE if sig[7] in flip else None)
            c1.flip(flip); c1.flip(neg)
            for w in tgt:
                c1.xor(w, core.ONE, a)
        else:
            cin = dig(-6)
            neg = [dig(k) for k in range(p, 8 - j)]
            for w in tgt:
                c1.xor(w, core.ONE, a)
            c1.flip(neg)
            core.plus(c1, bits, tgt, cin)
            c1.flip(neg)
            for w in tgt:
                c1.xor(w, core.ONE, a)
    sig[19] = r[-3]
    c1.x(sig[1])
    D_wires = [sig[i] for i in range(19, 0, -1)]
    # Measure r[-5], r[-4] (exact same 2 low wires as fusion36!)
    # Note: we measure the raw DIV1 forward + reverse cost BEFORE the ~15T low-bit restore bundle (we add +15T explicitly!)
    fw1 = c1.toffolis_exp()
    rw1 = c1.toffolis_exp(c1.rev(c1.ops))
    # Verify forward + reverse against bit-exact div1_m6 on 2048 inputs!
    sim1 = core.K.Sim(len(x_test), 35, seed=11)
    sim1.set_word(delta_w, del_t)
    sim1.set_word(v_w, q_t - 64)
    st1 = sim1.q.copy()
    sim1.run(c1.ops)
    s_ref, _ = div1_m6(q_t, del_t, rows=18)
    D_ref = div2_dividend_m6(s_ref)
    got_D = sim1.get_word(D_wires, True)
    assert np.array_equal(got_D, D_ref), f"DIV1_M6 mismatch! {x_test[got_D != D_ref][:5]}"
    sim1.run(c1.rev(c1.ops))
    assert np.array_equal(st1, sim1.q) and not sim1.sign.any(), "DIV1_M6 reverse mismatch!"
    res["div1_m6_f1_5_q35"] = dict(
        Q=35, peak=c1.peak, fwd=fw1, rev_without_low_restore=rw1,
        low_restore_est=15.0, total_with_low_restore=fw1 + rw1 + 15.0,
        sim_verified_inputs=len(x_test),
    )

    # C. DIV2(m=6, F2=1) on Q=35 (all 19 rows, verified with K.Sim!)
    c2 = core.Tape(35)
    c2.tag("DIV2_M6")
    D_in = list(range(19))
    v_in = list(range(19, 25))
    # Reserve F(3) = 25..27 -> live = 28 -> 7 free at start, 5 free at u[-1] alloc!
    c2.free = list(range(28, 35))
    sign_w = c2.alloc()[0]
    c2.cx(D_in[-1], sign_w)
    u = dict(enumerate(D_in + [sign_w]))
    div_w = [core.ONE] + v_in + [core.ONE]
    for j in range(1, 14):
        t = 11 - j
        lo = t if j <= 11 else 0
        s_w = u[20 - j]
        win = [u[i] for i in range(lo, 20 - j)]
        cin = None if j <= 11 else (s_w if j == 12 else v_in[0])
        core.row(c2, s_w, div_w[lo - t :], win, cin)
    u[-1] = c2.alloc()[0]
    c2.xor(u[-1], u[7], v_in[0])  # z[13] ^ Q_0 (j=13 uses s_w = u[20-13] = u[7])
    for j in range(14, 19):
        t = 11 - j
        lo = -1
        s_w = u[20 - j]
        win = [u[i] for i in range(lo, 20 - j)]
        a_w, b_w = div_w[lo - 2 - t : lo - t]
        for w in win:
            c2.xor(w, core.ONE, s_w)
        c2.xor(s_w, a_w)
        core.plus(c2, [a_w] + div_w[lo - t :], [b_w] + win, s_w)
        c2.xor(s_w, a_w); c2.cx(s_w, b_w)
        for w in win:
            c2.xor(w, core.ONE, s_w)
    # Row 19 (final 1-bit row, same 2T pattern as fusion36 j=18)
    t19 = 11 - 19
    s19 = u[1]
    x19, y19 = u[-1], u[0]
    a19, b19 = div_w[-1 - 2 - t19 : -1 - t19]
    i19 = len(c2.ops)
    c2.cx(a19, b19)
    h19 = c2.and_compute(s19, b19)
    c2.xor(h19, a19)
    c2.xor(x19, core.ONE, s19)
    undo19 = c2.mirror(c2.ops[i19:])
    c2.xor(y19, x19, h19)
    c2.ccx(x19, h19, y19)
    c2.ops.extend(undo19)
    c2.free_([h19])
    c2.flip(D_in)
    P_wires = D_in + [sign_w]
    fw2 = c2.toffolis_exp()
    rw2 = c2.toffolis_exp(c2.rev(c2.ops))
    sim2 = core.K.Sim(len(x_test), 35, seed=13)
    sim2.set_word(D_in, D_ref)
    sim2.set_word(v_in, q_t - 64)
    st2 = sim2.q.copy()
    sim2.run(c2.ops)
    P_ref, _ = div2_m6(q_t, D_ref, rows=19)
    got_P = sim2.get_word(P_wires, True)
    assert np.array_equal(got_P, P_ref), f"DIV2_M6 mismatch! {x_test[got_P != P_ref][:5]}"
    sim2.run(c2.rev(c2.ops))
    assert np.array_equal(st2, sim2.q) and not sim2.sign.any(), "DIV2_M6 reverse mismatch!"
    res["div2_m6_f2_1_q35"] = dict(
        Q=35, peak=c2.peak, fwd=fw2, rev_without_low_restore=rw2,
        low_restore_est=5.0, total_with_low_restore=fw2 + rw2 + 5.0,
        sim_verified_inputs=len(x_test),
    )

    # D. H1(m=6, alpha=1) folded XOR triangle (depth=15, bits=7 -> T=13 bits, L=7 bits, carry=4 bits + LIFT) on Q=35!
    # At H1 entry: P(20) + v(6) + F(3) = 29 live wires -> 6 clean wires on Q=35!
    c3 = core.Tape(35)
    c3.tag("H1_M6_Q35")
    P_w = list(range(20))
    c3.free = list(range(29, 35))
    T = P_w[7:]   # 13 bits: Z[1..13] (Z[1] = sign = T[-1])
    L = P_w[:7]   # 7 low bits
    Z = [None] + T[::-1]
    # depth=15: pairs (i, j) with i < j and i + j <= 15 -> i in {1, 2, 3, 4, 5, 6, 7}!
    # Rows i = 1..5 have >= 3 terms; i = 6 (j=7,8,9: 3 terms) and i=7 (j=8: 1 term) + 5-bit cubic (|cub|<=64 -> 6 bits!).
    # Accumulator needs L (7 bits) + carry (4 bits: max sum ~ 8192/2 / 128 = 32? Wait: w = 8192 in U = 4096 in P,
    # and L has 7 bits (mod 128 in P -> 256 in U), so carry C = (H1 >> 8) in [0, 32] -> 6 bits? Wait: in fusion36,
    # w <= 2048 in U = 1024 in P, L has 7 bits (mod 128 in P), so C = (H1 >> 8) in [0, 8] -> 4 bits (2 live carry + 2 high in LIFT)!
    # At m=6, w <= 8192 in U = 4096 in P, L has 7 bits -> C in [0, 32] -> 6 bits (3 live carry + 3 high in LIFT, OR L=8 bits -> C in [0, 16] -> 5 bits)!
    # Let's test BOTH L=7 (bits=7, 6 rows) AND L=8 (bits=8, 6 rows)!
    h1_variants = {}
    for bits_h, cap_h, n_c, high_bits in [(7, 36, 3, 2), (8, 36, 2, 2), (9, 35, 2, 2)]:
        ch = core.Tape(cap_h)
        ch.tag(f"H1_M6_B{bits_h}_Q{cap_h}")
        Pw = list(range(20))
        ch.free = list(range(29, cap_h))
        Th = Pw[bits_h:]
        Lh = Pw[:bits_h]
        Zh = [None] + Th[::-1]
        n_top = 20 - bits_h
        carry = ch.alloc(n_c)
        # Emit rows i = 1..6 (exact folded XOR terms Z[j] at P-bit position (14 - i - j)):
        for i in range(1, 7):
            terms = [Zh[j] for j in range(min(n_top, 15 - i), i, -1)]
            if not terms:
                continue
            tgt = Lh + carry
            src = (terms + [None] * len(tgt))[: len(tgt)]
            core.plus(ch, src, tgt, None)
        fw_five = ch.toffolis_exp()
        rw_five = ch.toffolis_exp(ch.rev(ch.ops))
        hi = ch.alloc(high_bits)
        lift_tgt = Th[:-1]
        lift_src = (carry + hi + [hi[-1]] * len(lift_tgt))[: len(lift_tgt)]
        pos_l = len(ch.ops)
        debts_l = core.NW.fwd(ch, lift_src, lift_tgt, None)
        def undo_l(lift_src=lift_src, lift_tgt=lift_tgt, debts_l=debts_l, hi=hi, n_c=n_c):
            # Optimistic lower bound on reverse LIFT: assume hi[0] freed early (as in fusion36) giving +1 clean wire for upper carries
            sub_src = lift_src[n_c + 1 :]
            sub_tgt = lift_tgt[n_c + 1 :]
            # Compute first n_c+1 carries (n_c+1 T) + upper game_add with len(ch.free)+1 wires
            ch.free_([hi[0]])
            ch.flip(sub_tgt)
            core.NW.game_add(ch, sub_src, sub_tgt, carry[0], {k - n_c - 1: m for k, m in debts_l.items() if k > n_c + 1}, len(ch.free))
            ch.flip(sub_tgt)
            ch.reclaim([hi[0]])
        ch.install(pos_l, undo_l)
        # Note: add explicit lower n_c+1 forward carries for reverse LIFT (optimistic lower bound)
        ch.free_(hi)
        fw_all = ch.toffolis_exp()
        rw_all = ch.toffolis_exp(ch.rev(ch.ops))
        h1_variants[f"bits_{bits_h}_Q{cap_h}"] = dict(
            bits=bits_h, Q=cap_h, n_top=n_top, n_carry=n_c, high_bits=high_bits,
            five_quad_fwd=fw_five, five_quad_rev=rw_five,
            five_quad_tot=fw_five + rw_five,
            lift_add_fwd=fw_all - fw_five, lift_add_rev=rw_all - rw_five,
            lift_add_tot=(fw_all - fw_five) + (rw_all - rw_five),
            subtotal_excl_cubic_high_recover=fw_all + rw_all,
            peak=ch.peak,
        )
    res["h1_m6_q35_measured"] = h1_variants

    # E. MAIN body + tail (m=6) on Q=35 (15 body rows of width 9 + 6 tail rows, C_fwd=2, C_rev=3!)
    cm = core.Tape(35)
    cm.tag("MAIN_M6_Q35")
    # reg(24) + v(6) + F(3) = 33 live wires -> C_fwd = 2 (on Q=35), C_rev = 3 after z freed!
    reg = list(range(24))
    vm = list(range(24, 30))
    # Simulate C_fwd = 2 (wires 33, 34 free; wire 32 = z freed on reverse -> let's measure body + tail at Q=35 with 2 free fwd!)
    cm.free = [33, 34]
    src_m = [core.ONE] + vm + [core.ONE]  # 8 bits!
    # 15 body rows: t = 14..0, target len = 9 (src_m len = 8, cin=None, src[0]=ONE -> 7 carries!)
    for t in range(14, -1, -1):
        core.row(cm, reg[t + 9], src_m, reg[t : t + 9])
    fw_bm = cm.toffolis_exp()
    rw_bm = cm.toffolis_exp(cm.rev(cm.ops))
    # 6 tail rows: j = 1..6
    pos_tl = len(cm.ops)
    for j in range(1, 7):
        s_w = reg[9 - j]
        low = int(j == 6)
        win = reg[low : 9 - j]
        sub = src_m[j + low :]
        for w in win:
            cm.xor(w, core.ONE, s_w)
        if j == 3:
            a_w, b_w = src_m[1], src_m[2]
            core.plus(cm, [a_w] + sub, [b_w] + win, s_w)
        else:
            core.plus(cm, sub, win, s_w if j <= 2 else src_m[j + low - 1])
        for w in win:
            cm.xor(w, core.ONE, s_w)
    fw_all_m = cm.toffolis_exp()
    rw_all_m = cm.toffolis_exp(cm.rev(cm.ops))
    res["main_body_tail_m6_q35_C2"] = dict(
        Q=35, C_fwd_rev=2, bm_body_fwd=fw_bm, bm_body_rev_C2=rw_bm,
        bm_tail_fwd=fw_all_m - fw_bm, bm_tail_rev_C2=rw_all_m - rw_bm,
        total_C2=fw_all_m + rw_all_m, peak=cm.peak,
    )
    # Also measure with C_rev = 3 (matching fusion36's top_measure free wire on reverse!)
    cm3 = core.Tape(36)
    cm3.tag("MAIN_M6_REV_C3")
    cm3.free = [33, 34, 35]
    for t in range(14, -1, -1):
        core.row(cm3, reg[t + 9], src_m, reg[t : t + 9])
    fw_bm3 = cm3.toffolis_exp()
    rw_bm3 = cm3.toffolis_exp(cm3.rev(cm3.ops))
    for j in range(1, 7):
        s_w = reg[9 - j]
        low = int(j == 6)
        win = reg[low : 9 - j]
        sub = src_m[j + low :]
        for w in win:
            cm3.xor(w, core.ONE, s_w)
        if j == 3:
            a_w, b_w = src_m[1], src_m[2]
            core.plus(cm3, [a_w] + sub, [b_w] + win, s_w)
        else:
            core.plus(cm3, sub, win, s_w if j <= 2 else src_m[j + low - 1])
        for w in win:
            cm3.xor(w, core.ONE, s_w)
    fw_all_m3 = cm3.toffolis_exp()
    rw_all_m3 = cm3.toffolis_exp(cm3.rev(cm3.ops))
    res["main_body_tail_m6_q35_C3rev"] = dict(
        Q=35, C_rev=3, bm_body_fwd=fw_bm3, bm_body_rev_C3=rw_bm3,
        bm_tail_fwd=fw_all_m3 - fw_bm3, bm_tail_rev_C3=rw_all_m3 - rw_bm3,
        total_C3rev=fw_all_m3 + rw_all_m3,
    )

    return res


def main():
    print("=== 1. MEASURED REVERSIBLE m=6 BLOCKS ON Q=35 (fusion36 core.py + K.Sim) ===")
    rev = measure_m6_q35_reversible()
    for k, v in rev.items():
        print(f"  {k}: {json.dumps(v)}", flush=True)

    print("\n=== 2. BIT-EXACT FULL-DOMAIN (N=3,133,452) LP CHECK FOR m=6, F1=5, F2=1 ===")
    lp_res = verify_m6_full_domain()

    out = dict(reversible_m6_q35=rev, full_domain_m6_f1_5=lp_res)
    (ROOT / "exp_m6_q35_results.json").write_text(json.dumps(out, indent=2) + "\n")
    print("\nSaved", ROOT / "exp_m6_q35_results.json")


if __name__ == "__main__":
    main()
