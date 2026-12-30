"""Exact K.Sim-verified reversible DIV1 for lambda=3 Scaled-Root Pade (f=4, 18 steps),
using zero-cost diagonal folding (exact stream.splice for (s_m, ~s_m, 1) just like fusion36)!"""
import os, sys, json, time
for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"

from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
FUSION = ROOT.parent / "chair" / "fusion36"
sys.path.insert(0, str(FUSION))
sys.path.insert(0, str(ROOT))

from core import Tape, row, plus, ONE, K, NW
from stream import splice
from reversible_bench import mul3_inplace
from fit_pade_models import inputx, div1_lambda3


def _inc_window(c, win):
    """Exact in-place increment (win += 1 mod 2^n) using <= 2 ancillas via recursive half-split."""
    n = len(win)
    if n <= 12:
        plus(c, [ONE] + [None] * (n - 1), win)
        return
    # Split at k = 7 (or n//2): increment lo with carry-out co, increment hi by co, uncompute co!
    # Uncompute co = AND(~win[:k]) using only 2 ancillas via HMR + undo? No, 1-ancilla or 3-ancilla!
    # Wait: with k = 6, AND of 6 wires uses only 4 ancillas; with k = 5, only 3 ancillas!
    # For n = 13: k = 5 -> win[:5] (5 bits) + co (1 bit) -> plus on 6 bits, then win[5:] (8 bits <= 12!).
    # For n = 17: k = 6 -> win[:6] + co (7 bits), then win[6:] (11 bits <= 12!).
    k = n - 11  # ensures n - k = 11 <= 12, and k <= 6 for n <= 17!
    co = c.alloc()[0]
    plus(c, [ONE] + [None] * k, win[:k] + [co])
    plus(c, [co] + [None] * (n - k - 1), win[k:])
    c.flip(win[:k])
    ts = []
    cur = win[0]
    for i in range(1, k - 1):
        t = c.and_compute(cur, win[i])
        ts.append((cur, win[i], t))
        cur = t
    c.ccx(cur, win[k - 1], co)
    for a, b, t in reversed(ts):
        c.and_erase(a, b, t)
    c.flip(win[:k])
    c.free_([co])


def _row_spliced(c, s, src, tgt, cin=None):
    """Same as core.row, materializing -1 (s) and -2 (~s) on clean wire(s) (0 extra T!)."""
    has_m1 = any(x == -1 for x in src)
    has_m2 = any(x == -2 for x in src)
    w1 = w2 = None
    if has_m1:
        w1 = c.alloc()[0]
        c.cx(s, w1)
    if has_m2:
        w2 = c.alloc()[0]
        c.cx(s, w2)
        c.x(w2)
    src2 = [w1 if x == -1 else (w2 if x == -2 else x) for x in src]
    row(c, s, src2, tgt, cin)
    if has_m2:
        c.x(w2)
        c.cx(s, w2)
        c.free_([w2])
    if has_m1:
        c.cx(s, w1)
        c.free_([w1])


def build_div1_l3(f=4, cap=36):
    c = Tape(cap)
    c.tag("MUL3_DELTA")
    k_ws = c.alloc(4)  # 22..25 (4 scale bits; rare freed before DIV1)
    g_lo = list(range(15))
    q_ws = list(range(15, 22))
    r15, r16 = c.alloc(2)
    c.cx(g_lo[14], r15)
    c.cx(g_lo[14], r16)
    r_list = g_lo + [r15, r16]
    mul3_inplace(c, r_list, chunk=4)
    c.flip(r_list)
    _inc_window(c, r_list)

    c.tag("DIV1_L3")
    r17 = c.alloc()[0]
    c.cx(r_list[16], r17)
    r = {i: w for i, w in enumerate(r_list + [r17])}

    d8, d9 = c.alloc(2)
    c.x(d8)
    S_hi = q_ws + [d8, d9]
    sig = {}

    # m = 0: r + 64 - sigma_0 * (64*d) = r - (q<<7) if s0=0 else r + ((q+1)<<7)
    # Exact 1-row fold using cin = sig[0] on r[7..16]! (0 separate diag cost!)
    sig[0] = r[17]
    row(c, sig[0], q_ws + [ONE], [r[p] for p in range(7, 17)], cin=sig[0])
    # S_hi <- S_hi - sigma_0 (-1 if s0=0, +1 if s0=1)
    for w in S_hi:
        c.xor(w, ONE, sig[0])
    plus(c, [ONE] + [None] * (len(S_hi) - 1), S_hi)
    for w in S_hi:
        c.xor(w, ONE, sig[0])

    # m = 1: r + 16 - sigma_1 * (32*S_1). S_1 is odd (bit0=1 at pos 5), diag=+16 at pos 4!
    # Unsigned addend at pos 4..14 is [ONE, s1] + S_hi!
    sig[1] = r[16]
    _row_spliced(c, sig[1], [ONE, -1] + S_hi, [r[p] for p in range(4, 16)])
    # S_hi <- S_hi + s1
    plus(c, [sig[1]] + [None] * (len(S_hi) - 1), S_hi)

    # m = 2: diag +4 at pos 2, subtract sigma_2 * (S_hi << 5) on r[5..14]!
    sig[2] = r[15]
    _inc_window(c, [r[p] for p in range(2, 15)])
    row(c, sig[2], S_hi, [r[p] for p in range(5, 15)])
    # S_hi <- S_hi - (1 - s2)
    c.x(sig[2])
    c.flip(S_hi)
    plus(c, [sig[2]] + [None] * (len(S_hi) - 1), S_hi)
    c.flip(S_hi)
    c.x(sig[2])

    c.x(sig[2])  # sig[2] now holds bit0 = ~s_2
    for m in range(3, 18):
        sig[m] = r[17 - m]
        shift_S = 6 - m
        lo_raw = 8 - 2 * m  # lowest ONE of S_m << shift_S
        diag_pos = 6 - 2 * m
        # When diag_pos >= -f (m=3,4,5 for f=4), fold diag into row via [ONE, -2, -1] at (diag_pos, diag_pos+1, lo_raw)!
        has_diag = diag_pos >= -f
        eff_lo = max(-f, diag_pos if has_diag else lo_raw)
        for pos in range(-1, eff_lo - 1, -1):
            if pos not in r:
                r[pos] = c.alloc()[0]

        def s_dig(p, m=m):
            if 1 <= p <= 9:
                return S_hi[p - 1]
            if p == 0:
                return sig[2]
            if -(m - 3) <= p <= -1:
                return sig[2 - p]
            if p == -(m - 2):
                return ONE
            return None

        win = [r[pos] for pos in range(eff_lo, 17 - m)]
        if has_diag:
            # pos = diag_pos -> ONE; diag_pos+1 -> -2 (~s_m); lo_raw -> -1 (s_m); above -> s_dig!
            src = []
            for pos in range(eff_lo, 17 - m):
                if pos == diag_pos:
                    src.append(ONE)
                elif pos == diag_pos + 1:
                    src.append(-2)
                elif pos == lo_raw:
                    src.append(-1)
                else:
                    src.append(s_dig(pos - shift_S))
            _row_spliced(c, sig[m], src, win, None)
        else:
            src = [s_dig(pos - shift_S) for pos in range(eff_lo, 17 - m)]
            cin = s_dig(eff_lo - 1 - shift_S) if eff_lo > lo_raw else None
            row(c, sig[m], src, win, cin)

    # Erase r[-f .. -2] (r[-1] is LSB of 19-bit U_int!)
    c.tag("DIV1_L3_RES")
    at = len(c.ops)
    erased = [r[pos] for pos in range(-f, -1)]
    hm = [c.hmr(w) for w in erased]

    def restore_low():
        for m in range(3, 18):
            shift_S = 6 - m
            lo_raw = 8 - 2 * m
            diag_pos = 6 - 2 * m
            has_diag = diag_pos >= -f
            eff_lo = max(-f, diag_pos if has_diag else lo_raw)
            if eff_lo >= -1:
                continue

            def s_dig(p, m=m):
                if 1 <= p <= 9:
                    return S_hi[p - 1]
                if p == 0:
                    return sig[2]
                if -(m - 3) <= p <= -1:
                    return sig[2 - p]
                if p == -(m - 2):
                    return ONE
                return None

            win = [r[pos] for pos in range(eff_lo, -1)]
            s = sig[m]
            if has_diag:
                src = []
                for pos in range(eff_lo, -1):
                    if pos == diag_pos: src.append(ONE)
                    elif pos == diag_pos + 1: src.append(-2)
                    elif pos == lo_raw: src.append(-1)
                    else: src.append(s_dig(pos - shift_S))
                w1 = w2 = None
                if any(x == -1 for x in src):
                    w1 = c.alloc()[0]; c.cx(s, w1)
                if any(x == -2 for x in src):
                    w2 = c.alloc()[0]; c.cx(s, w2); c.x(w2)
                src2 = [w1 if x == -1 else (w2 if x == -2 else x) for x in src]
                for w in win: c.xor(w, ONE, s)
                if len(win) == 1:
                    c.xor(win[0], src2[0])
                elif len(win) == 2:
                    NW.fwd(c, src2, win, None)
                else:
                    NW.game_add(c, src2, win, None, {}, len(c.free))
                for w in win: c.xor(w, ONE, s)
                if w2 is not None:
                    c.x(w2); c.cx(s, w2); c.free_([w2])
                if w1 is not None:
                    c.cx(s, w1); c.free_([w1])
            else:
                src = [s_dig(pos - shift_S) for pos in range(eff_lo, -1)]
                cin = s_dig(eff_lo - 1 - shift_S) if eff_lo > lo_raw else None
                for w in win: c.xor(w, ONE, s)
                if len(win) == 1:
                    c.xor(win[0], src[0], cin)
                elif len(win) == 2:
                    NW.fwd(c, src, win, cin)
                else:
                    NW.game_add(c, src, win, cin, {}, len(c.free))
                for w in win: c.xor(w, ONE, s)
        for w, bit in zip(erased, hm):
            c.z(w, bit)

    c.install(at, restore_low)
    c.free_(erased)
    c.x(sig[2])

    c.tag("RESTORE_Q")
    c.x(sig[2])
    plus(c, [sig[2]] + [None] * (len(S_hi) - 1), S_hi)
    c.x(sig[2])
    c.flip(S_hi)
    plus(c, [sig[1]] + [None] * (len(S_hi) - 1), S_hi)
    c.flip(S_hi)
    for w in S_hi:
        c.cx(sig[0], w)
    plus(c, [ONE] + [None] * (len(S_hi) - 1), S_hi)
    for w in S_hi:
        c.cx(sig[0], w)
    c.x(d8)
    c.free_([d8, d9])

    U_out = [r[pos] for pos in range(-1, 18)]
    c.flip(U_out[:-1])
    return c, U_out


if __name__ == "__main__":
    x = np.arange(4, 4 + 16384, dtype=np.int64)
    k, n, q_arr, d_arr, g_arr = inputx(x)
    out = []
    for f, cap in [(4, 36), (4, 37), (4, 38), (3, 36)]:
        try:
            c, U_out = build_div1_l3(f=f, cap=cap)
        except Exception as e:
            print(f"DIV1_L3(f={f}, Q={cap}): FAILED ({e})", flush=True)
            out.append(dict(f=f, cap=cap, error=str(e)))
            continue
        fw = c.toffolis_exp()
        bw = c.toffolis_exp(c.rev(c.ops))
        st = c.summary()
        expect_U = div1_lambda3(g_arr, d_arr, f=f)
        sim = K.Sim(len(x), cap, seed=501 + f)
        sim.set_word(range(15), g_arr)
        sim.set_word(range(15, 22), q_arr - 128)
        sim.set_word(range(22, 26), k)
        before = sim.q.copy()
        sim.run(c.ops)
        got_U = sim.get_word(U_out, True)
        mism = int((got_U != expect_U).sum())
        assert mism == 0, f"mismatch {mism}: got={got_U[got_U!=expect_U][:4]} exp={expect_U[got_U!=expect_U][:4]}"
        assert not sim.q[c.free].any()
        sim.run(c.rev(c.ops))
        assert np.array_equal(before, sim.q) and not sim.sign.any() and not sim.ang.any()
        rec = dict(f=f, cap=cap, peak=c.peak, free_end=len(c.free), fwd=fw, rev=bw, total=fw + bw, stages=[(s[0], round(s[3],2), round(s[4],2)) for s in st], verified=len(x))
        out.append(rec)
        print(f"DIV1_L3(f={f}, Q={cap}): fwd={fw:.2f}, rev={bw:.2f}, total={fw+bw:.2f} stages={rec['stages']} [VERIFIED {len(x)}]", flush=True)
    (ROOT / "div1_l3_measured.json").write_text(json.dumps(out, indent=2) + "\n")
    print("Saved div1_l3_measured.json")
