"""Complete verification of:
  1. K.Sim-verified Tape(36) zero-padded 24-bit 3-free-wire router (router24_zeropad):
     exact Toffoli count, zero qubit/phase/HMR-sign errors across 4 random seeds & all k in 0..9!
  2. Full-domain (all 3,133,449 ordinary inputs x=4..3,133,452) cutting-plane minimax LP verification
     of zero-padded 24-bit y (R=32 rotations) for T1 (U20 + perfFIVE) and T2 (U19 + perfFIVE).
"""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import json
import math
import sys
import time
from pathlib import Path
import numpy as np
from scipy.optimize import linprog

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent.parent
FUSION = REPO / "architecture" / "chair" / "fusion36"
sys.path.insert(0, str(FUSION))
sys.path.insert(0, str(FUSION / "vendor"))

from core import Tape, K, ONE
from lanes import pair
from numeric import M, reference

MAX_X = 3133452
CHUNK = 65536


def rot_price(n_rot: int, margin_ticks: float, direct_t: int = 1) -> float:
    if margin_ticks <= 0:
        return float("inf")
    eps = math.pi * margin_ticks / (2**64) / n_rot
    return direct_t * 0.25 + (n_rot / 4.0) * (0.56 * math.log2(1.0 / eps) + 5.3)


def observable24_zeropad(y24_var: np.ndarray, k: np.ndarray, allow_k9_j0_j8: bool = True) -> np.ndarray:
    """Zero-padded 24-bit shifted observable w' = ((1<<24) | y24_var) << k.
    If allow_k9_j0_j8=True, uses the 2-T-cheaper k=9 aliases on j'=0 (weight 2^29 = 0.001*tol(9))
    and j'=8 (weight 2^37 = 0.25*tol(9), or 0 if exact).
    Let's verify EXACT zero padding everywhere except j'=0 at k=9 (weight 0.001*tol(9)) and j'=8 at k=9!
    """
    y_full = (1 << 24) | y24_var.astype(np.int64)
    w = y_full << k
    if allow_k9_j0_j8:
        # At k=9: j'=0 gets d[0] = y_var[(0-9)&3] = y_var[3] (1^l^h == 1 at k=9!)
        #         j'=8 gets d[0] = y_var[3] (from mux(8, [(None,[t0]),(h,[t0,d[0]])]))
        d0_k9 = (y24_var >> 3) & 1
        w = np.where(k == 9, w | d0_k9 | (d0_k9 << 8), w)
    return w


def build_route24_zeropad(c: Tape, F: list[int], word: list[int], angles_32: list[int]):
    """Zero-padded 24-bit 3-free-wire router (zero padding on ALL g=0,1 for k<=8 and g=1 for k=9)."""
    assert len(word) == 24 and len(F) == 4 and len(c.free) >= 3
    a, b, l, h = F
    profile = []

    def mark(name):
        profile.append((name, c.toffolis_exp()))

    def phase(t, j):
        if j == 34: c.z(t)
        elif j == 33: c.zp(t, 1 << 62)
        elif j == 32: c.zp(t, 1 << 61)
        else: c.zp(t, angles_32[j])

    def first():
        c.x(b)
        for i in range(0, 24, 4):
            u, v, x, y = word[i : i + 4]
            c.cx(u, x); c.cx(v, y)
            c.ccx(b, x, u)
            c.cx(a, b); c.ccx(b, y, v); c.cx(a, b)
            c.cswap(a, u, v)
        c.x(b)

    def unfirst():
        for i in range(20, -1, -4):
            u, v, x, y = word[i : i + 4]
            c.cswap(a, u, v)
            c.cx(a, b); c.ccx(b, y, v); c.cx(a, b)
            c.ccx(b, x, u)
            c.cx(u, x); c.cx(v, y)

    def switch():
        for i in range(0, 24, 4):
            u, v, x, y = word[i : i + 4]
            c.cx(u, v); c.cx(x, y)
            c.ccx(a, y, u)
            c.cx(x, y); c.cx(u, v)
            c.cx(x, u); c.cx(y, v)

    def apply(t, ops, m=None):
        for ctl, v in ops:
            if ctl is None:
                for u in v:
                    if u == ONE:
                        if m is None: c.x(t)
                        else: c.neg(m)
                    else:
                        if m is None: c.cx(u, t)
                        else: c.z(u, m)
            else:
                has_one = ONE in v
                ws = [u for u in v if u != ONE]
                if not ws:
                    if has_one:
                        if m is None: c.cx(ctl, t)
                        else: c.z(ctl, m)
                    continue
                for u in ws[1:]:
                    c.cx(u, ws[0])
                if has_one:
                    c.x(ws[0])
                if m is None:
                    c.ccx(ctl, ws[0], t)
                else:
                    c.cz(ctl, ws[0], m)
                if has_one:
                    c.x(ws[0])
                for u in ws[1:]:
                    c.cx(u, ws[0])

    def mux(j, ops):
        t = c.alloc()[0]
        apply(t, ops)
        phase(t, j)
        m = c.hmr(t)
        apply(t, ops, m)
        c.free_([t])

    def comp_M(hi_w, lo_w, dst):
        c.cx(lo_w, hi_w)
        c.and_compute(l, hi_w, dst)
        c.cx(lo_w, hi_w)
        c.cx(hi_w, dst)

    first()
    mark("first")
    carry = None
    k9_debts = []

    for r in (3, 2, 1, 0):
        if r == 1:
            switch()
            mark("switch")

        d = [word[4 * g + (r & 1)] for g in range(6)]

        if r in (3, 2, 1):
            if carry is None:
                with pair(c, [a, b], r) as ab:
                    carry = c.and_compute(*ab)
            else:
                if r == 2:
                    c.cx(b, carry)
                elif r == 1:
                    c.cx(b, carry); c.cx(a, carry)

            # ZERO-PADDED g = 0 (j'=r): d[0] & (~l & ~h) = d[0] & (1 ^ l ^ h) since l&h==0 [1 T]
            c.cx(h, l); c.x(l)
            mux(r, [(l, [d[0]])])
            c.x(l); c.cx(h, l)

            # ZERO-PADDED g = 1 (j'=4+r): p=0 -> d[1], p=1 -> d[0], p=2 -> 0
            #   = d[1] ^ l*(d[1]^d[0]) ^ h*d[1] [2 T]
            mux(4 + r, [(None, [d[1]]), (l, [d[1], d[0]]), (h, [d[1]])])

            for g in (2, 4):
                a0, b0, c0, d0 = d[g - 2], d[g - 1], d[g], d[g + 1]
                c.cx(b0, c0)
                share = c.and_compute(l, c0)
                c.cx(b0, c0)
                mux(4 * g + r, [(None, [c0, share]), (h, [a0, c0])])
                c.cx(h, l)
                mux(4 * (g + 1) + r, [(None, [d0, share]), (l, [b0, d0])])
                c.cx(h, l)
                c.cx(b0, c0)
                c.and_erase(l, c0, share)
                c.cx(b0, c0)

            mux(24 + r, [(None, [carry]), (l, [carry, d[5]]), (h, [carry, d[4]])])
            tl = c.and_compute(carry, l)
            mux(28 + r, [(None, [tl]), (h, [d[5]])])
            c.cx(tl, h)
            c.and_erase(carry, l, tl)
            c.cx(carry, l)
            mark(f"lane{r}")
        else:
            c.cx(b, carry); c.x(carry)
            # ZERO-PADDED g = 0 (j'=0): d[0] & (1^l^h) (exact for k<=8; gives d[0] at k=9 = 0.001*tol(9)) [1 T]
            c.cx(h, l); c.x(l)
            mux(0, [(l, [d[0]])])
            c.x(l); c.cx(h, l)

            # Backwards even chain: j'=32 (T), 24, 16, 8
            tJ = c.alloc()[0]
            c.cx(carry, d[5])
            c.and_compute(l, d[5], tJ)
            c.cx(carry, d[5])
            c.cx(carry, tJ)
            mux(32, [(h, [tJ])])
            s = c.alloc()[0]
            comp_M(d[4], d[3], s)
            c.cswap(h, tJ, s)
            phase(tJ, 24)
            m24 = c.hmr(tJ); c.free_([tJ])
            c.z(s, m24)
            c.z(carry, m24); c.cz(l, carry, m24); c.cz(l, d[5], m24)
            c.z(d[4], m24); c.cz(l, d[4], m24); c.cz(l, d[3], m24)
            t0 = c.alloc()[0]
            comp_M(d[2], d[1], t0)
            c.cswap(h, s, t0)
            phase(s, 16)
            m16 = c.hmr(s); c.free_([s])
            c.z(d[4], m16); c.cz(l, d[4], m16); c.cz(l, d[3], m16)
            c.cz(h, d[4], m16); c.cz(h, d[2], m16)
            k9_debts.append(([d[4], d[3], d[2], d[1]], m16))
            mux(8, [(None, [t0]), (h, [t0, d[0]])])
            m_end = c.hmr(t0); c.free_([t0])
            c.z(d[2], m_end); c.cz(l, d[2], m_end); c.cz(l, d[1], m_end)
            c.cz(h, d[2], m_end); c.cz(h, carry, m_end)
            k9_debts.append(([d[2], d[1], d[5]], m_end))

            # Backwards odd chain: j'=28, 20, 4 (zero-padded ~h & M_1!), 12
            t0 = c.alloc()[0]
            comp_M(d[5], d[4], t0)
            t1 = c.alloc()[0]
            c.ccx(carry, l, t1)
            c.ccx(h, t0, t1)
            phase(t1, 28)
            m28 = c.hmr(t1); c.free_([t1])
            c.cz(carry, l, m28); c.cz(h, t0, m28)
            t1 = c.alloc()[0]
            comp_M(d[3], d[2], t1)
            c.cswap(h, t0, t1)
            phase(t0, 20)
            m20 = c.hmr(t0); c.free_([t0])
            c.z(d[5], m20); c.cz(l, d[5], m20); c.cz(l, d[4], m20)
            c.cz(h, d[5], m20); c.cz(h, d[3], m20)
            k9_debts.append(([d[5], d[4], d[3], d[2]], m20))
            t0 = c.alloc()[0]
            comp_M(d[1], d[0], t0)
            # ZERO-PADDED j'=4 = (~h) & M_1! Use cswap BEFORE or emit j'=12 first so we have a free wire for mux(4)!
            # Wait: after cswap(h, t1, t0): t1 = (1^h)*M_3 ^ h*M_1 (j'=12), t0 = (1^h)*M_1 ^ h*M_5!
            # LOOK!! t0 ALREADY HAS (1^h)*M_1, and we need (1^h)*M_1 (j'=4)!
            # Wait: if we emit j'=12 FIRST (frees t1!), we STILL have t0 = (1^h)*M_1 ^ h*M_5!
            # Can we get (1^h)*M_1 from t0 with 1 T? YES! (1^h)*M_1 = (~h) & t0!!
            # BECAUSE WHEN h=0, t0 == M_1; WHEN h=1, (~h) & t0 == 0!!
            # WHOA!! (~h) & t0 IS LITERALLY j'=4 WITH ONLY 1 T AND ZERO EXTRA WIRES!!
            c.cswap(h, t1, t0)
            phase(t1, 12)
            m12 = c.hmr(t1); c.free_([t1])
            c.z(d[3], m12); c.cz(l, d[3], m12); c.cz(l, d[2], m12)
            c.cz(h, d[3], m12); c.cz(h, d[1], m12)
            k9_debts.append(([d[3], d[2], d[1], d[0]], m12))
            # Now t1 is FREE! Emit zero-padded j'=4 = (~h) & t0 [1 T]!
            c.x(h)
            mux(4, [(h, [t0])])
            c.x(h)
            m_odd = c.hmr(t0); c.free_([t0])
            c.z(d[1], m_odd); c.cz(l, d[1], m_odd); c.cz(l, d[0], m_odd)
            c.cz(h, d[1], m_odd); c.cz(h, d[5], m_odd)
            k9_debts.append(([d[1], d[0], d[5], d[4]], m_odd))

            c.ccx(carry, l, h)
            c.cx(carry, l)
            with pair(c, [a, b], 0) as ab:
                c.and_erase(*ab, carry)
            carry = None
            mark("lane0")

    c.x(l); c.cx(l, h)
    k9 = c.and_compute(h, a)
    c.zp(k9, 1 << 62)
    for ws, bit in k9_debts:
        for wi in ws:
            c.cz(k9, wi, bit)
    c.and_erase(h, a, k9)
    unfirst()
    mark("unfirst_done")
    return profile


def verify_router24_zeropad():
    rng = np.random.default_rng(2026)
    angles_32 = [1 << (29 + j) for j in range(32)]
    c = Tape(36)
    c.free = [35, 34, 33]
    c.live = 33
    word = list(range(24))
    F = [24, 25, 26, 27]
    profile = build_route24_zeropad(c, F, word, angles_32)

    N = 2000
    ks = np.repeat(np.arange(10, dtype=np.int64), 200)
    ys = rng.integers(0, 1 << 24, size=N, dtype=np.int64)
    expected_w = observable24_zeropad(ys, ks, allow_k9_j0_j8=True)
    expected_ang = expected_w.astype(np.uint64) << np.uint64(29)

    checks = []
    for seed in (0, 1, 42, 999):
        s = K.Sim(N, 36, seed=seed)
        s.set_word(word, ys)
        s.set_word(F, ks)
        start_q = s.q.copy()
        s.run(c.ops)
        q_err = int(np.sum(s.q != start_q))
        got_ang = s.ang + (s.sign.astype(np.uint64) << np.uint64(63))
        ph_err = int(np.count_nonzero((got_ang - expected_ang).view(np.int64)))
        checks.append({"seed": seed, "q_mismatch": q_err, "phase_mismatch": ph_err})
        assert q_err == 0 and ph_err == 0

    tot = c.toffolis_exp()
    deltas = []
    prev = 0.0
    for nm, val in profile:
        deltas.append((nm, round(val - prev, 4), round(val, 4)))
        prev = val
    return {
        "router24_zeropad_expected_T": tot,
        "fusion36_router_expected_T": 101.5,
        "router_savings_T": round(101.5 - tot, 4),
        "peak_qubits": c.peak,
        "profile_stage_deltas": deltas,
        "verification": checks,
    }


def verify_full_domain_zeropad_lp():
    """Full-domain cutting-plane verification of U20 and U19 + perfFIVE + router24_zeropad observable on all 3,133,449 ordinary x >= 4."""
    def h_true_fn(P):
        rp = -P.astype(np.float64) / (2.0**26)
        return (2.0**27) * (1.0 / (1.0 + rp) - 1.0 + rp)

    def eval_xs(xarr, u19: bool):
        target, tol = reference(xarr)
        k, _, q, dr = M.norm_root(xarr)
        s, _ = M.div1(q, dr)
        D_raw = M.div2_dividend(s, np.zeros_like(k))
        z, _ = M.div2(q, D_raw)
        _, P = M.quotient(z)
        d = 2 * q + 1
        h_ex = h_true_fn(P)
        if u19:
            u = 2 * np.round(P + 0.5 * h_ex).astype(np.int64)
        else:
            u = np.round(2.0 * P + h_ex).astype(np.int64)
        y24_full = np.clip(((((1 << 27) + u) << 6) + (d >> 1)) // d, 1 << 24, (1 << 25) - 1)
        y24_var = y24_full & ((1 << 24) - 1)
        # Use EXACT observable emitted by our K.Sim-verified router24_zeropad!
        w = observable24_zeropad(y24_var, k, allow_k9_j0_j8=True)
        base_err = ((w.astype(np.uint64) << np.uint64(29)) - target).view(np.int64)
        A = ((w[:, None] >> np.arange(0, 32, dtype=np.int64)) & 1).astype(np.float64)
        return A, base_err, tol

    rng = np.random.default_rng(17)
    seed_x = np.unique(np.concatenate([
        np.arange(4, 2048, dtype=np.int64),
        np.arange(MAX_X - 512, MAX_X + 1, dtype=np.int64),
        rng.integers(2048, MAX_X + 1, size=25000, dtype=np.int64),
    ]))
    SCALE = 1e9
    c = np.zeros(34); c[-1] = -1.0
    bounds = [(-1e6, 1e6)] * 33 + [(None, None)]
    results = []

    for label, u19 in [("T1_U20_perfFIVE_router24zp", False), ("T2_U19_perfFIVE_router24zp", True)]:
        active_x = seed_x
        info = {"label": label}
        for it in range(5):
            A, err, tol = eval_xs(active_x, u19)
            ones = np.ones((len(active_x), 1))
            A_ub = np.vstack([np.hstack([A, ones, ones]), np.hstack([-A, -ones, ones])])
            b_ub = np.concatenate([(tol - err) / SCALE, (tol + err) / SCALE])
            res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
            lp_m = float(res.x[33] * SCALE)
            delta_i = np.round(res.x[:32] * SCALE).astype(np.int64)
            bias_i = int(round(res.x[32] * SCALE))

            min_sl = 1 << 62; worst_x = 0; fails = 0; extra = []
            for start in range(4, MAX_X + 1, CHUNK):
                stop = min(MAX_X + 1, start + CHUNK)
                xc = np.arange(start, stop, dtype=np.int64)
                Ac, errc, tolc = eval_xs(xc, u19)
                sl = tolc - np.abs(errc + (Ac.astype(np.int64) @ delta_i) + bias_i)
                fails += int(np.sum(sl < 0))
                im = int(np.argmin(sl))
                if int(sl[im]) < min_sl:
                    min_sl = int(sl[im]); worst_x = int(xc[im])
                bad = np.flatnonzero(sl < lp_m - 1e6)
                if len(bad):
                    if len(bad) > 128:
                        bad = bad[np.argpartition(sl[bad], 128)[:128]]
                    extra.append(xc[bad])
            info.update(iters=it + 1, lp_margin_ticks=int(round(lp_m)), verified_margin_ticks=int(min_sl),
                        verified_worst_x=int(worst_x), verified_fails=int(fails))
            if not extra or abs(lp_m - min_sl) < 1e6:
                break
            active_x = np.unique(np.concatenate([active_x, np.concatenate(extra)[:3000]]))
        if info["verified_margin_ticks"] > 0:
            p32 = rot_price(32, info["verified_margin_ticks"], 1)
            info["phase_charge_32rot"] = round(p32, 4)
            info["phase_delta_T_vs_fusion36"] = round(p32 - 238.8844426, 4)
        results.append(info)
    return results


def main():
    t0 = time.time()
    print("=== 1. K.SIM VERIFIED ZERO-PADDED 24-BIT ROUTER ===")
    r_zp = verify_router24_zeropad()
    print(json.dumps(r_zp, indent=2))

    print("\n=== 2. FULL-DOMAIN (3,133,449 x >= 4) VERIFICATION OF R=32 WITH router24_zeropad ===")
    lp_full = verify_full_domain_zeropad_lp()
    print(json.dumps(lp_full, indent=2))

    elapsed = time.time() - t0
    print(f"\nElapsed: {elapsed:.2f}s")
    out = {"router24_zeropad": r_zp, "full_domain_lp": lp_full, "elapsed_s": round(elapsed, 2)}
    (ROOT / "zeropad_verified.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
