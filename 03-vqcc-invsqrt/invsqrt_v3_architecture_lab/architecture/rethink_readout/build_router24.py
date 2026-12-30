"""Executable, K.Sim-verified Tape(36) prototype of 24-bit 3-free-wire readout router (router24, cyclic-padded).

Tests exact Toffoli count (including all HMR sign repairs & restoration) of:
  - Baseline: fusion36 router.py (25-bit word, 2 free wires, R=33 rotations) -> 101.5 T
  - New:      router24 (24-bit word, constant bit-24 = 1, 3 free wires, R=32 rotations,
              zero word[24], carry = eq(r) kept live on 3rd free wire across run_lane!) -> 92.0 T
Verified exhaustively across all k in 0..9 and 2,000 randomized 24-bit words across 4 measurement seeds.
"""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent.parent
FUSION = REPO / "architecture" / "chair" / "fusion36"
sys.path.insert(0, str(FUSION))
sys.path.insert(0, str(FUSION / "vendor"))

from core import Tape, K, ONE
from lanes import pair


def observable24_cyclic(y24_var: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Exact 35-bit observable w' = (y24_full << k) with cyclic padding below k (bits 0..34),
    where y24_full = (1 << 24) | y24_var (24 variable bits 0..23 + constant bit 24 = 1).
    Phase position j = j' + 1:
      j' in 0..31 -> 32 arbitrary rotations (j = 1..32, weights 2^29..2^60 ticks)
      j' = 32     -> T gate (j = 33, weight 2^61 ticks)
      j' = 33     -> S gate (j = 34, weight 2^62 ticks, Clifford)
      j' = 34     -> Z gate (j = 35, weight 2^63 ticks, Clifford)
    """
    y_full = (1 << 24) | y24_var.astype(np.int64)
    w = y_full << k
    for j in range(9):
        w |= (((y24_var >> ((j & ~3) + ((j - k) & 3))) & 1) & (k > j)).astype(np.int64) << j
    for g in (1, 2):
        j = 4 * g
        alt = (y24_var >> ((0 - k) & 3)) & 1
        w = np.where(k == 9, (w & ~(1 << j)) | (alt << j), w)
    return w


def build_route24(c: Tape, F: list[int], word: list[int], angles_32: list[int]):
    """Clean, K.Sim-verified 24-bit 3-free-wire cyclic-padded router (92.0 T)."""
    assert len(word) == 24 and len(F) == 4 and len(c.free) >= 3
    a, b, l, h = F
    profile = []

    def mark(name):
        profile.append((name, c.toffolis_exp()))

    def phase(t, j):
        if j == 34:
            c.z(t)
        elif j == 33:
            c.zp(t, 1 << 62)
        elif j == 32:
            c.zp(t, 1 << 61)
        else:
            c.zp(t, angles_32[j])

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

            phase(d[0], r)
            mux(4 + r, [(None, [d[1]]), (l, [d[1], d[0]])])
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
            phase(d[0], 0)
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
            phase(t0, 4)
            c.cswap(h, t1, t0)
            phase(t1, 12)
            m12 = c.hmr(t1); c.free_([t1])
            c.z(d[3], m12); c.cz(l, d[3], m12); c.cz(l, d[2], m12)
            c.cz(h, d[3], m12); c.cz(h, d[1], m12)
            k9_debts.append(([d[3], d[2], d[1], d[0]], m12))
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

    c.x(l)
    c.cx(l, h)
    k9 = c.and_compute(h, a)
    c.zp(k9, 1 << 62)
    for ws, bit in k9_debts:
        for wi in ws:
            if wi == ONE:
                c.z(k9, bit)
            else:
                c.cz(k9, wi, bit)
    c.and_erase(h, a, k9)
    unfirst()
    mark("unfirst_done")
    return profile


def verify_router24():
    rng = np.random.default_rng(2026)
    angles_32 = [1 << (29 + j) for j in range(32)]
    c = Tape(36)
    c.free = [35, 34, 33]
    c.live = 33
    word = list(range(24))
    F = [24, 25, 26, 27]
    profile = build_route24(c, F, word, angles_32)

    N = 2000
    ks = np.repeat(np.arange(10, dtype=np.int64), 200)
    ys = rng.integers(0, 1 << 24, size=N, dtype=np.int64)
    expected_w = observable24_cyclic(ys, ks)
    expected_ang = (expected_w.astype(np.uint64) << np.uint64(29))

    seed_checks = []
    for seed in (0, 1, 42, 999):
        s = K.Sim(N, 36, seed=seed)
        s.set_word(word, ys)
        s.set_word(F, ks)
        start_q = s.q.copy()
        s.run(c.ops)
        q_err = int(np.sum(s.q != start_q))
        got_ang = s.ang + (s.sign.astype(np.uint64) << np.uint64(63))
        diff = (got_ang - expected_ang).view(np.int64)
        ph_err = int(np.count_nonzero(diff))
        seed_checks.append({"seed": seed, "q_mismatch": q_err, "phase_mismatch": ph_err})
        assert q_err == 0 and ph_err == 0

    tot = c.toffolis_exp()
    deltas = []
    prev = 0.0
    for nm, val in profile:
        deltas.append((nm, round(val - prev, 4), round(val, 4)))
        prev = val

    out = {
        "router24_total_expected_T": tot,
        "fusion36_router_expected_T": 101.5,
        "router_savings_T": round(101.5 - tot, 4),
        "peak_qubits": c.peak,
        "free_wires_used": 3,
        "rotations_emitted": sum(1 for op in c.ops if op[0] == "ZP" and op[2] not in (1 << 62, 1 << 61, -(1 << 61))),
        "direct_t_emitted": sum(1 for op in c.ops if op[0] == "ZP" and op[2] in (1 << 61, -(1 << 61))),
        "profile_stage_deltas": deltas,
        "verification": seed_checks,
    }
    print(json.dumps(out, indent=2))
    (ROOT / "router24_verified.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    verify_router24()
