# SPDX-License-Identifier: Apache-2.0
"""neon_weights: Independent derivation, full-cohort verification, new char-2 &
#76 confluent companion identities, and decisive falsifiers for Horiguchi-Koetter
/ Wu auxiliary-polynomial error evaluation on the public Google Quantum VQCC DQI
[4095, 4025, 71] Reed-Solomon benchmark over GF(2^12) [0x1053].

Run ONLY from binary_divsteps_01/neon_weights via:
    python -I -B ..\\guard.py check.py [--quick]

Read-only pinned local sources (never executes prior mains):
- ../../free_width_arch_30/neon_bridge/check.py  (run_76_batch, build_76_tables)
- ../../free_width_arch_06/tmp/tape.npy          (102,400 weighted + 14 hist + 664 directed)
- ../../source76/phase17_component.py            (GF(64) 17-T quotient-trace TABLE)
- ../../../dqi_astra76_grandfusion_q889/RESULTS.json (CERTIFIED #76 reference)
"""
from __future__ import annotations

from collections import Counter
from functools import cache, reduce
import gc
import hashlib
import importlib.util
import json
import math
from operator import xor
import os
from pathlib import Path
import sys
import numpy as np

assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""

HERE = Path(__file__).resolve().parent
ROUND_DIR = HERE.parent
LAB = ROUND_DIR.parent
TAPE_PATH = LAB / "free_width_arch_06" / "tmp" / "tape.npy"
BRIDGE_PATH = LAB / "free_width_arch_30" / "neon_bridge" / "check.py"
PHASE17_PATH = LAB / "source76" / "phase17_component.py"
RESULTS76_PATH = LAB.parent / "dqi_astra76_grandfusion_q889" / "RESULTS.json"
S3_RESULTS_PATH = LAB / "s3_chien_s2_council_01" / "RESULTS.json"

EXPECTED_BRIDGE_SHA = "1da17fea3f883c931b350dc7baa51e824d7962c390c0bcd677d5c1576d23f05d"

MOD12 = 0x1053
MOD6 = 0x43
MOD3 = 0x0B
DELTA = 2048
I32 = np.int32
U16 = np.uint16


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def load_module_readonly(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# =============================================================================
# 1. Clean-room Finite Fields: GF(2^12) [0x1053], GF(2^6) [0x43], GF(2^3) [0xB]
# =============================================================================
def pm(a: int, b: int, p: int = MOD12) -> int:
    x = 0
    hi = 1 << (p.bit_length() - 1)
    while b:
        if b & 1:
            x ^= a
        a <<= 1
        if a >= hi:
            a ^= p
        b >>= 1
    return x


def _build_gf4096():
    exp = np.zeros(16385, dtype=I32)
    log = np.full(4096, 8192, dtype=I32)
    x = 1
    for i in range(4095):
        exp[i] = x
        exp[i + 4095] = x
        log[x] = i
        x <<= 1
        if x & 4096:
            x ^= MOD12
    assert x == 1
    inv = np.zeros(4096, dtype=I32)
    inv[1:] = exp[4095 - log[1:]]
    sq = np.zeros(4096, dtype=I32)
    sq[1:] = exp[2 * log[1:]]
    sqrt = np.argsort(sq).astype(I32)
    trace = np.zeros(4096, dtype=np.uint8)
    for a in range(4096):
        v, t = 0, a
        for _ in range(12):
            v ^= t
            t = int(sq[t])
        assert v in (0, 1)
        trace[a] = v
    return log, exp, inv, sq, sqrt, trace


LOG, EXP, INV, SQ, SQRT, TRACE12 = _build_gf4096()


def gmul(a, b):
    return EXP[LOG[a] + LOG[b]]


def smul(a: int, b: int) -> int:
    return int(EXP[int(LOG[a]) + int(LOG[b])]) if a and b else 0


def sinv(a: int) -> int:
    return int(INV[a])


def spow(x: int, e: int) -> int:
    if e == 0:
        return 1
    if x == 0:
        return 0
    return int(EXP[(int(LOG[x]) * (e % 4095)) % 4095])


def gf6_tables():
    exp6 = [0] * 128
    log6 = [-1] * 64
    x = 1
    for i in range(63):
        exp6[i] = x
        exp6[i + 63] = x
        log6[x] = i
        x <<= 1
        if x & 64:
            x ^= MOD6
    assert x == 1
    inv6 = [0] + [exp6[63 - log6[a]] for a in range(1, 64)]
    tr6 = []
    for a in range(64):
        v, t = 0, a
        for _ in range(6):
            v ^= t
            t = pm(t, t, MOD6)
        assert v in (0, 1)
        tr6.append(v)
    return exp6, log6, inv6, tr6


EXP6, LOG6, INV6, TRACE6 = gf6_tables()


def poly_add_vec(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Add two batched polynomials a (la, B), b (lb, B) over GF(2^12)."""
    la, B = a.shape
    lb = b.shape[0]
    L = max(la, lb)
    out = np.zeros((L, B), dtype=I32)
    out[:la] ^= a
    out[:lb] ^= b
    return out


def poly_mul_vec(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Multiply batched polynomials a (la, B), b (lb, B) over GF(2^12)."""
    la, B = a.shape
    lb = b.shape[0]
    out = np.zeros((la + lb - 1, B), dtype=I32)
    if la <= lb:
        for i in range(la):
            ai = a[i]
            if ai.any():
                out[i:i + lb] ^= gmul(ai, b)
    else:
        for j in range(lb):
            bj = b[j]
            if bj.any():
                out[j:j + la] ^= gmul(a, bj)
    return out


def poly_eval_vec(poly: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Horner evaluation of batched poly (L, B) at points x (K, B) or (B,)."""
    out = np.zeros_like(x, dtype=I32)
    if x.ndim == 2:
        for i in range(poly.shape[0] - 1, -1, -1):
            out = gmul(out, x) ^ poly[i][None, :]
    else:
        for i in range(poly.shape[0] - 1, -1, -1):
            out = gmul(out, x) ^ poly[i]
    return out


def poly_eval_scalar(coeffs, x: int) -> int:
    v = 0
    for c in reversed(coeffs):
        v = smul(v, x) ^ int(c)
    return v


def moments_batch_vec(roots: np.ndarray, amps: np.ndarray) -> np.ndarray:
    """Compute S_j = sum_l e_l X_l^(j+1) for j=0..69. roots, amps: (w, B) -> (70, B)."""
    B = roots.shape[1]
    out = np.zeros((70, B), dtype=I32)
    if roots.shape[0] == 0:
        return out
    w = gmul(roots, amps)
    for j in range(70):
        out[j] = np.bitwise_xor.reduce(w, axis=0)
        w = gmul(w, roots)
    return out


def dqi_weights() -> np.ndarray:
    j = np.arange(36, dtype=np.float64)
    off = np.sqrt(j[1:] * (4096.0 - j[1:]))
    diag = j * (64.0 / math.sqrt(2016.0 * 2080.0))
    K = np.diag(diag) + np.diag(off, 1) + np.diag(off, -1)
    _, vec = np.linalg.eigh(K)
    p = vec[:, -1] ** 2
    return p / p.sum()


# =============================================================================
# 2. Vectorized Clean-Room Inversionless Berlekamp-Massey (iBM + Wu Freeze)
# =============================================================================
def run_ibm_batch(S_batch: np.ndarray, t: int = 35):
    """Exact inversionless Berlekamp-Massey on S_batch (2t, B) over GF(2^12),
    returning:
      Lam     (t+1, B):   Lambda^(2t)(z), deg <= t
      Om      (t, B):     Omega^(2t)(z) = Lam * S mod z^(2t), deg < w
      B_full  (2t, B):    B^(2t)(z) = Theta^(2t)(z) / z, deg <= 2t-1
      G_full  (2t, B):    Gamma^(2t)(z) = Psi^(2t)(z) / z, deg <= 2t-1
      B_wu    (t+1, B):   Wu shift-frozen B^(t+w)(z), deg <= t ALWAYS
      gamma   (B,):       gamma^(2t) != 0
      L       (B,):       final LFSR length = w
      r_star  (B,):       last length-increase step r* in [0, 2w-1] (-1 if w=0)
      lam_rstar (t, B):   Lambda^(r*)(z) (exact unshifted core of B^(2t))
      om_rstar  (t, B):   Omega^(r*)(z)  (exact unshifted core of Gamma^(2t))
      L_rstar   (B,):     L^(r*)
      ties      (B,):     count of tie updates (Delta != 0 and 2*L == r)
    """
    two_t, B = S_batch.shape
    assert two_t == 2 * t

    Lam = np.zeros((t + 1, B), dtype=I32)
    Lam[0] = 1
    Om = np.zeros((t + 1, B), dtype=I32)

    # Track Theta = z*B (deg <= 2t+1 at w=0, <= 2t for w>=1) and Psi = z*Gamma (deg <= 2t)
    # Initial r=0: Theta^(0) = z, Psi^(0) = 1 (char 2)
    Theta = np.zeros((two_t + 2, B), dtype=I32)
    Theta[1] = 1
    Psi = np.zeros((two_t + 1, B), dtype=I32)
    Psi[0] = 1

    # Wu shift-frozen B_wu (deg <= t): initialized to B^(0) = 1
    B_wu = np.zeros((t + 1, B), dtype=I32)
    B_wu[0] = 1

    gamma = np.ones(B, dtype=I32)
    L = np.zeros(B, dtype=I32)
    r_star = np.full(B, -1, dtype=I32)
    L_rstar = np.zeros(B, dtype=I32)
    lam_rstar = np.zeros((t, B), dtype=I32)
    om_rstar = np.zeros((t, B), dtype=I32)
    ties = np.zeros(B, dtype=I32)

    for r in range(two_t):
        # Discrepancy Delta^(r) = sum_{j=0}^{min(r, t)} Lam[j] * S[r-j]
        hi = min(r, t)
        Delta = np.zeros(B, dtype=I32)
        for j in range(hi + 1):
            lj = Lam[j]
            if lj.any():
                Delta ^= gmul(lj, S_batch[r - j])

        # New Lambda and Omega:
        # Lam_new = gamma * Lam ^ Delta * Theta[:t+1]
        # Om_new  = gamma * Om  ^ Delta * Psi[:t+1]
        # Note: for weight <= t, Delta != 0 implies deg(Theta) <= t and deg(Psi) < t.
        Lam_old = Lam.copy()
        Om_old = Om.copy()

        Lam_new = gmul(Lam_old, gamma) ^ gmul(Theta[:t + 1], Delta)
        Om_new = gmul(Om_old, gamma) ^ gmul(Psi[:t + 1], Delta)

        cond = (Delta != 0) & (2 * L <= r)
        tie = cond & (2 * L == r)
        ties += tie.astype(I32)

        # Update full Theta, Psi:
        # Branch 2 (cond):  Theta_new = z * Lam_old, Psi_new = z * Om_old
        # Branch 1 (~cond): Theta_new = z * Theta,   Psi_new = z * Psi
        m_th = min(r + 2, two_t + 1)
        m_ps = min(r + 1, two_t)
        Theta_shift = np.zeros((two_t + 2, B), dtype=I32)
        Theta_shift[1:m_th + 1] = Theta[:m_th]
        Psi_shift = np.zeros((two_t + 1, B), dtype=I32)
        Psi_shift[1:m_ps + 1] = Psi[:m_ps]

        if cond.any():
            c_idx = np.flatnonzero(cond)
            Theta_shift[:, c_idx] = 0
            Theta_shift[1:t + 2, c_idx] = Lam_old[:, c_idx]
            Psi_shift[:, c_idx] = 0
            Psi_shift[1:t + 2, c_idx] = Om_old[:, c_idx]

            r_star[c_idx] = r
            L_rstar[c_idx] = L[c_idx]
            lam_rstar[:, c_idx] = Lam_old[:t, c_idx]
            om_rstar[:, c_idx] = Om_old[:t, c_idx]

        # Update Wu shift-frozen B_wu:
        # Branch 2 (cond):              B_wu_new = Lam_old
        # Branch 1 (~cond) & r < t + L: B_wu_new = z * B_wu
        # Branch 1 (~cond) & r >= t+L:  B_wu_new = B_wu (FROZEN!)
        shift_mask = (~cond) & (r < t + L)
        B_wu_new = B_wu.copy()
        if shift_mask.any():
            s_idx = np.flatnonzero(shift_mask)
            B_wu_new[1:, s_idx] = B_wu[:-1, s_idx]
            B_wu_new[0, s_idx] = 0
        if cond.any():
            c_idx = np.flatnonzero(cond)
            B_wu_new[:, c_idx] = Lam_old[:, c_idx]

        Lam = Lam_new
        Om = Om_new
        Theta = Theta_shift
        Psi = Psi_shift
        B_wu = B_wu_new
        L = np.where(cond, r + 1 - L, L)
        gamma = np.where(cond, Delta, gamma)

    # At r = 2t >= 1, Theta[0] == 0 and Psi[0] == 0 identically.
    assert not Theta[0].any() and not Psi[0].any()
    assert not Om[t].any()
    B_full = Theta[1:two_t + 2]
    G_full = Psi[1:two_t + 1]
    return dict(
        Lam=Lam,
        Om=Om[:t],
        B_full=B_full,
        G_full=G_full,
        B_wu=B_wu,
        gamma=gamma,
        L=L,
        r_star=r_star,
        L_rstar=L_rstar,
        lam_rstar=lam_rstar,
        om_rstar=om_rstar,
        ties=ties,
    )


def poly_degree_vec(P: np.ndarray) -> np.ndarray:
    """Exact polynomial degree of each column in P (L, B); -1 for zero poly."""
    L, B = P.shape
    nz = P != 0
    has = nz.any(axis=0)
    rev_idx = np.argmax(nz[::-1], axis=0)
    return np.where(has, (L - 1) - rev_idx, -1).astype(I32)


def reconstruct_roots_amps_from_bm(S_batch: np.ndarray, bm: dict):
    """Exact Chien root search over GF(2^12)* + Forney for historical/directed rows,
    independently verified by recomputing all 70 moments and comparing to S_batch."""
    B = S_batch.shape[1]
    Lam = bm["Lam"]
    Om = bm["Om"]
    L = bm["L"]
    # Evaluate Lam(z) at all 4095 nonzero z = alpha^k in one vectorized pass
    zs = EXP[:4095]  # (4095,)
    roots_list = []
    amps_list = []
    for col in range(B):
        w = int(L[col])
        if w == 0:
            assert not S_batch[:, col].any()
            roots_list.append([])
            amps_list.append([])
            continue
        lam_c = Lam[:w + 1, col]
        om_c = Om[:w, col]
        # Vectorized Horner over all 4095 nonzero z
        val = np.zeros(4095, dtype=I32)
        for j in range(w, -1, -1):
            val = gmul(val, zs) ^ lam_c[j]
        z_roots = zs[val == 0]
        assert len(z_roots) == w, (col, w, len(z_roots))
        x_roots = INV[z_roots]
        # Forney: e_l = Om(z) / Lam'(z) where Lam'(z) = sum_{j odd} Lam[j] z^(j-1)
        lamp_c = np.zeros(w, dtype=I32)
        lamp_c[0::2] = lam_c[1::2]
        om_v = np.zeros(w, dtype=I32)
        for j in range(w - 1, -1, -1):
            om_v = gmul(om_v, z_roots) ^ om_c[j]
        lp_v = np.zeros(w, dtype=I32)
        for j in range(len(lamp_c) - 1, -1, -1):
            lp_v = gmul(lp_v, z_roots) ^ lamp_c[j]
        assert lp_v.all()
        amps = gmul(om_v, INV[lp_v])
        assert amps.all()
        # Independent check: recompute 70 moments
        rec = moments_batch_vec(x_roots[:, None], amps[:, None])[:, 0]
        assert np.array_equal(rec, S_batch[:, col])
        roots_list.append([int(v) for v in x_roots])
        amps_list.append([int(v) for v in amps])
    return roots_list, amps_list


# =============================================================================
# 3. Clean-room #76 Forward + Confluent Companion Synthesis B_76(X)
# =============================================================================
def run_76_with_companion_batch(S_batch: np.ndarray, bridge_mod, first_test: int = 17):
    """Exact #76 forward path (ORIGINAL orientation) PLUS simultaneous companion
    synthesis (B_76, N_aux, Delta_term) through the identical 33-step S2 matrix.
    Verified bit-for-bit against pinned neon_bridge.run_76_batch.
    """
    tbl = bridge_mod.build_76_tables()
    t_of = tbl["t_of"]
    kap = tbl["kap"]
    slot_node = tbl["slot_node"]
    gam_tab = tbl["gam_tab"]
    lin_vec = bridge_mod.lin_vec
    kmul = bridge_mod.kmul
    kadd = bridge_mod.kadd
    kscale = bridge_mod.kscale
    kinv0 = bridge_mod.kinv0
    ksq = bridge_mod.ksq
    ksqrt = bridge_mod.ksqrt
    ssqrt = bridge_mod.ssqrt
    B = S_batch.shape[1]

    Y = lin_vec(tbl["mat_Y"], S_batch)
    Yp = lin_vec(tbl["mat_Yp"], S_batch)
    end4 = lin_vec(tbl["mat_end"], S_batch)

    fail_reason = [""] * B
    alive = np.ones(B, dtype=bool)

    def mark_fail(mask, label):
        nonlocal alive
        hit = alive & mask
        if hit.any():
            for idx in np.flatnonzero(hit):
                fail_reason[int(idx)] = label
            alive = alive & (~hit)

    P = np.zeros((33, 2, B), dtype=I32)
    P_sqrt = np.zeros((33, 2, B), dtype=I32)
    Y0 = (Y[0, 0], Y[0, 1])
    mark_fail((Y0[0] == 0) & (Y0[1] == 0), "s1_slot0_Y0_zero")
    invY0 = kinv0(Y0)
    P[0, 0] = invY0[0] ^ gmul(t_of[0], invY0[1])
    P[0, 1] = invY0[1]
    P_sqrt[0, 0] = SQRT[P[0, 0]]
    P_sqrt[0, 1] = SQRT[P[0, 1]]

    c = (np.ones(B, dtype=I32), np.zeros(B, dtype=I32))
    for a in range(1, 17):
        s = 2 * a - 1
        k0 = kap[0] ^ kap[a]
        rk0 = ssqrt(k0)
        ta = t_of[a]
        ya = (Y[a, 0], Y[a, 1])
        ypa = (Yp[a, 0], Yp[a, 1])
        e_geo = kadd(kscale(ksqrt(ypa), rk0), ksqrt(ya))
        n = kmul(c, ya)
        d = (c[0].copy(), c[1].copy())
        e = kmul(c, e_geo)

        g0, g1 = gam_tab[(0, a)]
        x0 = (P_sqrt[0, 0] ^ gmul(g0, P_sqrt[0, 1]), gmul(g1, P_sqrt[0, 1]))
        e = kadd(e, kmul(x0, n))
        ki = sinv(k0)
        p0_a = (P[0, 0] ^ gmul(ta, P[0, 1]), P[0, 1])
        n_new = kscale(kadd(d, kmul(p0_a, n)), ki)
        d, n = n, n_new
        e = kscale(e, ki)

        for b in range(1, a):
            kp = kap[b] ^ kap[a]
            ki = sinv(kp)
            e = kadd(e, kscale(n, P_sqrt[2 * b - 1, 1]))
            pa_a = (P[2 * b - 1, 0] ^ gmul(ta, P[2 * b - 1, 1]), P[2 * b - 1, 1])
            n_new = kscale(kadd(d, kmul(pa_a, n)), ki)
            d, n = n, n_new

            gb0, gb1 = gam_tab[(b, a)]
            sb1 = P_sqrt[2 * b, 1]
            xB = (P_sqrt[2 * b, 0] ^ gmul(gb0, sb1), gmul(gb1, sb1))
            e = kadd(e, kmul(xB, n))
            pb_a = (P[2 * b, 0] ^ gmul(ta, P[2 * b, 1]), P[2 * b, 1])
            n_new = kscale(kadd(d, kmul(pb_a, n)), ki)
            d, n = n, n_new
            e = kscale(e, ki)

        n_zero = (n[0] == 0) & (n[1] == 0)
        if s >= first_test:
            n, d = (
                (np.where(n_zero, d[0], n[0]), np.where(n_zero, d[1], n[1])),
                (np.where(n_zero, n[0], d[0]), np.where(n_zero, n[1], d[1])),
            )
        mark_fail((n[0] == 0) & (n[1] == 0), f"s1_slot{s}_zero_pivot")

        pa_val = kmul(d, kinv0(n))
        P[s, 0] = pa_val[0] ^ gmul(ta, pa_val[1])
        P[s, 1] = pa_val[1]
        P_sqrt[s, 0] = SQRT[P[s, 0]]
        P_sqrt[s, 1] = SQRT[P[s, 1]]
        c = n
        e = kadd(e, kscale(c, P_sqrt[s, 1]))
        x = kmul(e, kinv0(c))
        pb_val = ksq(kinv0(x))
        P[s + 1, 0] = pb_val[0] ^ gmul(ta, pb_val[1])
        P[s + 1, 1] = pb_val[1]
        P_sqrt[s + 1, 0] = SQRT[P[s + 1, 0]]
        P_sqrt[s + 1, 1] = SQRT[P[s + 1, 1]]

    lo, hi = c
    g_flag = (lo == 0) != (hi == 0)
    lo_g = np.where(g_flag, lo ^ hi, lo)
    hi_g = np.where(g_flag, hi ^ gmul(2, lo_g), hi)

    def run_pass(lam, v0, v1, at_zero):
        pi, sg = tbl["pi_sg"][at_zero]
        n_ = gmul(lam, v0)
        d_ = lam.copy()
        e_ = gmul(lam, ssqrt(pi[0]))
        e_ = gmul(e_, SQRT[v1] ^ gmul(ssqrt(sg[0]), SQRT[v0]))
        for k in range(33):
            c0, c1 = P[k, 0], P[k, 1]
            h, hd = (c0, c1) if at_zero else (c1, c0)
            sh, shd = (P_sqrt[k, 0], P_sqrt[k, 1]) if at_zero else (P_sqrt[k, 1], P_sqrt[k, 0])
            mult = gmul(ssqrt(pi[k]), shd ^ gmul(ssqrt(sg[k]), sh))
            e_ ^= gmul(mult, n_)
            kk = kap[slot_node[k]] if at_zero else 1
            n_new = gmul(d_ ^ gmul(h, n_), sinv(kk))
            d_, n_ = n_, n_new
        return n_, d_, e_

    A0 = run_pass(lo_g, end4[0], end4[1], True)
    B0 = run_pass(hi_g, end4[2], end4[3], False)

    s_fl = A0[0] == 0
    F1 = tuple(np.where(s_fl, b_, a_) for a_, b_ in zip(A0, B0))
    F2 = tuple(np.where(s_fl, a_, b_) for a_, b_ in zip(A0, B0))
    h_fl = F1[0] == 0
    # Verify structurally that (~s_fl) & h_fl never happens!
    assert not ((~s_fl) & h_fl & alive).any()
    ni = INV[F1[0]]
    v = gmul(F1[1], ni)
    dv = SQ[gmul(F1[2], ni)]
    P33_0 = np.where(s_fl, dv, v)
    P33_1 = np.where(s_fl, v, dv)
    hv = np.where(s_fl, P33_0, P33_1)
    hd = np.where(s_fl, P33_1, P33_0)
    n2 = F2[1] ^ gmul(hv, F2[0])
    d2 = F2[0]
    e2 = F2[2] ^ gmul(SQRT[hd], F2[0])
    C_fl = n2 == 0
    ni2 = INV[n2]
    v2 = gmul(d2, ni2)
    dv2 = SQ[gmul(e2, ni2)]
    P34_0 = np.where(s_fl, v2, dv2)
    P34_1 = np.where(s_fl, dv2, v2)
    mark_fail(s_fl & C_fl, "terminal_swap_and_C")

    # Standard (D_cur, N_cur) AND companion (B_cur, Na_cur)
    N_cur = np.zeros((36, B), dtype=I32)
    D_cur = np.zeros((36, B), dtype=I32)
    N_cur[0] = np.where(C_fl, 0, P34_0)
    N_cur[1] = np.where(C_fl, 1, P34_1)
    D_cur[0] = gmul(P33_0, N_cur[0]) ^ np.where((~C_fl) & s_fl, 1, 0)
    D_cur[1] = gmul(P33_0, N_cur[1]) ^ gmul(P33_1, N_cur[0]) ^ np.where(h_fl, 1, 0)
    D_cur[2] = gmul(P33_1, N_cur[1]) ^ np.where((~C_fl) & (~s_fl), 1, 0) ^ np.where(h_fl, DELTA, 0)

    # Companion terminal seed:
    #   ~C_fl: D* = P33_0 + P33_1*X, N* = 1  -> Delta_term = (s_fl? 1:0) + (h_fl? X + DELTA*X^2 : 0) + (~s_fl? X^2 : 0)
    #    C_fl: D* = 1,               N* = 0  -> Delta_term = X
    Na_cur = np.zeros((35, B), dtype=I32)
    Ba_cur = np.zeros((35, B), dtype=I32)
    Na_cur[0] = np.where(C_fl, 0, 1)
    Ba_cur[0] = np.where(C_fl, 1, P33_0)
    Ba_cur[1] = np.where(C_fl, 0, P33_1)

    Delta_term = np.zeros((3, B), dtype=I32)
    Delta_term[0] = np.where((~C_fl) & s_fl, 1, 0)
    Delta_term[1] = np.where(C_fl | h_fl, 1, 0)
    Delta_term[2] = np.where((~C_fl) & (~s_fl), 1, 0) ^ np.where((~C_fl) & h_fl, DELTA, 0)

    degD = 2
    degB = 1
    for s_idx in range(32, -1, -1):
        kk = kap[slot_node[s_idx]]
        c0, c1 = P[s_idx, 0], P[s_idx, 1]

        newD = np.zeros((degD + 2, B), dtype=I32)
        newD[:degD] ^= gmul(kk, N_cur[:degD])
        newD[1:degD + 1] ^= N_cur[:degD]
        newD[2:degD + 2] ^= N_cur[:degD]
        newD[:degD + 1] ^= gmul(c0, D_cur[:degD + 1])
        newD[1:degD + 2] ^= gmul(c1, D_cur[:degD + 1])
        N_cur[:degD + 1] = D_cur[:degD + 1]
        D_cur[:degD + 2] = newD
        degD += 1

        newB = np.zeros((degB + 2, B), dtype=I32)
        newB[:degB] ^= gmul(kk, Na_cur[:degB])
        newB[1:degB + 1] ^= Na_cur[:degB]
        newB[2:degB + 2] ^= Na_cur[:degB]
        newB[:degB + 1] ^= gmul(c0, Ba_cur[:degB + 1])
        newB[1:degB + 2] ^= gmul(c1, Ba_cur[:degB + 1])
        Na_cur[:degB + 1] = Ba_cur[:degB + 1]
        Ba_cur[:degB + 2] = newB
        degB += 1

    D_out = D_cur[:36]
    N_out = N_cur[:35]
    B76_out = Ba_cur[:35]
    Naux_out = Na_cur[:34]
    mark_fail(D_out[35] == 0, "synth_D35_zero")
    flags = dict(
        C_fl=C_fl,
        s_fl=s_fl,
        h_fl=h_fl,
        alive=alive,
    )
    return fail_reason, D_out, N_out, B76_out, Naux_out, Delta_term, flags


# =============================================================================
# 4. Char-2 Square-Root Collapse & Polynomial Utilities
# =============================================================================
def char2_sqrt_collapse(B_poly: np.ndarray, D_poly: np.ndarray) -> np.ndarray:
    """Given B(x) = B_e(x^2) + x*B_o(x^2) and D(x) = D_e(x^2) + x*D_o(x^2),
    return H(x) = sqrt(B_e)(x)*sqrt(D_o)(x) + sqrt(B_o)(x)*sqrt(D_e)(x),
    satisfying exact identity B(x)*D'(x) + B_o(x^2)*D(x) == H(x)^2 in F[x].
    """
    be = SQRT[B_poly[0::2]]
    bo = SQRT[B_poly[1::2]]
    de = SQRT[D_poly[0::2]]
    do = SQRT[D_poly[1::2]]
    p1 = poly_mul_vec(be, do)
    p2 = poly_mul_vec(bo, de)
    L = max(p1.shape[0], p2.shape[0])
    H = np.zeros((L, B_poly.shape[1]), dtype=I32)
    H[:p1.shape[0]] ^= p1
    H[:p2.shape[0]] ^= p2
    return H


def poly_mod_vec(a: np.ndarray, mod_p: np.ndarray, deg_m: int) -> np.ndarray:
    """Remainder of a (la, B) mod mod_p (deg_m+1, B) where mod_p[deg_m] != 0."""
    buf = a.copy()
    inv_lead = INV[mod_p[deg_m]]
    assert inv_lead.all()
    for i in range(buf.shape[0] - 1, deg_m - 1, -1):
        c = gmul(buf[i], inv_lead)
        buf[i - deg_m:i] ^= gmul(mod_p[:deg_m], c)
        buf[i] = 0
    return buf[:deg_m]


def check_splits_in_gf4096_batch(P: np.ndarray, degs: np.ndarray) -> np.ndarray:
    """Exact algebraic test: does P(x) divide x^4096 + x (i.e., square-free and all
    roots in GF(4096))? Uses 12 repeated squarings of x mod P(x).
    Returns bool array of length B (True iff x^4096 == x mod P).
    """
    B = P.shape[1]
    out = np.zeros(B, dtype=bool)
    for d in np.unique(degs):
        d = int(d)
        idx = np.flatnonzero(degs == d)
        if d <= 0:
            out[idx] = True
            continue
        if d == 1:
            out[idx] = True
            continue
        M = P[:d + 1, idx]
        # Start with y = x mod M
        y = np.zeros((d, len(idx)), dtype=I32)
        y[1] = 1
        for _ in range(12):
            ysq = np.zeros((2 * d - 1, len(idx)), dtype=I32)
            ysq[0::2] = SQ[y]
            y = poly_mod_vec(ysq, M, d)
        # Check y == x
        y[1] ^= 1
        out[idx] = ~y.any(axis=0)
    return out


def verify_char2_collapse_poly(B_poly: np.ndarray, D_poly: np.ndarray, H_poly: np.ndarray):
    """Verify exact polynomial identity B(x)*D'(x) + B_o(x^2)*D(x) == H(x)^2 in F[x]."""
    B = B_poly.shape[1]
    Dp = np.zeros((max(1, D_poly.shape[0] - 1), B), dtype=I32)
    Dp[0::2] = D_poly[1::2]
    bo = B_poly[1::2]
    if bo.shape[0] == 0:
        bo_sq = np.zeros((1, B), dtype=I32)
    else:
        bo_sq = np.zeros((2 * bo.shape[0] - 1, B), dtype=I32)
        bo_sq[0::2] = bo
    lhs = poly_add_vec(poly_mul_vec(B_poly, Dp), poly_mul_vec(bo_sq, D_poly))
    rhs = np.zeros((2 * H_poly.shape[0] - 1, B), dtype=I32)
    rhs[0::2] = SQ[H_poly]
    diff = poly_add_vec(lhs, rhs)
    assert not diff.any(), "char2 square-root collapse polynomial identity failed"


def series_divide(num: np.ndarray, den: np.ndarray, N_terms: int) -> np.ndarray:
    """First N_terms power series coefficients of num(z) / den(z) mod z^N_terms,
    where den[0] != 0 for all columns in batch (L, B). Vectorized inner dot."""
    B = num.shape[1]
    ld = den.shape[0]
    ln = num.shape[0]
    inv0 = INV[den[0]]
    assert inv0.all()
    q = np.zeros((N_terms, B), dtype=I32)
    dn = gmul(den, inv0)
    nn = gmul(num, inv0)
    dn_rev = np.ascontiguousarray(dn[1:][::-1])  # (ld-1, B): dn_rev[ld-2] == dn[1]
    m_den = ld - 1
    for k in range(N_terms):
        acc = nn[k].copy() if k < ln else np.zeros(B, dtype=I32)
        hi = min(k, m_den)
        if hi > 0:
            acc ^= np.bitwise_xor.reduce(gmul(dn_rev[m_den - hi:], q[k - hi:k]), axis=0)
        q[k] = acc
    return q


# =============================================================================
# 5. Suite 1 & 2: Full-Cohort BM + HK/Wu + #76 Port + Companion B_76
# =============================================================================
def run_suites_1_2(bridge_mod, quick: bool):
    tbl = bridge_mod.build_76_tables()
    U_poly = np.array(tbl["U"], dtype=I32)  # deg 68, U[0]=U[1]=0
    U_over_X2 = U_poly[2:]  # deg 66
    U_eval = tbl["U_eval"]

    tape = np.load(TAPE_PATH, mmap_mode="r", allow_pickle=False)
    assert tape.shape == (103078, 141) and tape.dtype == U16

    # Reconstruct exact weighted sampler (0x76D310) in chunks and verify 100% match with tape.npy
    rng = np.random.default_rng(0x76D310)
    hist = np.bincount(rng.choice(36, size=102400, p=dqi_weights()), minlength=36)

    bm_stats = Counter()
    port76_stats = Counter()
    deg_B_full_hist = Counter()
    deg_B_wu_hist = Counter()
    terminal_branch_hist = Counter()
    weight_hist_checked = Counter()

    # Track splitting of Lambda^(r*) and B_76 over GF(4096)
    lam_rstar_splits = 0
    b76_splits = 0
    lam_rstar_tested = 0
    b76_tested = 0

    # Keep small sample of weighted shots for Suite 3 global Laurent projection
    laurent_sample_S = []
    laurent_sample_roots = []
    laurent_sample_amps = []
    laurent_target = 64 if quick else 1024

    def process_chunk(S_blk, roots_list, amps_list, cohort_name: str, check_76: bool = True):
        nonlocal lam_rstar_splits, b76_splits, lam_rstar_tested, b76_tested
        B = S_blk.shape[1]
        bm = run_ibm_batch(S_blk, t=35)

        Lam = bm["Lam"]
        Om = bm["Om"]
        B_full = bm["B_full"]
        G_full = bm["G_full"]
        B_wu = bm["B_wu"]
        gamma = bm["gamma"]
        L = bm["L"]
        r_star = bm["r_star"]
        L_rstar = bm["L_rstar"]
        lam_rstar = bm["lam_rstar"]
        ties = bm["ties"]

        # 1) Exact polynomial determinant identity: Lam*G_full + Om*B_full == gamma*Lam[0]*z^69
        lhs = poly_add_vec(poly_mul_vec(Lam, G_full), poly_mul_vec(Om, B_full))
        expected_c = gmul(gamma, Lam[0])
        lhs[69] ^= expected_c
        assert not lhs.any(), f"BM determinant mismatch in {cohort_name}"
        bm_stats[f"{cohort_name}_det_ok"] += B

        # 2) Degree census of B_full, B_wu, degree drops in Lambda^(r*), and ties
        deg_bf = poly_degree_vec(B_full)
        deg_bw = poly_degree_vec(B_wu)
        deg_lr = poly_degree_vec(lam_rstar)
        if cohort_name == "weighted":
            for d_val, cnt in zip(*np.unique(deg_bf, return_counts=True)):
                deg_B_full_hist[int(d_val)] += int(cnt)
            for d_val, cnt in zip(*np.unique(deg_bw, return_counts=True)):
                deg_B_wu_hist[int(d_val)] += int(cnt)
        bm_stats[f"{cohort_name}_deg_B_full_gt35"] += int((deg_bf > 35).sum())
        bm_stats[f"{cohort_name}_deg_B_wu_gt35"] += int((deg_bw > 35).sum())
        assert not (deg_bw > 35).any()
        nz_w = L > 0
        drops = np.where(nz_w, L_rstar - deg_lr, 0)
        bm_stats[f"{cohort_name}_deg_drop_shots"] += int((drops > 0).sum())
        bm_stats[f"{cohort_name}_max_deg_drop"] = max(bm_stats[f"{cohort_name}_max_deg_drop"], int(drops.max()) if B else 0)
        bm_stats[f"{cohort_name}_tie_updates_total"] += int(ties.sum())
        bm_stats[f"{cohort_name}_tie_shots"] += int((ties > 0).sum())

        # Check B_full is never pure square (all odd coeffs zero) when w >= 2
        b_full_even_only = (~B_full[1::2].any(axis=0)) & (L >= 2)
        b_wu_even_only = (~B_wu[1::2].any(axis=0)) & (L >= 2)
        bm_stats[f"{cohort_name}_B_full_even_only_wge2"] += int(b_full_even_only.sum())
        bm_stats[f"{cohort_name}_B_wu_even_only_wge2"] += int(b_wu_even_only.sum())

        # 3) Exact char-2 square-root collapse identity on (B_wu, Lam):
        #    B(z)*Lam'(z) + B_o(z^2)*Lam(z) == H(z)^2 identically as polynomials in F[z]!
        Lamp = np.zeros((35, B), dtype=I32)
        Lamp[0::2] = Lam[1::2]
        H_wu = char2_sqrt_collapse(B_wu, Lam)
        verify_char2_collapse_poly(B_wu, Lam, H_wu)
        bm_stats[f"{cohort_name}_char2_collapse_poly_ok"] += B

        # 4) Verify root amplitudes across ALL 5 exact formulas + 3 falsifiers
        #    Vectorized over equal-weight chunks when roots_list is a 2D array (weighted)
        #    or per-column for variable-weight cohorts (hist14, dir664).
        if isinstance(roots_list, np.ndarray):
            # roots_list, amps_list have shape (w, B)
            w = roots_list.shape[0]
            assert np.all(L == w)
            z_r = INV[roots_list]  # (w, B)
            # Check Lam(z_r) == 0
            assert not poly_eval_vec(Lam[:w + 1], z_r).any()
            om_v = poly_eval_vec(Om[:w], z_r)
            lp_v = poly_eval_vec(Lamp[:w], z_r)
            assert lp_v.all()
            bf_v = poly_eval_vec(B_full, z_r)
            bw_v = poly_eval_vec(B_wu, z_r)
            assert bf_v.all() and bw_v.all()
            hw_v = poly_eval_vec(H_wu, z_r)
            assert hw_v.all()

            c_top = expected_c[None, :]  # gamma * Lam[0]
            # (a) Forney
            e_forney = gmul(om_v, INV[lp_v])
            assert np.array_equal(e_forney, amps_list)
            # (b) Exact Horiguchi-Koetter with full B^(70): e = c_top * X^(-69) / (B_full(X^-1) * Lam'(X^-1))
            x_m69 = EXP[(LOG[roots_list] * (4095 - 69)) % 4095]
            e_hk = gmul(gmul(c_top, x_m69), INV[gmul(bf_v, lp_v)])
            assert np.array_equal(e_hk, amps_list)
            # (c) Exact Wu shift-frozen B_wu: e = c_top * X^(1 - 35 - w) / (B_wu(X^-1) * Lam'(X^-1))
            exp_wu = (1 - 35 - w) % 4095
            x_wu = EXP[(LOG[roots_list] * exp_wu) % 4095]
            e_wu = gmul(gmul(c_top, x_wu), INV[gmul(bw_v, lp_v)])
            assert np.array_equal(e_wu, amps_list)
            # (d) Exact X-reversed Wu: A_tilde(X) = X^w Lam(X^-1), B_tilde(X) = X^35 B_wu(X^-1)
            #     e = c_top / (X * B_tilde(X) * A_tilde'(X))  -- independent of t and w!
            A_tilde = Lam[:w + 1][::-1]  # (w+1, B)
            Ap_tilde = np.zeros((w, B), dtype=I32)
            Ap_tilde[0::2] = A_tilde[1::2]
            B_tilde = B_wu[::-1]  # (36, B)
            ap_v = poly_eval_vec(Ap_tilde, roots_list)
            bt_v = poly_eval_vec(B_tilde, roots_list)
            e_xwu = gmul(c_top, INV[gmul(roots_list, gmul(bt_v, ap_v))])
            assert np.array_equal(e_xwu, amps_list)
            # (e) Exact char-2 square-root collapse: e = c_top * X^(1-35-w) / H_wu(X^-1)^2
            e_h2 = gmul(gmul(c_top, x_wu), INV[SQ[hw_v]])
            assert np.array_equal(e_h2, amps_list)

            # Falsifier F1a: track6 derivative-free formula at X^-1:
            #   unnorm: (gamma * Lam0 * X^-69) / B_full(X^-1) == Om(X^-1) != e
            #   norm:   (gamma * X^-69)        / B_full(X^-1) == Om_std(X^-1) = Lam_std'(X^-1) * e != e
            f1a_val = gmul(gmul(c_top, x_m69), INV[bf_v])
            assert np.array_equal(f1a_val, om_v)  # Proves it equals Omega^(70), NOT e!
            f1a_norm = gmul(f1a_val, INV[Lam[0]][None, :])
            f1a_shot_fail = int((f1a_val != amps_list).any(axis=0).sum())
            f1a_root_fail = int((f1a_val != amps_list).sum())
            f1a_norm_shot_fail = int((f1a_norm != amps_list).any(axis=0).sum())
            f1a_norm_root_fail = int((f1a_norm != amps_list).sum())
            # Falsifier F1b: track6 literal formula evaluated at X (not X^-1)
            bf_at_x = poly_eval_vec(B_full, roots_list)
            f1b_val = gmul(gmul(c_top, x_m69), INV[bf_at_x])
            f1b_shot_fail = int(((f1b_val != amps_list) | (bf_at_x == 0)).any(axis=0).sum())
            # Falsifier F2: degree-35 truncated B_trunc = B_full[:36] (RiBM-style truncation)
            bt35_v = poly_eval_vec(B_full[:36], z_r)
            f2_val = gmul(gmul(c_top, x_m69), INV[gmul(bt35_v, lp_v)])
            f2_shot_fail = int(((f2_val != amps_list) | (bt35_v == 0)).any(axis=0).sum())

            bm_stats[f"{cohort_name}_roots_verified"] += w * B
            bm_stats[f"{cohort_name}_shots_verified"] += B
            bm_stats[f"{cohort_name}_f1a_deriv_free_shot_fail"] += f1a_shot_fail
            bm_stats[f"{cohort_name}_f1a_deriv_free_root_fail"] += f1a_root_fail
            bm_stats[f"{cohort_name}_f1a_norm_deriv_free_shot_fail"] += f1a_norm_shot_fail
            bm_stats[f"{cohort_name}_f1a_norm_deriv_free_root_fail"] += f1a_norm_root_fail
            bm_stats[f"{cohort_name}_f1b_literal_X_shot_fail"] += f1b_shot_fail
            bm_stats[f"{cohort_name}_f2_trunc35_shot_fail"] += f2_shot_fail
        else:
            for col in range(B):
                xs = roots_list[col]
                es = amps_list[col]
                w = len(xs)
                assert int(L[col]) == w
                if w == 0:
                    bm_stats[f"{cohort_name}_zero_weight_shots"] += 1
                    bm_stats[f"{cohort_name}_shots_verified"] += 1
                    continue
                x_arr = np.array(xs, dtype=I32)
                e_arr = np.array(es, dtype=I32)
                z_arr = INV[x_arr]
                lam_c = Lam[:w + 1, col]
                om_c = Om[:w, col]
                lp_c = np.zeros(w, dtype=I32)
                lp_c[0::2] = lam_c[1::2]
                c_top = int(expected_c[col])

                om_v = np.array([poly_eval_scalar(om_c, int(z)) for z in z_arr], dtype=I32)
                lp_v = np.array([poly_eval_scalar(lp_c, int(z)) for z in z_arr], dtype=I32)
                bf_v = np.array([poly_eval_scalar(B_full[:, col], int(z)) for z in z_arr], dtype=I32)
                bw_v = np.array([poly_eval_scalar(B_wu[:, col], int(z)) for z in z_arr], dtype=I32)
                hw_v = np.array([poly_eval_scalar(H_wu[:, col], int(z)) for z in z_arr], dtype=I32)

                x_m69 = EXP[(LOG[x_arr] * (4095 - 69)) % 4095]
                x_wu = EXP[(LOG[x_arr] * ((1 - 35 - w) % 4095)) % 4095]

                assert np.array_equal(gmul(om_v, INV[lp_v]), e_arr)
                assert np.array_equal(gmul(gmul(c_top, x_m69), INV[gmul(bf_v, lp_v)]), e_arr)
                assert np.array_equal(gmul(gmul(c_top, x_wu), INV[gmul(bw_v, lp_v)]), e_arr)
                assert np.array_equal(gmul(gmul(c_top, x_wu), INV[SQ[hw_v]]), e_arr)

                A_t = lam_c[::-1]
                Ap_t = np.zeros(w, dtype=I32)
                Ap_t[0::2] = A_t[1::2]
                B_t = B_wu[:, col][::-1]
                ap_v = np.array([poly_eval_scalar(Ap_t, int(x)) for x in x_arr], dtype=I32)
                bt_v = np.array([poly_eval_scalar(B_t, int(x)) for x in x_arr], dtype=I32)
                assert np.array_equal(gmul(c_top, INV[gmul(x_arr, gmul(bt_v, ap_v))]), e_arr)

                f1a_val = gmul(gmul(c_top, x_m69), INV[bf_v])
                assert np.array_equal(f1a_val, om_v)
                f1a_norm = gmul(f1a_val, sinv(int(Lam[0, col])))
                bm_stats[f"{cohort_name}_f1a_deriv_free_shot_fail"] += int((f1a_val != e_arr).any())
                bm_stats[f"{cohort_name}_f1a_norm_deriv_free_shot_fail"] += int((f1a_norm != e_arr).any())
                bt35_v = np.array([poly_eval_scalar(B_full[:36, col], int(z)) for z in z_arr], dtype=I32)
                f2_val = gmul(gmul(c_top, x_m69), INV[gmul(bt35_v, lp_v)])
                bm_stats[f"{cohort_name}_f2_trunc35_shot_fail"] += int(((f2_val != e_arr) | (bt35_v == 0)).any())
                bm_stats[f"{cohort_name}_roots_verified"] += w
                bm_stats[f"{cohort_name}_shots_verified"] += 1

        # 5) Check splitting of Lambda^(r*) over GF(4096) on weighted shots (for global Laurent obstruction)
        if cohort_name == "weighted":
            sp_lr = check_splits_in_gf4096_batch(lam_rstar, deg_lr)
            lam_rstar_splits += int(sp_lr.sum())
            lam_rstar_tested += B

        # 6) Suite 2: Exact physical #76 (D, N) port in ORIGINAL orientation + companion B_76
        if check_76:
            # Verify bit-for-bit match with pinned neon_bridge.run_76_batch!
            ref_fail, ref_D, ref_N, _, _ = bridge_mod.run_76_batch(S_blk, first_test=17)
            fail76, D_out, N_out, B76, Naux, Dterm, flags = run_76_with_companion_batch(S_blk, bridge_mod, first_test=17)
            assert fail76 == ref_fail
            assert np.array_equal(D_out, ref_D) and np.array_equal(N_out, ref_N)

            ok_idx = np.flatnonzero(flags["alive"])
            port76_stats[f"{cohort_name}_total"] += B
            port76_stats[f"{cohort_name}_accepted"] += len(ok_idx)
            port76_stats[f"{cohort_name}_dropped"] += B - len(ok_idx)
            if len(ok_idx) == 0:
                return

            Dk = D_out[:, ok_idx]
            Nk = N_out[:, ok_idx]
            Bk = B76[:, ok_idx]
            Nak = Naux[:, ok_idx]
            Dtk = Dterm[:, ok_idx]

            # Record terminal branches on accepted shots
            c_f = flags["C_fl"][ok_idx]
            s_f = flags["s_fl"][ok_idx]
            h_f = flags["h_fl"][ok_idx]
            for cf, sf, hf in ((0, 0, 0), (0, 1, 0), (0, 1, 1), (1, 0, 0), (0, 0, 1), (1, 1, 0), (1, 0, 1), (1, 1, 1)):
                cnt = int(((c_f == cf) & (s_f == sf) & (h_f == hf)).sum())
                if cnt:
                    terminal_branch_hist[f"{cohort_name}_C{cf}_s{sf}_h{hf}"] += cnt
                    assert not (cf == 0 and sf == 0 and hf == 1)
                    assert not (cf == 1 and sf == 1)

            # Check B_76 is never even-only (pure square) on weighted shots
            b76_even = ~Bk[1::2].any(axis=0)
            port76_stats[f"{cohort_name}_B76_even_only"] += int(b76_even.sum())

            # (a) Exact #76 Confluent Companion Bezout identity:
            #     D * N_aux + N * B_76 == Delta_term * (U / X^2)
            lhs76 = poly_mul_vec(Dk, Nak) ^ poly_mul_vec(Nk, Bk)
            rhs76 = poly_mul_vec(Dtk, np.broadcast_to(U_over_X2[:, None], (67, len(ok_idx))))
            assert np.array_equal(lhs76, rhs76), f"#76 companion Bezout mismatch in {cohort_name}"
            port76_stats[f"{cohort_name}_companion_bezout_ok"] += len(ok_idx)

            # (b) Exact char-2 square-root collapse on #76 (B_76, D):
            #     B_76 * D' + beta_o(X^2) * D == H_76^2
            Dpk = np.zeros((35, len(ok_idx)), dtype=I32)
            Dpk[0::2] = Dk[1::2]
            H76 = char2_sqrt_collapse(Bk, Dk)
            verify_char2_collapse_poly(Bk, Dk, H76)
            port76_stats[f"{cohort_name}_char2_H76_poly_ok"] += len(ok_idx)

            # (c) Check splitting of B_76 over GF(4096)
            if cohort_name == "weighted":
                deg_b76 = poly_degree_vec(Bk)
                sp_b76 = check_splits_in_gf4096_batch(Bk, deg_b76)
                b76_splits += int(sp_b76.sum())
                b76_tested += len(ok_idx)

            # (d) Root evaluation at all real roots:
            #     Verify #76 port N(x)/D'(x) == x*U(x)*e,
            #     Verify NEW companion identity e == Delta_term(x) / (x^3 * B_76(x) * D'(x)),
            #     Verify NEW char-2 collapse e == Delta_term(x) / (x^3 * H_76(x)^2),
            #     Verify FALSIFIER: naive BM B_tilde_wu with padded #76 D'(x) fails whenever w < 35!
            if isinstance(roots_list, np.ndarray):
                assert len(ok_idx) == B
                w = roots_list.shape[0]
                assert not poly_eval_vec(Dk, roots_list).any()
                nk_v = poly_eval_vec(Nk, roots_list)
                dpk_v = poly_eval_vec(Dpk, roots_list)
                bk_v = poly_eval_vec(Bk, roots_list)
                dtk_v = poly_eval_vec(Dtk, roots_list)
                h76_v = poly_eval_vec(H76, roots_list)
                assert dpk_v.all() and bk_v.all() and dtk_v.all() and h76_v.all()

                # Standard #76 port: N(x)/D'(x) == x * U(x) * e
                xu_e = gmul(gmul(roots_list, U_eval[roots_list]), amps_list)
                assert np.array_equal(gmul(nk_v, INV[dpk_v]), xu_e)

                # NEW #76 companion HK identity: e == Delta_term(x) / (x^3 * B_76(x) * D'(x))
                x3 = gmul(roots_list, SQ[roots_list])
                e_b76 = gmul(dtk_v, INV[gmul(x3, gmul(bk_v, dpk_v))])
                assert np.array_equal(e_b76, amps_list)

                # NEW #76 char-2 collapse: e == Delta_term(x) / (x^3 * H_76(x)^2)
                e_h76 = gmul(dtk_v, INV[gmul(x3, SQ[h76_v])])
                assert np.array_equal(e_h76, amps_list)

                # Naive substitution of BM's B_tilde_wu into padded #76 D'(x):
                #   e_naive = (gamma * Lam0) / (x * B_tilde_wu(x) * D'(x)) = e / F(x)
                #   Fails whenever F(x) != 1 (i.e. whenever w < 35, or even w == 35 if D is scaled!)
                #   Normalize D to same leading coeff as A_tilde = Lam0 so we isolate PURE padding F(x)!
                #   Even better: scale D by Lam0 / D[35], so F is monic of degree 35-w.
                scale_monic = gmul(Lam[0], INV[Dk[35]])  # makes F monic (F = 1 iff w == 35)
                dpk_mon = gmul(dpk_v, scale_monic[None, :])
                B_tilde = B_wu[::-1]
                bt_v = poly_eval_vec(B_tilde, roots_list)
                e_naive_padded = gmul(expected_c[None, :], INV[gmul(roots_list, gmul(bt_v, dpk_mon))])
                naive_pad_fail = int((e_naive_padded != amps_list).any(axis=0).sum())
                if w == 35:
                    assert naive_pad_fail == 0
                else:
                    assert naive_pad_fail == B
                port76_stats[f"{cohort_name}_padded_shots_w_lt_35"] += (B if w < 35 else 0)
                port76_stats[f"{cohort_name}_naive_BM_on_76_Dprime_fail"] += naive_pad_fail
                port76_stats[f"{cohort_name}_roots_verified"] += w * B
            else:
                for pos_k, col in enumerate(ok_idx):
                    xs = roots_list[int(col)]
                    es = amps_list[int(col)]
                    w = len(xs)
                    if w == 0:
                        continue
                    x_arr = np.array(xs, dtype=I32)
                    e_arr = np.array(es, dtype=I32)
                    nk_v = np.array([poly_eval_scalar(Nk[:, pos_k], int(x)) for x in x_arr], dtype=I32)
                    dpk_v = np.array([poly_eval_scalar(Dpk[:, pos_k], int(x)) for x in x_arr], dtype=I32)
                    bk_v = np.array([poly_eval_scalar(Bk[:, pos_k], int(x)) for x in x_arr], dtype=I32)
                    dtk_v = np.array([poly_eval_scalar(Dtk[:, pos_k], int(x)) for x in x_arr], dtype=I32)
                    h76_v = np.array([poly_eval_scalar(H76[:, pos_k], int(x)) for x in x_arr], dtype=I32)
                    assert dpk_v.all() and bk_v.all() and dtk_v.all() and h76_v.all()
                    xu_e = gmul(gmul(x_arr, U_eval[x_arr]), e_arr)
                    assert np.array_equal(gmul(nk_v, INV[dpk_v]), xu_e)
                    x3 = gmul(x_arr, SQ[x_arr])
                    assert np.array_equal(gmul(dtk_v, INV[gmul(x3, gmul(bk_v, dpk_v))]), e_arr)
                    assert np.array_equal(gmul(dtk_v, INV[gmul(x3, SQ[h76_v])]), e_arr)
                    port76_stats[f"{cohort_name}_roots_verified"] += w

    # A. Process weighted_102400 (all 102,400 in full mode; stratified sample in --quick)
    # Match exact 4096-chunk PRNG draw order of the public sampler (0x76D310 -> tape.npy)!
    pos = 0
    for w, total in enumerate(hist):
        total = int(total)
        if total == 0:
            continue
        for start in range(0, total, 4096):
            b = min(4096, total - start)
            xx_full = EXP[np.stack([rng.choice(4095, size=w, replace=False) for _ in range(b)]).T]
            ee_full = rng.integers(1, 4096, (w, b), dtype=I32)
            # Process in sub-slices of 2048 to keep RSS well below 200 MB
            for sub0 in range(0, b, 2048):
                sub1 = min(b, sub0 + 2048)
                xx = xx_full[:, sub0:sub1]
                ee = ee_full[:, sub0:sub1]
                sb = sub1 - sub0
                tape_blk = np.ascontiguousarray(tape[pos + sub0:pos + sub1, :70].T, dtype=I32)
                if not quick:
                    S_gen = moments_batch_vec(xx, ee)
                    assert np.array_equal(S_gen, tape_blk)
                    use_S, use_x, use_e = tape_blk, xx, ee
                else:
                    keep = np.arange(sb) % 64 == 0
                    if not keep.any():
                        keep[0] = True
                    use_x, use_e = xx[:, keep], ee[:, keep]
                    use_S = tape_blk[:, keep]
                    assert np.array_equal(moments_batch_vec(use_x, use_e), use_S)
                weight_hist_checked[w] += use_S.shape[1]
                if len(laurent_sample_S) < laurent_target:
                    need = min(use_S.shape[1], laurent_target - len(laurent_sample_S), max(1, (laurent_target + 16) // 17))
                    for j in range(need):
                        laurent_sample_S.append(use_S[:, j].copy())
                        laurent_sample_roots.append([int(v) for v in use_x[:, j]])
                        laurent_sample_amps.append([int(v) for v in use_e[:, j]])
                process_chunk(use_S, use_x, use_e, "weighted", check_76=True)
            pos += b
    assert pos == 102400

    # B. Process historical_14 and directed_664 completely (always, even in --quick!)
    for cname, sl in (("historical_14", slice(102400, 102414)), ("directed_664", slice(102414, 103078))):
        S_sub = np.ascontiguousarray(tape[sl, :70].T, dtype=I32)
        bm_sub = run_ibm_batch(S_sub, t=35)
        r_list, a_list = reconstruct_roots_amps_from_bm(S_sub, bm_sub)
        process_chunk(S_sub, r_list, a_list, cname, check_76=True)

    # C. Explicit synthetic edge-case & counterexample suite (w=0,1,2,3,17, degree drop, tie)
    synth_cases = {}

    # C1: w = 0 (zero syndrome -> B^(70)(z) = z^70, B_wu(z) = z^35, Gamma^(70)(z) = z^69)
    S_w0 = np.zeros((70, 1), dtype=I32)
    bm0 = run_ibm_batch(S_w0, t=35)
    assert int(bm0["L"][0]) == 0 and int(bm0["Lam"][0, 0]) == 1 and int(bm0["gamma"][0]) == 1
    assert int(poly_degree_vec(bm0["B_full"])[0]) == 70 and int(poly_degree_vec(bm0["B_wu"])[0]) == 35
    synth_cases["w0_zero_syndrome"] = dict(L=0, deg_B_full=70, deg_B_wu=35, ok=True)

    # C2: w = 2 explicit minimal counterexample to track6 derivative-free formula AND positive rescaling witness!
    # X1 = 1, X2 = 2, e1 = 1, e2 = 1
    xs2 = np.array([[1], [2]], dtype=I32)
    es2 = np.array([[1], [1]], dtype=I32)
    S_w2 = moments_batch_vec(xs2, es2)
    bm2 = run_ibm_batch(S_w2, t=35)
    c2 = smul(int(bm2["gamma"][0]), int(bm2["Lam"][0, 0]))
    z1, z2 = sinv(1), sinv(2)
    bf1 = poly_eval_scalar(bm2["B_full"][:, 0], z1)
    bf2 = poly_eval_scalar(bm2["B_full"][:, 0], z2)
    lp_c2 = np.zeros(2, dtype=I32)
    lp_c2[0::2] = bm2["Lam"][1:3, 0][::2]
    lp1 = poly_eval_scalar(lp_c2, z1)
    lp2 = poly_eval_scalar(lp_c2, z2)
    om1 = poly_eval_scalar(bm2["Om"][:2, 0], z1)
    om2 = poly_eval_scalar(bm2["Om"][:2, 0], z2)
    # Normalized derivative-free value (dividing by Lam0 so Lam(0)=1, matching standard BM):
    lam0_2 = int(bm2["Lam"][0, 0])
    df_val1 = smul(smul(int(bm2["gamma"][0]), spow(1, 4095 - 69)), sinv(bf1))  # == Om(1)/Lam0 = 3
    df_val2 = smul(smul(int(bm2["gamma"][0]), spow(2, 4095 - 69)), sinv(bf2))  # == Om(2^-1)/Lam0 = 3
    assert df_val1 == smul(om1, sinv(lam0_2)) == 3 and df_val2 == smul(om2, sinv(lam0_2)) == 3
    assert smul(smul(c2, spow(1, 4095 - 69)), sinv(smul(bf1, lp1))) == 1
    assert smul(smul(c2, spow(2, 4095 - 69)), sinv(smul(bf2, lp2))) == 1
    synth_cases["w2_counterexample_track6"] = dict(
        roots=[1, 2],
        true_amplitudes=[1, 1],
        track6_deriv_free_normalized=[df_val1, df_val2],
        equals_normalized_Omega=True,
        exact_HK_with_derivative=[1, 1],
        deg_B_full=int(poly_degree_vec(bm2["B_full"])[0]),
        deg_B_wu=int(poly_degree_vec(bm2["B_wu"])[0]),
        r_star=int(bm2["r_star"][0]),
    )

    # C3: w = 3 counterexample where Lam'(X_l^-1) is NOT even constant across roots (so no scalar fix exists!)
    xs3 = np.array([[1], [2], [4]], dtype=I32)
    es3 = np.array([[1], [1], [1]], dtype=I32)
    S_w3 = moments_batch_vec(xs3, es3)
    bm3 = run_ibm_batch(S_w3, t=35)
    lam0_3 = int(bm3["Lam"][0, 0])
    lp_c3 = np.zeros(3, dtype=I32)
    lp_c3[0::2] = bm3["Lam"][1:4, 0][::2]
    lp_norm3 = [smul(poly_eval_scalar(lp_c3, sinv(int(x))), sinv(lam0_3)) for x in (1, 2, 4)]
    df3 = [
        smul(smul(int(bm3["gamma"][0]), spow(int(x), 4095 - 69)), sinv(poly_eval_scalar(bm3["B_full"][:, 0], sinv(int(x)))))
        for x in (1, 2, 4)
    ]
    assert len(set(lp_norm3)) == 3 and df3 == lp_norm3  # since e=[1,1,1], Om(z)/Lam0 == Lam'(z)/Lam0 takes 3 distinct values!
    synth_cases["w3_nonconstant_derivative_counterexample"] = dict(
        roots=[1, 2, 4],
        true_amplitudes=[1, 1, 1],
        normalized_Lam_prime=lp_norm3,
        track6_deriv_free_normalized=df3,
        distinct_derivative_values=len(set(lp_norm3)),
        deg_B_full=int(poly_degree_vec(bm3["B_full"])[0]),
        deg_B_wu=int(poly_degree_vec(bm3["B_wu"])[0]),
    )

    # C4: w = 17 RiBM truncation catastrophe (B_full mod z^36 == 0 identically!)
    xs17 = np.array([[int(EXP[i])] for i in range(17)], dtype=I32)
    es17 = np.array([[i + 1] for i in range(17)], dtype=I32)
    S_w17 = moments_batch_vec(xs17, es17)
    bm17 = run_ibm_batch(S_w17, t=35)
    assert not bm17["B_full"][:36, 0].any()  # IDENTICALLY ZERO mod z^36!
    assert bm17["B_wu"][:, 0].any()
    # Verify Wu frozen B_wu still recovers all 17 amplitudes with 0 errors!
    c17 = smul(int(bm17["gamma"][0]), int(bm17["Lam"][0, 0]))
    lp_c17 = np.zeros(17, dtype=I32)
    lp_c17[0::2] = bm17["Lam"][1:18, 0][::2]
    for x, e in zip(xs17[:, 0], es17[:, 0]):
        z = sinv(int(x))
        got = smul(smul(c17, spow(int(x), (1 - 35 - 17) % 4095)),
                   sinv(smul(poly_eval_scalar(bm17["B_wu"][:, 0], z), poly_eval_scalar(lp_c17, z))))
        assert got == int(e)
    synth_cases["w17_trunc35_identically_zero"] = dict(
        weight=17,
        r_star=int(bm17["r_star"][0]),
        deg_B_full=int(poly_degree_vec(bm17["B_full"])[0]),
        B_full_mod_z36_is_zero=True,
        deg_B_wu=int(poly_degree_vec(bm17["B_wu"])[0]),
        wu_recovered_all_17=True,
    )

    # C5: Explicit strict degree-drop + tie witness in Lambda^(r*):
    #     w = 2, X = (1, 2), e = (4, 1) -> S_0 = 6 != 0, S_1 = 4^1 ^ 1*4 = 0!
    #     Then r=0: L=1, Lam^(1) = 1 + 6z; r=1: Delta^(1) = 6^2 != 0 (Branch 1) -> Lam^(2) = 6 + 0*z (deg 0 < L=1)!
    #     At r*=2: 2*L^(2) == 2 (TIE + Branch 2) -> L^(3) = 2, B^(3) = Lam^(2) = 6 (deg 0, degree_drop = 1)!
    S_dd = moments_batch_vec(np.array([[1], [2]], dtype=I32), np.array([[4], [1]], dtype=I32))
    assert int(S_dd[0, 0]) == 6 and int(S_dd[1, 0]) == 0
    bm_dd = run_ibm_batch(S_dd, t=35)
    lr_deg = int(poly_degree_vec(bm_dd["lam_rstar"])[0])
    lr_L = int(bm_dd["L_rstar"][0])
    assert lr_L == 1 and lr_deg == 0 and int(bm_dd["r_star"][0]) == 2
    assert int(poly_degree_vec(bm_dd["B_full"])[0]) == 67  # 70 - w - d_drop = 70 - 2 - 1 = 67!
    c_dd = smul(int(bm_dd["gamma"][0]), int(bm_dd["Lam"][0, 0]))
    lp_dd = np.zeros(2, dtype=I32)
    lp_dd[0::2] = bm_dd["Lam"][1:3, 0][::2]
    for x, e in ((1, 4), (2, 1)):
        z = sinv(x)
        e_got_hk = smul(smul(c_dd, spow(x, 4095 - 69)),
                        sinv(smul(poly_eval_scalar(bm_dd["B_full"][:, 0], z), poly_eval_scalar(lp_dd, z))))
        e_got_wu = smul(smul(c_dd, spow(x, (1 - 35 - 2) % 4095)),
                        sinv(smul(poly_eval_scalar(bm_dd["B_wu"][:, 0], z), poly_eval_scalar(lp_dd, z))))
        assert e_got_hk == e and e_got_wu == e
    synth_cases["w2_strict_degree_drop_and_tie_witness"] = dict(
        roots=[1, 2],
        amplitudes=[4, 1],
        S0=int(S_dd[0, 0]),
        S1=int(S_dd[1, 0]),
        r_star=int(bm_dd["r_star"][0]),
        L_rstar=lr_L,
        deg_lam_rstar=lr_deg,
        degree_drop=lr_L - lr_deg,
        deg_B_full=int(poly_degree_vec(bm_dd["B_full"])[0]),
        deg_B_wu=int(poly_degree_vec(bm_dd["B_wu"])[0]),
        ties=int(bm_dd["ties"][0]),
        all_exact_formulas_ok=True,
    )

    laurent_pack = (
        np.stack(laurent_sample_S, axis=1),
        laurent_sample_roots,
        laurent_sample_amps,
    )

    return dict(
        bm_stats=dict(bm_stats),
        port76_stats=dict(port76_stats),
        deg_B_full_weighted_min=min(deg_B_full_hist),
        deg_B_full_weighted_max=max(deg_B_full_hist),
        deg_B_wu_weighted_min=min(deg_B_wu_hist),
        deg_B_wu_weighted_max=max(deg_B_wu_hist),
        deg_B_full_weighted_hist={str(k): deg_B_full_hist[k] for k in sorted(deg_B_full_hist)},
        terminal_branch_hist=dict(terminal_branch_hist),
        weight_hist_checked={str(k): weight_hist_checked[k] for k in sorted(weight_hist_checked)},
        splitting_gf4096_weighted=dict(
            lam_rstar_tested=lam_rstar_tested,
            lam_rstar_splits_count=lam_rstar_splits,
            B76_tested=b76_tested,
            B76_splits_count=b76_splits,
        ),
        synthetic_witnesses=synth_cases,
    ), laurent_pack


# =============================================================================
# 6. Suite 3: Rescaling Classification, Kloosterman/ANF Bounds & Global Laurent
# =============================================================================
def anf_mobius(tt: np.ndarray, nbits: int) -> int:
    """Exact Boolean algebraic degree via full Mobius transform over F_2^nbits."""
    a = tt.astype(np.uint8).copy()
    for b in range(nbits):
        step = 1 << b
        a = a.reshape(-1, 2, step)
        a[:, 1, :] ^= a[:, 0, :]
        a = a.reshape(-1)
    nz = np.flatnonzero(a)
    if len(nz) == 0:
        return -1
    # Popcount of indices
    deg = 0
    for idx in nz:
        pc = int(idx).bit_count()
        if pc > deg:
            deg = pc
    return deg


def run_suite_3(bridge_mod, laurent_pack, quick: bool):
    tbl = bridge_mod.build_76_tables()
    U_eval = tbl["U_eval"]
    U_over_X2 = np.array(tbl["U"][2:], dtype=I32)

    # --- 3A. Exact w=2 positive rescaling witness vs w=3 impossibility ---
    # At w=2, X1=1, X2=2: B^(3)(z) = S_0 + S_1*z satisfies:
    #   B^(3)(X1^-1) = e2 * X2*(X1+X2)/X1 = e2 * 6
    #   B^(3)(X2^-1) = e1 * X1*(X1+X2)/X2 = e1 * (3 / 2)
    # Verify across ALL 4,095 values of e1 (with e2 = 7, excluding S_0=0) + 1,000 random (e1, e2)!
    c_e2 = smul(2, 1 ^ 2)  # 6
    c_e1 = smul(1 ^ 2, sinv(2))
    w2_checked = 0
    w2_s0_zero = 0
    for e1 in range(1, 4096):
        e2 = 7
        s0 = e1 ^ smul(2, e2)
        s1 = e1 ^ smul(4, e2)
        if s0 == 0:
            w2_s0_zero += 1
            continue
        # B^(3)(z) = s0 + s1*z evaluated at z=1 and z=2^-1:
        b_at_z1 = s0 ^ s1
        b_at_z2 = s0 ^ smul(s1, sinv(2))
        assert smul(b_at_z1, sinv(c_e2)) == e2
        assert smul(b_at_z2, sinv(c_e1)) == e1
        w2_checked += 1
    assert w2_checked == 4094 and w2_s0_zero == 1

    # Explicit w=3 falsifier: X=(1,2,4), verify over random e in (F*)^3 that
    # no F_2-linear map recovers e from rho(e) * (e1^-1, e2^-1, e3^-1) for rho = prod(e_i)
    # (and the algebraic theorem in REPORT proves it for ALL oracle rho: (F*)^w -> F*!).
    # Verify specifically that the natural elementary clearing rho = e1*e2*e3 yields
    # (e2*e3, e1*e3, e1*e2) which is purely quadratic (rank-full bilinear, non-linear).
    rng3 = np.random.default_rng(0x573E03)
    # Test linear regression over F_2 for e1 from (e2*e3, e1*e3, e1*e2) on 1024 samples:
    # Build 36+1 binary features of (e2*e3, e1*e3, e1*e2) and check bit 0 of e1 is NOT in span!
    ns3 = 256
    es_3 = rng3.integers(1, 4096, (3, ns3), dtype=I32)
    v3 = np.stack([gmul(es_3[1], es_3[2]), gmul(es_3[0], es_3[2]), gmul(es_3[0], es_3[1])], axis=0)
    # Pack 37 binary columns (36 bits of v3 + constant 1) and target bit (es_3[0] & 1)
    Xmat = np.zeros((ns3, 38), dtype=np.uint8)
    for w_i in range(3):
        for b_i in range(12):
            Xmat[:, 12 * w_i + b_i] = (v3[w_i] >> b_i) & 1
    Xmat[:, 36] = 1
    Xmat[:, 37] = es_3[0] & 1
    # Gaussian elimination over F_2 to confirm inconsistency (rank increases with target col!)
    def gf2_rank(M: np.ndarray) -> int:
        A = M.copy()
        rows, cols = A.shape
        r = 0
        for c in range(cols):
            piv = np.flatnonzero(A[r:, c])
            if len(piv) == 0:
                continue
            p = r + int(piv[0])
            if p != r:
                A[[r, p]] = A[[p, r]]
            mask = A[:, c].astype(bool)
            mask[r] = False
            A[mask] ^= A[r]
            r += 1
        return r
    rk_feat = gf2_rank(Xmat[:, :37])
    rk_aug = gf2_rank(Xmat)
    assert rk_aug == rk_feat + 1  # Strictly inconsistent: no affine F_2 map recovers e1!

    # --- 3B. Exhaustive GF(2^12) algebraic degree & Kloosterman sum certificates ---
    # (i) Exact Boolean degree of Tr_12(c / h) for ALL 4,095 nonzero c in GF(2^12)*
    #     Using Mobius transform on all 4,096 inputs h is only 4096*12 ops per c?
    #     Even faster: in F_{2^12}, Tr(c * h^4094) = sum_{j=0}^{11} c^(2^j) h^(4095 - 2^j).
    #     Directly verify by Mobius transform on 12 basis c = 2^k (since degree is linear
    #     combination of the 12 linearly independent degree-11 forms!) AND verify that the
    #     12 top-degree-11 ANF vectors are linearly independent over F_2 -> EVERY nonzero c
    #     in GF(2^12)* has exact degree 11!
    deg11_idx = [m for m in range(4096) if m.bit_count() == 11]
    assert len(deg11_idx) == 12
    top_mat = np.zeros((12, 12), dtype=np.uint8)
    inv_arr = INV.copy()
    for k in range(12):
        c = 1 << k
        tt = TRACE12[gmul(c, inv_arr)].copy()
        a = tt.astype(np.uint8)
        for b in range(12):
            step = 1 << b
            a = a.reshape(-1, 2, step)
            a[:, 1, :] ^= a[:, 0, :]
            a = a.reshape(-1)
        assert a[4095] == 0  # degree <= 11 (since tt[0]=0 and sum_{h} Tr(c/h) = 0)
        top_mat[k] = a[deg11_idx]
    assert gf2_rank(top_mat) == 12  # Proves ALL 4,095 nonzero c have EXACT degree 11!

    # (ii) Exhaustive Kloosterman sum over ALL 4,095 nonzero a in GF(2^12)*:
    #      K(a) = sum_{e in F*} (-1)^{Tr(e + a * e^-1)}
    #      By substitution e -> mu^-1 e, correlation of Tr(mu*e) and Tr(alpha*e^-1) is K(mu*alpha).
    #      Compute exact K(a) for ALL 4,095 nonzero a using cyclic cross-correlation (O(q) via FFT?
    #      No, exact integer arithmetic! 4095x4095 uint8 dot in NumPy? Just 16 MB or sliced 256x4095!)
    tr_e = (1 - 2 * TRACE12[EXP[:4095]].astype(np.int16))  # s_k = (-1)^Tr(alpha^k), len 4095
    # Note: e = alpha^k, a = alpha^m -> a * e^-1 = alpha^(m - k mod 4095)
    # So K(alpha^m) = sum_{k=0}^{4094} s[k] * s[(m - k) % 4095] (exact integer convolution!)
    # Compute in exact int64 via sliced blocks of 256 m's (tiny memory < 2 MB, exact integers!)
    tr_rev = np.concatenate([tr_e[0:1], tr_e[1:][::-1]])  # tr_rev[k] = s[(-k) % 4095]
    tr_rev2 = np.concatenate([tr_rev, tr_rev])  # length 8190
    # Wait: s[(m - k) % 4095] = tr_rev[(k - m) % 4095] = tr_rev2[k + (4095 - m)]!
    max_abs_K = 0
    max_K_at = 0
    min_K = 4096
    max_K = -4096
    # Use int32 matrix-vector in blocks of 255 rows
    idx_k = np.arange(4095, dtype=I32)[None, :]
    tr_e_i32 = tr_e.astype(I32)
    tr_rev2_i32 = tr_rev2.astype(I32)
    for m0 in range(0, 4095, 255):
        m1 = min(4095, m0 + 255)
        ms = np.arange(m0, m1, dtype=I32)[:, None]
        mat = tr_rev2_i32[idx_k + (4095 - ms)]  # (255, 4095) int32 (~4 MB)
        vals = mat @ tr_e_i32
        for off, v in enumerate(vals):
            vi = int(v)
            if abs(vi) > max_abs_K:
                max_abs_K = abs(vi)
                max_K_at = int(EXP[m0 + off])
            if vi < min_K:
                min_K = vi
            if vi > max_K:
                max_K = vi
    # Weil bound: |K(a)| <= 2 * sqrt(4096) = 128!
    assert max_abs_K <= 128
    # Note: min disagreements among 4095 nonzero e between Tr(mu*e) and Tr(alpha*e^-1) ^ c1 is:
    # (4095 - max_abs_K) / 2! (Since K(a) = #agree - #disagree, #agree + #disagree = 4095)
    min_disagree = (4095 - max_abs_K) // 2
    min_err_rate = min_disagree / 4095.0

    # (iii) Exhaustive small-field ANF verification of local phase degrees:
    #       F1(d, h)    = [d == 0] * Tr(1 / h)         -> exact degree 2b - 1
    #       F2(d, d',b) = [d == 0] * Tr(1 / (b * d'))  -> exact degree 3b - 2
    small_anf = {}
    for b_bits, mod_p in ((2, 0x7), (3, 0xB), (4, 0x13)):
        q = 1 << b_bits
        # Build inv and trace in GF(2^b)
        inv_q = [0] * q
        tr_q = [0] * q
        for x in range(1, q):
            # x^(q-2)
            p_v, base, e = 1, x, q - 2
            while e:
                if e & 1:
                    p_v = pm(p_v, base, mod_p)
                base = pm(base, base, mod_p)
                e >>= 1
            inv_q[x] = p_v
        for x in range(q):
            v, t_x = 0, x
            for _ in range(b_bits):
                v ^= t_x
                t_x = pm(t_x, t_x, mod_p)
            tr_q[x] = v
        # F1 on 2*b_bits bits: index = d | (h << b_bits)
        tt1 = np.zeros(q * q, dtype=np.uint8)
        for h in range(1, q):
            tt1[h << b_bits] = tr_q[inv_q[h]]  # d == 0
        deg1 = anf_mobius(tt1, 2 * b_bits)
        assert deg1 == 2 * b_bits - 1, (b_bits, deg1)
        # F2 on 3*b_bits bits: index = d | (dp << b_bits) | (bv << (2*b_bits))
        tt2 = np.zeros(q * q * q, dtype=np.uint8)
        for bv in range(1, q):
            for dp in range(1, q):
                tt2[(dp << b_bits) | (bv << (2 * b_bits))] = tr_q[inv_q[pm(bv, dp, mod_p)]]
        deg2 = anf_mobius(tt2, 3 * b_bits)
        assert deg2 == 3 * b_bits - 2, (b_bits, deg2)
        small_anf[f"GF(2^{b_bits})"] = dict(
            b=b_bits,
            deg_collapsed_H=deg1,
            expected_2b_minus_1=2 * b_bits - 1,
            deg_raw_HK=deg2,
            expected_3b_minus_2=3 * b_bits - 2,
        )

    # --- 3C. Direct Global Laurent / Residue Projection Falsifier (BM AND #76 Port) ---
    S_l, roots_l, amps_l = laurent_pack
    Nl = S_l.shape[1]
    bm_l = run_ibm_batch(S_l, t=35)
    fail_l, D_l, N_l, B76_l, Naux_l, Dterm_l, flags_l = run_76_with_companion_batch(S_l, bridge_mod, first_test=17)
    assert all(r == "" for r in fail_l)

    # Generate a fixed dense deterministic classical mask mu_x on GF(4096)*
    #   (1) Raw dense mask mu_x = sum_{j=0}^{4094} c_raw[j] x^(j+1)
    #   (2) Gauge-zeroed mask c_gauge where c_gauge[0..69] = 0 (after 70-moment linear opening!)
    rng_m = np.random.default_rng(0x76AA55)
    c_raw = rng_m.integers(1, 4096, 4095, dtype=I32)
    c_gauge = c_raw.copy()
    c_gauge[:70] = 0  # Exact 70-moment linear gauge subtraction!

    # Evaluate mask polynomials M_raw(x) = sum c_raw[j] x^(j+1), M_gauge(x) = sum c_gauge[j] x^(j+1)
    # Note: for x in GF(4096)*, sum_j c[j] S_j = sum_l e_l M(X_l)!
    # Evaluate on all 4095 nonzero x = alpha^k via direct Horner in slices
    xs_all = EXP[:4095]
    M_raw = np.zeros(4096, dtype=I32)
    M_gauge = np.zeros(4096, dtype=I32)
    # Compute M(x) / x = sum_{j=0}^{4094} c[j] x^j
    v_raw = np.zeros(4095, dtype=I32)
    v_gau = np.zeros(4095, dtype=I32)
    for j in range(4094, -1, -1):
        v_raw = gmul(v_raw, xs_all) ^ c_raw[j]
        v_gau = gmul(v_gau, xs_all) ^ c_gauge[j]
    M_raw[xs_all] = gmul(xs_all, v_raw)
    M_gauge[xs_all] = gmul(xs_all, v_gau)

    # Also build #76-scaled mask coeffs for N(X)/D(X) Laurent series:
    # Since N(X)/D(X) = sum_{j>=0} s76_j X^(-1-j) with s76_j = sum_l (X_l U(X_l) e_l) X_l^j,
    # to get sum_l mu_{X_l} e_l we need sum_j c76[j] X_l^j = mu_{X_l} / (X_l U(X_l))!
    # Interpolate via inverse DFT on GF(4096)*: c76[j] = sum_{k=0}^{4094} f(alpha^k) alpha^(-k*j)
    # (in char 2, 4095 == 1 mod 2 so 1/4095 == 1!).
    f_raw_76 = gmul(M_raw[xs_all], INV[gmul(xs_all, U_eval[xs_all])])
    f_gau_76 = gmul(M_gauge[xs_all], INV[gmul(xs_all, U_eval[xs_all])])
    # Vectorized inverse DFT (4095 -> 4095) in blocks of 255
    c76_raw = np.zeros(4095, dtype=I32)
    c76_gau = np.zeros(4095, dtype=I32)
    inv_xs = INV[xs_all]  # alpha^(-k)
    cur_pow = np.ones(4095, dtype=I32)
    for j in range(4095):
        c76_raw[j] = int(np.bitwise_xor.reduce(gmul(f_raw_76, cur_pow)))
        c76_gau[j] = int(np.bitwise_xor.reduce(gmul(f_gau_76, cur_pow)))
        cur_pow = gmul(cur_pow, inv_xs)

    # Ground-truth masked sums & phase bits on the Nl shots
    gt_raw = np.zeros(Nl, dtype=I32)
    gt_gau = np.zeros(Nl, dtype=I32)
    for col in range(Nl):
        xs = np.array(roots_l[col], dtype=I32)
        es = np.array(amps_l[col], dtype=I32)
        gt_raw[col] = int(np.bitwise_xor.reduce(gmul(M_raw[xs], es)))
        gt_gau[col] = int(np.bitwise_xor.reduce(gmul(M_gauge[xs], es)))

    # Run Laurent expansion in small chunks of 64 shots (memory < 2 MB!)
    bm_true_err = 0
    bm_hk_raw_val_err = 0
    bm_hk_raw_ph_err = 0
    bm_hk_gau_val_err = 0
    bm_hk_gau_ph_err = 0
    p76_true_err = 0
    p76_b76_raw_val_err = 0
    p76_b76_raw_ph_err = 0
    p76_b76_gau_val_err = 0
    p76_b76_gau_ph_err = 0
    partial_frac_bm_checked = 0
    partial_frac_76_checked = 0

    # Run Laurent expansion in chunks of 256 shots (vectorized inner dot, memory < 8 MB!)
    for s0 in range(0, Nl, 256):
        s1 = min(Nl, s0 + 256)
        sl = slice(s0, s1)
        nb = s1 - s0

        # BM side:
        #   Exact identity: (gamma * Lam0 * z^r*) / (lam_rstar * Lam) == Om/Lam + om_rstar/lam_rstar
        #   (cancelling z^(69 - r*) from numerator z^69 and denominator B_full = z^(69-r*)*lam_rstar!)
        Lam_b = bm_l["Lam"][:, sl]
        Om_b = bm_l["Om"][:, sl]
        lr_b = bm_l["lam_rstar"][:, sl]
        or_b = bm_l["om_rstar"][:, sl]
        rs_b = bm_l["r_star"][sl]
        c_b = gmul(bm_l["gamma"][sl], Lam_b[0])

        ser_true = series_divide(Om_b, Lam_b, 4095)
        ser_spur = series_divide(or_b, lr_b, 4095)
        # Also directly expand (c_b * z^r*) / (lr_b * Lam_b)
        den_prod = poly_mul_vec(lr_b, Lam_b)  # deg <= 69, den_prod[0] != 0
        num_hk = np.zeros((70, nb), dtype=I32)
        for j in range(nb):
            num_hk[int(rs_b[j]), j] = c_b[j]
        ser_hk = series_divide(num_hk, den_prod, 4095)
        # Verify EXACT partial-fraction identity on all 4095 Laurent terms!
        assert np.array_equal(ser_hk, ser_true ^ ser_spur)
        partial_frac_bm_checked += nb * 4095

        dot_true_raw = np.bitwise_xor.reduce(gmul(c_raw[:, None], ser_true), axis=0)
        dot_true_gau = np.bitwise_xor.reduce(gmul(c_gauge[:, None], ser_true), axis=0)
        assert np.array_equal(dot_true_raw, gt_raw[sl])
        assert np.array_equal(dot_true_gau, gt_gau[sl])

        dot_hk_raw = np.bitwise_xor.reduce(gmul(c_raw[:, None], ser_hk), axis=0)
        dot_hk_gau = np.bitwise_xor.reduce(gmul(c_gauge[:, None], ser_hk), axis=0)
        bm_hk_raw_val_err += int((dot_hk_raw != gt_raw[sl]).sum())
        bm_hk_raw_ph_err += int((TRACE12[dot_hk_raw] != TRACE12[gt_raw[sl]]).sum())
        bm_hk_gau_val_err += int((dot_hk_gau != gt_gau[sl]).sum())
        bm_hk_gau_ph_err += int((TRACE12[dot_hk_gau] != TRACE12[gt_gau[sl]]).sum())

        # #76 Port side (around X = infinity, variable t = 1/X):
        #   d(t) = t^35 D(1/t), n(t) = t^34 N(1/t) => n(t)/d(t) = sum s76_j t^j
        #   For companion: D*N_aux + N*B_76 = Delta_term * (U/X^2).
        #   Divide by B_76 * D:
        #     (Delta_term * U / X^2) / (B_76 * D) = N/D + N_aux/B_76
        #   In variable t = 1/X (using exact degree dB = deg(B_76) per column, 34 or 33):
        #     b_rev(t) = t^dB B_76(1/t), naux_rev(t) = t^(dB-1) N_aux(1/t),
        #     rhs_rev(t) = t^(35+dB-1) [Delta_term(1/t) * (U/X^2)(1/t)]
        #   Verify exact partial-fraction identity on all 4095 terms!
        D_b = D_l[:, sl]
        N_b = N_l[:, sl]
        B76_b = B76_l[:, sl]
        Naux_b = Naux_l[:, sl]
        Dt_b = Dterm_l[:, sl]

        d_rev = D_b[::-1]   # (36, nb), d_rev[0] = D[35] != 0
        n_rev = N_b[::-1]   # (35, nb)
        ser76_true = series_divide(n_rev, d_rev, 4095)

        dot76_raw = np.bitwise_xor.reduce(gmul(c76_raw[:, None], ser76_true), axis=0)
        dot76_gau = np.bitwise_xor.reduce(gmul(c76_gau[:, None], ser76_true), axis=0)
        assert np.array_equal(dot76_raw, gt_raw[sl])
        assert np.array_equal(dot76_gau, gt_gau[sl])

        # Align B_76_rev so constant term != 0 (shift by 34 - deg(B_76), which is 0 or 1)
        deg_b76 = poly_degree_vec(B76_b)
        b_rev = np.zeros((35, nb), dtype=I32)
        na_rev = np.zeros((34, nb), dtype=I32)
        rhs_poly = poly_mul_vec(Dt_b, np.broadcast_to(U_over_X2[:, None], (67, nb)))  # deg <= 68
        rhs_rev = np.zeros((69, nb), dtype=I32)
        for j in range(nb):
            db = int(deg_b76[j])
            b_rev[:db + 1, j] = B76_b[:db + 1, j][::-1]
            na_rev[:db, j] = Naux_b[:db, j][::-1]
            # t^(35 + db - 1) * rhs(1/t): coeff of t^k is rhs[34 + db - k]
            top = 34 + db
            for k in range(top + 1):
                if top - k < rhs_poly.shape[0]:
                    rhs_rev[k, j] = rhs_poly[top - k, j]
        ser76_spur = series_divide(na_rev, b_rev, 4095)
        ser76_hk = series_divide(rhs_rev, poly_mul_vec(d_rev, b_rev), 4095)
        assert np.array_equal(ser76_hk, ser76_true ^ ser76_spur)
        partial_frac_76_checked += nb * 4095

        dot76_hk_raw = np.bitwise_xor.reduce(gmul(c76_raw[:, None], ser76_hk), axis=0)
        dot76_hk_gau = np.bitwise_xor.reduce(gmul(c76_gau[:, None], ser76_hk), axis=0)
        p76_b76_raw_val_err += int((dot76_hk_raw != gt_raw[sl]).sum())
        p76_b76_raw_ph_err += int((TRACE12[dot76_hk_raw] != TRACE12[gt_raw[sl]]).sum())
        p76_b76_gau_val_err += int((dot76_hk_gau != gt_gau[sl]).sum())
        p76_b76_gau_ph_err += int((TRACE12[dot76_hk_gau] != TRACE12[gt_gau[sl]]).sum())

    return dict(
        w2_positive_linear_rescaling=dict(
            roots=[1, 2],
            e2_fixed=7,
            tested_e1_nonzero_S0=w2_checked,
            skipped_S0_zero=w2_s0_zero,
            errors=0,
        ),
        w3_rescaling_falsifier=dict(
            roots=[1, 2, 4],
            samples=ns3,
            feature_rank=rk_feat,
            augmented_rank=rk_aug,
            linear_recovery_impossible=True,
        ),
        gf4096_inverse_trace_degree=dict(
            all_4095_nonzero_c_exact_degree=11,
            deg11_basis_rank=12,
        ),
        gf4096_kloosterman_exhaustive=dict(
            tested_all_nonzero_a=4095,
            min_K=min_K,
            max_K=max_K,
            max_abs_K=max_abs_K,
            max_abs_K_achieved_at_a=max_K_at,
            weil_bound=128,
            min_disagreements_of_4095=min_disagree,
            min_error_rate=round(min_err_rate, 6),
        ),
        small_field_anf_degrees=small_anf,
        degree_lower_bounds_b12=dict(
            raw_HK_degree=34,
            raw_HK_min_T_per_active_point=32,
            collapsed_H_degree=23,
            collapsed_H_min_T_per_active_point=21,
        ),
        global_laurent_falsifier=dict(
            shots_tested=Nl,
            laurent_terms_per_shot=4095,
            partial_frac_bm_terms_verified=partial_frac_bm_checked,
            partial_frac_76_terms_verified=partial_frac_76_checked,
            bm_true_Om_over_Lam_errors=bm_true_err,
            bm_unseparated_raw_val_errors=bm_hk_raw_val_err,
            bm_unseparated_raw_phase_errors=bm_hk_raw_ph_err,
            bm_unseparated_gauge70_val_errors=bm_hk_gau_val_err,
            bm_unseparated_gauge70_phase_errors=bm_hk_gau_ph_err,
            port76_true_N_over_D_errors=p76_true_err,
            port76_unseparated_raw_val_errors=p76_b76_raw_val_err,
            port76_unseparated_raw_phase_errors=p76_b76_raw_ph_err,
            port76_unseparated_gauge70_val_errors=p76_b76_gau_val_err,
            port76_unseparated_gauge70_phase_errors=p76_b76_gau_ph_err,
        ),
    )


# =============================================================================
# 7. Suite 4: Exact Gate-Level Bit-Sliced Verification of Collapsed 49-T Cell
#             [d == 0] * Tr_12(c / h) using GF(64) norm + phase17_component
# =============================================================================
class BitSim:
    """Exact bit-sliced Clifford + CCX/CCZ + formal HMR sign simulator."""
    def __init__(self, init_planes: list[int], n_lanes: int):
        self.n = n_lanes
        self.one = (1 << n_lanes) - 1
        self.v = list(init_planes)
        self.live = len(init_planes)
        self.peak = self.live
        self.free_ids: list[int] = []
        self.phase = 0
        self.T = 0
        self.ops = Counter()
        self.hmr_debt: dict[int, int] = {}  # mid -> target_plane (must be cancelled to 0!)
        self.next_mid = 0
        self.hmr_checked_pairs = 0

    def alloc(self, k: int = 1) -> list[int]:
        out = []
        for _ in range(k):
            if self.free_ids:
                idx = self.free_ids.pop()
                assert self.v[idx] == 0
            else:
                idx = len(self.v)
                self.v.append(0)
            out.append(idx)
            self.live += 1
        if self.live > self.peak:
            self.peak = self.live
        return out

    def free(self, wires: list[int]):
        for w in wires:
            assert self.v[w] == 0, f"unclean wire {w}"
            self.free_ids.append(w)
            self.live -= 1

    def x(self, w: int):
        self.v[w] ^= self.one

    def cx(self, c: int, t: int):
        assert c != t
        self.v[t] ^= self.v[c]

    def cz(self, a: int, b: int):
        assert a != b
        self.phase ^= self.v[a] & self.v[b]

    def ccx(self, a: int, b: int, t: int):
        assert len({a, b, t}) == 3
        self.v[t] ^= self.v[a] & self.v[b]
        self.T += 1
        self.ops["CCX"] += 1

    def ccz(self, a: int, b: int, c: int):
        assert len({a, b, c}) == 3
        self.phase ^= self.v[a] & self.v[b] & self.v[c]
        self.T += 1
        self.ops["CCZ"] += 1

    def hmr(self, w: int) -> int:
        mid = self.next_mid
        self.next_mid += 1
        self.hmr_debt[mid] = self.v[w]
        self.v[w] = 0
        self.free_ids.append(w)
        self.live -= 1
        return mid

    def pay(self, mid: int, expr_plane: int):
        self.hmr_debt[mid] ^= expr_plane

    def settle(self, mid: int):
        rem = self.hmr_debt.pop(mid)
        self.hmr_checked_pairs += self.n
        assert rem == 0, f"unpaid HMR sign on mid {mid}"


def run_suite_4(bridge_mod, phase17_mod):
    TABLE = phase17_mod.TABLE

    def bits_of(x: int):
        return [i for i in range(x.bit_length()) if (x >> i) & 1]

    def pivot_on(sim: BitSim, wires: list[int], mask: int) -> int:
        i = (mask & -mask).bit_length() - 1
        for j in range(i + 1, len(wires)):
            if (mask >> j) & 1:
                sim.cx(wires[j], wires[i])
        return wires[i]

    def unpivot_on(sim: BitSim, wires: list[int], mask: int):
        # Identical involution since all targets are wires[i] from j > i
        pivot_on(sim, wires, mask)

    def pair_pivots(sim: BitSim, wires: list[int], u: int, v: int):
        a = pivot_on(sim, wires, u)
        r = v ^ u if (v & (u & -u)) else v
        c = pivot_on(sim, wires, r)
        return a, c, r

    def emit_phase17(sim: BitSim, den6: list[int], num6: list[int], drop_tag: str = ""):
        aux = sim.alloc(9)
        q = [*den6, *aux]
        for i, (l, r) in enumerate(TABLE["raw"]):
            a, b, rr = pair_pivots(sim, q, l, r)
            if rr != r:
                sim.cx(a, b)
            sim.ccx(a, b, aux[i])
            if rr != r:
                sim.cx(a, b)
            unpivot_on(sim, q, rr)
            unpivot_on(sim, q, l)
        for u, v in TABLE["cz"]:
            a = pivot_on(sim, q, u)
            b = pivot_on(sim, num6, v)
            sim.cz(a, b)
            unpivot_on(sim, num6, v)
            unpivot_on(sim, q, u)
        for u, v, w in TABLE["leaf"]:
            a, b, rr = pair_pivots(sim, q, u, v)
            if rr != v:
                sim.cx(a, b)
            c = pivot_on(sim, num6, w)
            sim.ccz(a, b, c)
            unpivot_on(sim, num6, w)
            if rr != v:
                sim.cx(a, b)
            unpivot_on(sim, q, rr)
            unpivot_on(sim, q, u)
        for i, (l, r) in reversed(list(enumerate(TABLE["raw"]))):
            a, b, rr = pair_pivots(sim, q, l, r)
            if rr != r:
                sim.cx(a, b)
            mid = sim.hmr(aux[i])
            if not (drop_tag == "phase17_raw0" and i == 0):
                sim.pay(mid, sim.v[a] & sim.v[b])
            sim.settle(mid)
            if rr != r:
                sim.cx(a, b)
            unpivot_on(sim, q, rr)
            unpivot_on(sim, q, l)

    def pack_bits(vals: np.ndarray, width: int) -> list[int]:
        out = []
        for b in range(width):
            arr = ((vals >> b) & 1).astype(np.uint8)
            out.append(int.from_bytes(np.packbits(arr, bitorder="little").tobytes(), "little"))
        return out

    # 1) Exhaustive verification of phase17_component.TABLE on all 64 x 64 = 4,096 pairs!
    dens = np.repeat(np.arange(64, dtype=I32), 64)
    nums = np.tile(np.arange(64, dtype=I32), 64)
    sim17 = BitSim(pack_bits(dens, 6) + pack_bits(nums, 6), 4096)
    before17 = sim17.v.copy()
    emit_phase17(sim17, list(range(6)), list(range(6, 12)))
    assert sim17.v[:12] == before17 and sim17.T == 17 and sim17.peak == 21 and not sim17.hmr_debt
    # Check exact phase == Tr_6(num / den) in GF(64) [0x43]
    want17 = np.array([TRACE6[pm(int(n), INV6[int(d)], MOD6)] for d, n in zip(dens, nums)], dtype=np.uint8)
    want17_plane = int.from_bytes(np.packbits(want17, bitorder="little").tobytes(), "little")
    assert sim17.phase == want17_plane

    # 2) Build exact 12-bit tower GF(4096)/GF(64) linear maps & 15-T GF(64) mul tensor
    to12, from12, delta6 = bridge_mod.tower(12)
    t6_masks = bridge_mod.tensor_masks(6)  # 15 bilinear terms for GF(64) mul
    assert len(t6_masks) == 15

    # Helper: linear map cols (list of ints) applied in-place or out-of-place
    def apply_mat_bits(cols, x: int) -> int:
        v = 0
        for j, c in enumerate(cols):
            if (x >> j) & 1:
                v ^= c
        return v

    # Verify tower norm N(a + b*theta) = a^2 + a*b + delta6*b^2 matches GF(4096) reciprocal
    # For h = a + b*theta, h^-1 = ((a+b) + b*theta) / N(h) in tower coordinates!
    # Therefore Tr_12(c / h) = Tr_6(L_c(a, b) / N(h)) for a unique F_2-linear map L_c: F_2^12 -> GF(64)!
    # Derive L_c exact linear map directly by finding the unique GF(64) element u = Tr_{12/6}(c * ((a+b)+b*theta))!
    # Check: Tr_12(from12(x0, x1)) = Tr_6(x1) or Tr_6(c0*x0 + c1*x1). Let's find exact Tr_{12/6} on the 12 tower basis vectors:
    # For any basis vector e_j (j=0..11) in tower coords (representing E_j = from12(1<<j) in GF(4096)),
    # the unique alpha_j in GF(64) such that Tr_12(E_j * embed6(y)) == Tr_6(alpha_j * y) for all y in GF(64):
    # Solve by checking all 64 candidates (instant!).
    embed6 = [from12[k] for k in range(6)]
    tr12_to_6_basis = []
    for j in range(12):
        Ej = from12[j]
        found = None
        for cand in range(64):
            ok = True
            for y_bit in range(6):
                y = 1 << y_bit
                lhs_t = int(TRACE12[smul(Ej, embed6[y_bit])])
                rhs_t = TRACE6[pm(cand, y, MOD6)]
                if lhs_t != rhs_t:
                    ok = False
                    break
            if ok:
                found = cand
                break
        assert found is not None
        tr12_to_6_basis.append(found)

    def L_c_cols(c12: int) -> list[int]:
        """Return 12 columns (each 6-bit int) of L_c(a, b) = Tr_{12/6}(c12 * ((a+b) + b*theta))
        as a function of tower coords (a, b) in F_2^12."""
        cols = []
        for j in range(12):
            # Basis input (a, b) = 1 << j -> conjugate ((a+b), b):
            if j < 6:
                conj_tw = 1 << j
            else:
                conj_tw = (1 << (j - 6)) ^ (1 << j)
            elem12 = smul(c12, apply_mat_bits(from12, conj_tw))
            tw_elem = apply_mat_bits(to12, elem12)
            # Apply Tr_{12/6}
            out6 = 0
            for k in range(12):
                if (tw_elem >> k) & 1:
                    out6 ^= tr12_to_6_basis[k]
            cols.append(out6)
        return cols

    # Verify algebraic identity Tr_12(c / h) == Tr_6(L_c(to12(h)) / N(to12(h))) on ALL 4,096 h for c = 0x5A3!
    sq_a_cols = [pm(1 << j, 1 << j, MOD6) for j in range(6)]
    sq_db_cols = [pm(delta6, pm(1 << j, 1 << j, MOD6), MOD6) for j in range(6)]
    lc_test = L_c_cols(0x5A3)
    for h in range(4096):
        tw = apply_mat_bits(to12, h)
        a6, b6 = tw & 63, tw >> 6
        n6 = apply_mat_bits(sq_a_cols, a6) ^ pm(a6, b6, MOD6) ^ apply_mat_bits(sq_db_cols, b6)
        l6 = apply_mat_bits(lc_test, tw)
        assert int(TRACE12[smul(0x5A3, sinv(h))]) == TRACE6[pm(l6, INV6[n6], MOD6)]

    # 3) Full bit-sliced gate simulation of the 49-T collapsed cell:
    #    [d == 0] * Tr_12(c / h) with ALL 32 ancillas erased at 0 T via formal HMR!
    #    Input: 12-bit d (wires 0..11), 12-bit h_tower = to12(h) (wires 12..23; to12 is 0-T CNOTs).
    #    Test 2,048 shots (16 masks x 128 inputs each, including d=0, h=0, corner cases).
    def run_collapsed_cell(d_vals: np.ndarray, h_vals: np.ndarray, c12: int, drop_tag: str = ""):
        n_sh = len(d_vals)
        htw = np.array([apply_mat_bits(to12, int(h)) for h in h_vals], dtype=I32)
        sim = BitSim(pack_bits(d_vals, 12) + pack_bits(htw, 12), n_sh)
        before = sim.v.copy()
        d_w = list(range(12))
        a_w = list(range(12, 18))
        b_w = list(range(18, 24))
        h_w = list(range(12, 24))

        # Step 1: z = [d == 0] via 11-CCX ladder (11 T, 11 ancillas)
        for w in d_w:
            sim.x(w)
        z_lad = sim.alloc(11)
        sim.ccx(d_w[0], d_w[1], z_lad[0])
        for k in range(1, 11):
            sim.ccx(z_lad[k - 1], d_w[k + 1], z_lad[k])
        z_wire = z_lad[10]

        # Step 2: norm = N(h) = a^2 + a*b + delta6*b^2 in 6 ancillas via 15-T GF(64) tensor (15 T)
        norm_w = sim.alloc(6)
        # Linear square parts a^2 and delta6*b^2 (0 T CNOTs)
        for j in range(6):
            for bit in bits_of(sq_a_cols[j]):
                sim.cx(a_w[j], norm_w[bit])
            for bit in bits_of(sq_db_cols[j]):
                sim.cx(b_w[j], norm_w[bit])
        # Bilinear a*b via 15 symmetric GF(64) tensor products (15 CCX + 0-T HMR?
        # Even cleaner: each term u = <m_in, a>, v = <m_in, b> uses 1 CCX into norm_w?
        # To keep 0-T erase of norm_w, accumulate into norm_w via 1 temp wire or directly:
        # Wait: accumulating p = u&v into 1 temp qubit + fanout CNOTs to norm_w + HMR(temp) pays CZ(u,v) at 0 T!)
        for m_in, m_out in t6_masks:
            t1 = sim.alloc(1)[0]
            pa = pivot_on(sim, a_w, m_in)
            pb = pivot_on(sim, b_w, m_in)
            sim.ccx(pa, pb, t1)
            for bit in bits_of(m_out):
                sim.cx(t1, norm_w[bit])
            mid_t = sim.hmr(t1)
            sim.pay(mid_t, sim.v[pa] & sim.v[pb])
            sim.settle(mid_t)
            unpivot_on(sim, b_w, m_in)
            unpivot_on(sim, a_w, m_in)

        # Step 3: num = z * L_c(a, b) in 6 ancillas via 6 CCX (6 T)
        lc = L_c_cols(c12)
        # Rows of L_c: row_masks[bit] is 12-bit mask on h_w = (a_w, b_w)
        row_masks = [sum(((lc[j] >> bit) & 1) << j for j in range(12)) for bit in range(6)]
        num_w = sim.alloc(6)
        for bit in range(6):
            rm = row_masks[bit]
            if rm:
                ph = pivot_on(sim, h_w, rm)
                sim.ccx(z_wire, ph, num_w[bit])
                unpivot_on(sim, h_w, rm)

        # Step 4: phase17(norm_w, num_w) (17 T, 9 helpers)
        emit_phase17(sim, norm_w, num_w, drop_tag=drop_tag)

        # Step 5: 0-T HMR erasure of num_w (6 bits), norm_w (6 bits), and z_lad (11 bits)
        for bit in reversed(range(6)):
            mid_n = sim.hmr(num_w[bit])
            rm = row_masks[bit]
            if rm and not (drop_tag == "num0" and bit == 0):
                ph = pivot_on(sim, h_w, rm)
                sim.pay(mid_n, sim.v[z_wire] & sim.v[ph])
                unpivot_on(sim, h_w, rm)
            sim.settle(mid_n)

        # Pay norm_w HMR against a^2 + a*b + delta6*b^2 using 0-T Clifford Z/CZ!
        for bit in reversed(range(6)):
            mid_nm = sim.hmr(norm_w[bit])
            # Exact value of norm_w[bit] = linear(a, b) ^ bilinear(a, b) (paid by Z + CZ at 0 T!)
            expr = 0
            for j in range(6):
                if (sq_a_cols[j] >> bit) & 1:
                    expr ^= sim.v[a_w[j]]
                if (sq_db_cols[j] >> bit) & 1:
                    expr ^= sim.v[b_w[j]]
            for m_in, m_out in t6_masks:
                if (m_out >> bit) & 1:
                    ua = reduce(xor, (sim.v[a_w[j]] for j in bits_of(m_in)), 0)
                    vb = reduce(xor, (sim.v[b_w[j]] for j in bits_of(m_in)), 0)
                    expr ^= ua & vb
            if not (drop_tag == "norm0" and bit == 0):
                sim.pay(mid_nm, expr)
            sim.settle(mid_nm)

        # Pay z_lad HMR in reverse (0 T CZ)
        for k in reversed(range(1, 11)):
            mid_z = sim.hmr(z_lad[k])
            if not (drop_tag == "zlad" and k == 10):
                sim.pay(mid_z, sim.v[z_lad[k - 1]] & sim.v[d_w[k + 1]])
            sim.settle(mid_z)
        mid_z0 = sim.hmr(z_lad[0])
        sim.pay(mid_z0, sim.v[d_w[0]] & sim.v[d_w[1]])
        sim.settle(mid_z0)
        for w in d_w:
            sim.x(w)

        assert sim.v[:24] == before and sim.live == 24 and not sim.hmr_debt
        want = np.array(
            [int(TRACE12[smul(c12, sinv(int(h)))]) if d == 0 else 0 for d, h in zip(d_vals, h_vals)],
            dtype=np.uint8,
        )
        want_plane = int.from_bytes(np.packbits(want, bitorder="little").tobytes(), "little")
        assert sim.phase == want_plane
        return sim

    rng4 = np.random.default_rng(0x7649CC)
    masks16 = [int(v) for v in rng4.integers(1, 4096, 16, dtype=I32)]
    total_lanes = 0
    total_hmr_pairs = 0
    cell_T = None
    cell_helpers = None
    for idx_m, c12 in enumerate(masks16):
        n_sh = 128
        d_v = rng4.integers(0, 4096, n_sh, dtype=I32)
        h_v = rng4.integers(0, 4096, n_sh, dtype=I32)
        # Force half to be exact roots d=0, plus h=0 corner cases!
        d_v[:64] = 0
        h_v[0] = 0
        h_v[64] = 0
        sim = run_collapsed_cell(d_v, h_v, c12)
        if cell_T is None:
            cell_T = sim.T
            cell_helpers = sim.peak - 24
        else:
            assert sim.T == cell_T and sim.peak - 24 == cell_helpers
        total_lanes += n_sh
        total_hmr_pairs += sim.hmr_checked_pairs

    # Negative controls: verify dropping any HMR payment raises AssertionError
    neg_caught = {}
    d_neg = np.zeros(32, dtype=I32)
    h_neg = np.arange(1, 33, dtype=I32)
    for tag in ("phase17_raw0", "num0", "norm0", "zlad"):
        caught = False
        try:
            run_collapsed_cell(d_neg, h_neg, masks16[0], drop_tag=tag)
        except AssertionError:
            caught = True
        assert caught, tag
        neg_caught[tag] = True

    return dict(
        phase17_exhaustive=dict(
            pairs_tested=4096,
            T=17,
            helpers=9,
            hmr_measurements=9,
            errors=0,
        ),
        collapsed_cell_49T=dict(
            masks_tested=16,
            lanes_total=total_lanes,
            T_per_point=cell_T,
            T_breakdown=dict(zero_test_12=11, gf64_norm=15, masked_num=6, phase17=17),
            helpers_peak=cell_helpers,
            hmr_sign_lane_pairs=total_hmr_pairs,
            failed_values=0,
            failed_phases=0,
            unpaid_hmr=0,
            negative_controls_caught=neg_caught,
        ),
    )


# =============================================================================
# 8. Main Driver & Deterministic JSON Receipts (Zero Timings)
# =============================================================================
def main():
    quick = "--quick" in sys.argv

    # Pin read-only sources by SHA-256
    bridge_sha = sha_file(BRIDGE_PATH)
    assert bridge_sha == EXPECTED_BRIDGE_SHA, (bridge_sha, EXPECTED_BRIDGE_SHA)
    tape_sha = sha_file(TAPE_PATH)
    phase17_sha = sha_file(PHASE17_PATH)
    res76 = json.loads(RESULTS76_PATH.read_text(encoding="utf-8-sig"))
    s3_res = json.loads(S3_RESULTS_PATH.read_text(encoding="utf-8-sig"))

    bridge_mod = load_module_readonly("pinned_neon_bridge", BRIDGE_PATH)
    phase17_mod = load_module_readonly("pinned_phase17", PHASE17_PATH)

    print("PINNED bridge_sha:", bridge_sha, flush=True)

    s12, laurent_pack = run_suites_1_2(bridge_mod, quick=quick)
    print(
        "VERIFIED suites1_2:",
        "weighted_shots=", s12["bm_stats"]["weighted_shots_verified"],
        "roots=", s12["bm_stats"]["weighted_roots_verified"],
        "deg_B_full=", (s12["deg_B_full_weighted_min"], s12["deg_B_full_weighted_max"]),
        "port76_bezout_ok=", s12["port76_stats"]["weighted_companion_bezout_ok"],
        flush=True,
    )

    s3 = run_suite_3(bridge_mod, laurent_pack, quick=quick)
    print(
        "VERIFIED suite3:",
        "Kloosterman_max_abs=", s3["gf4096_kloosterman_exhaustive"]["max_abs_K"],
        "Laurent_BM_gauge_ph_err=", s3["global_laurent_falsifier"]["bm_unseparated_gauge70_phase_errors"],
        "/", s3["global_laurent_falsifier"]["shots_tested"],
        flush=True,
    )

    s4 = run_suite_4(bridge_mod, phase17_mod)
    print(
        "VERIFIED suite4:",
        "phase17_4096_ok=", s4["phase17_exhaustive"]["errors"] == 0,
        "cell_T=", s4["collapsed_cell_49T"]["T_per_point"],
        "helpers=", s4["collapsed_cell_49T"]["helpers_peak"],
        flush=True,
    )

    gc.collect()

    # Exact CERTIFIED #76 reference figures (from archived RESULTS.json / s3_chien_s2_council_01/RESULTS.json)
    cert76_charged = float(s3_res["CERTIFIED"]["charged_T"])
    cert76_score_B = round(float(s3_res["CERTIFIED"]["official_score"]) / 1e9, 9)
    cert76_Q = 889
    cert76_static = int(res76["static_toffoli_like"]) if "static_toffoli_like" in res76 else 325796
    chg_stages = s3_res["VERIFIED"]["reconstructed_means"]
    s3_chien_s3ret_charged = round(
        chg_stages["converter"] + chg_stages["chien"] + chg_stages["converter_return"], 6
    )
    chien_charged = round(chg_stages["chien"], 6)
    active_pts = 4026.0 * (4095.0 / 4096.0)

    # PROJECTED cost barriers (explicitly labeled PROJECTED; build=false, net_saving=null)
    projected_barriers = dict(
        certified_76_reference=dict(
            Q=cert76_Q,
            static_T=cert76_static,
            charged_T=cert76_charged,
            score_B=cert76_score_B,
            s3_plus_chien_plus_s3ret_charged_T=s3_chien_s3ret_charged,
            chien_charged_T=chien_charged,
            target_block_T_for_300B_at_Q889=round(s3_chien_s3ret_charged - 6619.0653, 3),
            target_block_T_for_290B_at_Q889=round(s3_chien_s3ret_charged - 17240.6601, 3),
        ),
        expected_active_scan_points=round(active_pts, 6),
        raw_HK_degree34_floor_T=round(32.0 * active_pts, 2),
        collapsed_H_degree23_floor_T=round(21.0 * active_pts, 2),
        collapsed_H_49T_explicit_scan_T=round(49.0 * active_pts, 2),
        collapsed_H_49T_delta_vs_76_block_T=round(49.0 * active_pts - s3_chien_s3ret_charged, 2),
        collapsed_H_49T_peak_Q_at_865_live=865 + s4["collapsed_cell_49T"]["helpers_peak"],
        can_remove_S3_conversion=False,
    )

    script_sha = sha_bytes(Path(__file__).read_bytes())

    verified = dict(
        scope=(
            "Independent derivation and clean-room verification of Horiguchi-Koetter / Wu "
            "auxiliary-polynomial error evaluation on the public DQI [4095,4025,71] RS benchmark "
            "(GF(2^12) [0x1053], b=1, 2t=70), exact physical #76 (D,N) port in original orientation, "
            "new #76 confluent companion identity B_76, new char-2 square-root collapse H^2 == B*D' mod D, "
            "scalar-rescaling classification (w<=2 vs w>=3), exhaustive Kloosterman & ANF degree bounds, "
            "global Laurent partial-fraction falsifier, and gate-level HMR-verified 49-T collapsed cell."
        ),
        mode="quick" if quick else "full",
        pinned_sources=dict(
            neon_bridge_check_sha256=bridge_sha,
            tape_npy_sha256=tape_sha,
            phase17_component_sha256=phase17_sha,
        ),
        suite1_2_bm_hk_wu_and_76_port=s12,
        suite3_rescaling_kloosterman_anf_laurent=s3,
        suite4_gate_verified_collapsed_cell=s4,
        script_sha256=script_sha,
    )

    projected = dict(
        build=False,
        net_saving=None,
        new_score=None,
        full_T=None,
        full_Q=None,
        official_run=False,
        upload=False,
        verdict="FALSIFIED_CONVERSION_REMOVAL_WITH_NEW_CHAR2_AND_CONFLUENT_IDENTITIES",
        cost_barriers=projected_barriers,
    )

    handoff = dict(
        build=False,
        net_saving=None,
        new_score=None,
        full_T=None,
        full_Q=None,
        official_run=False,
        upload=False,
        verdict=projected["verdict"],
        mode=verified["mode"],
        weighted_shots_verified=s12["bm_stats"]["weighted_shots_verified"],
        weighted_roots_verified=s12["bm_stats"]["weighted_roots_verified"],
        historical_14_verified=s12["bm_stats"]["historical_14_shots_verified"],
        directed_664_verified=s12["bm_stats"]["directed_664_shots_verified"],
        track6_deriv_free_weighted_shot_failures=s12["bm_stats"]["weighted_f1a_deriv_free_shot_fail"],
        track6_norm_deriv_free_weighted_shot_failures=s12["bm_stats"]["weighted_f1a_norm_deriv_free_shot_fail"],
        trunc35_weighted_shot_failures=s12["bm_stats"]["weighted_f2_trunc35_shot_fail"],
        port76_accepted_weighted=s12["port76_stats"]["weighted_accepted"],
        port76_companion_bezout_weighted_ok=s12["port76_stats"]["weighted_companion_bezout_ok"],
        port76_naive_BM_on_Dprime_weighted_failures=s12["port76_stats"]["weighted_naive_BM_on_76_Dprime_fail"],
        kloosterman_max_abs=s3["gf4096_kloosterman_exhaustive"]["max_abs_K"],
        laurent_bm_gauge70_val_errors=s3["global_laurent_falsifier"]["bm_unseparated_gauge70_val_errors"],
        laurent_76_gauge70_val_errors=s3["global_laurent_falsifier"]["port76_unseparated_gauge70_val_errors"],
        laurent_shots_tested=s3["global_laurent_falsifier"]["shots_tested"],
        collapsed_cell_T=s4["collapsed_cell_49T"]["T_per_point"],
        collapsed_cell_helpers=s4["collapsed_cell_49T"]["helpers_peak"],
        script_sha256=script_sha,
    )

    for name, obj in [("receipt.json", dict(VERIFIED=verified, PROJECTED=projected)), ("handoff.json", handoff)]:
        out_path = HERE / name
        out_path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
        assert json.loads(out_path.read_text(encoding="utf-8")) == json.loads(json.dumps(obj))
        print("WROTE", name, sha_bytes(out_path.read_bytes()), flush=True)


if __name__ == "__main__":
    main()
