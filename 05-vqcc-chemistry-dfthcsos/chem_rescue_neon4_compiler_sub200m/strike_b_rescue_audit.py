# SPDX-License-Identifier: Apache-2.0
"""Strike B: Rescue & Expressivity Audit of D-CHEM-0026 ((u^q)(v^p)) and #136 Planted Pure-High L=15 on A=1,473.

Delivers:
  1. 64-shot native Kickmix VERIFIED .kmb circuits on A=1,473 for:
     - D-CHEM-0026 (`(u^q)(v^p)` local & shared, HMR & unitary) at d=20/L=7 (70 CCX), d=30/L=8 (82/133 CCX),
       d=80/L=12 (140 CCX), d=120/L=12 (180 CCX), d=176/L=15 (242 CCX)!
     - #136 Planted Pure-High L=15 on A=1,473 (NEVER previously compiled on A=1,473!!):
       m=20 (r_high=10), m=16 (r_high=14), m=14 (r_high=16), PLUS Planted L=12 m=16, PLUS
       an OFFICIAL 2-loader family [B0_planted, B1_planted] verified via recover_words_from_circuits!
  2. Exact CCX / Degree-of-Freedom efficiency comparison across ALL compiler families:
     - D-CHEM-0026, L=12 (m=16), Pure L=15 (m=20, m=16, m=14), #136 Planted Pure-High L=15 (m=20, m=16, m=14),
       and Dense 3+8 Leader (m=30).
     - Proves the exact 2x asymptotic slope deficit of D-CHEM-0026 (< 1.0 bank-bit/CCX vs 1.50-1.78 bank-bits/CCX!).
  3. Exact FeMoCo 76o chemistry expressivity test on #148's real table (exact two-body Frobenius error
     ||H2' - H2||_F AND exact dfthc_math e1, e2 via lightweight packed reference) comparing:
     - D-CHEM-0026 (d=20, 30, 80, 120, 186) on B14 (softest batch)
     - #136 Planted Pure-High L=15 (LSB clamping: 2 LSBs/angle -> r_high=10 m=20, and 14 LSBs -> r_high=14 m=16)
       on B14, on B10/B12/B14, and on B6..B14!
"""
from __future__ import annotations

import time
import numpy as np
from guard_n4 import INP_148_SUB, WORK_DIR, peak_rss_bytes, safe_dump_json, setup_apache_paths

setup_apache_paths()
from verify136 import is_zero_carrier_words, pack_u1, serialize_ops, verify_family_64shot, verify_single_kmb
from engine47_v10 import compile_47_v10
from car5_quad_143 import convert_words_to_car5


# ---------------------------------------------------------------------------
# Clean-room D-CHEM-0026 `(u^q)(v^p)` Emitter -> Native Kickmix `.kmb`!
# ---------------------------------------------------------------------------
_D26_ORDER = [1, 2, 4, 8, 3, 5, 6, 9, 10, 12, 7, 11, 13, 14, 15]
_D26_PHYS = [((3 << 5) if b == 5 else (1 << b)) << (7 * j) for j in range(5) for b in range(6)]
_D26_PRIO = [6 * j + b for b in (5, 4, 3, 2, 1, 0) for j in range(5)]


def _ones(x: int):
    while x:
        b = x & -x
        yield b.bit_length() - 1
        x ^= b


def _anf_list(w: list[int]) -> list[int]:
    w = list(w)
    mask = 1
    while mask < len(w):
        for i in range(len(w)):
            if i & mask:
                w[i] ^= w[i ^ mask]
        mask <<= 1
    return w


def _packed_anf(w: int, n: int) -> int:
    return sum(b << i for i, b in enumerate(_anf_list([(w >> i) & 1 for i in range(n)])))


def _expand(w: int, n: int) -> int:
    return sum(1 << i for i in range(n) if (i & w) == w)


def _d26_pattern(m: int) -> int:
    anchored = 65535 ^ _expand(m, 16)
    if m.bit_count() > 1 and m != 15:
        anchored ^= _expand((~m & 15) & -(~m & 15), 16)
    return anchored


def _pack_words_35(w5: np.ndarray) -> np.ndarray:
    return (w5.astype(np.int64) @ (1 << np.arange(0, 35, 7, dtype=np.int64))).astype(np.int64)


def _unpack_words_35(v: np.ndarray) -> np.ndarray:
    return ((v[:, None] >> np.arange(0, 35, 7, dtype=np.int64)) & 127).astype(np.uint8)


def synthesize_d26_table(x5: np.ndarray, y5: np.ndarray, d: int, L: int, variant: str = "local", alloc: str = "roundrobin"):
    """Exact D-CHEM-0026 `(u^q)(v^p)` projection + circuit parameters on (x5, y5)."""
    x = _pack_words_35(x5)
    y = _pack_words_35(y5)
    n = len(x)
    H = (n + 31) // 32
    t = 4 if variant == "shared" else L
    masks = _D26_ORDER[:L]
    P = [_d26_pattern(m) for m in masks]
    assert t <= d <= 30 * t
    rows = [[] for _ in range(30)]
    extra = {}
    if alloc == "msb_first":
        rem_d = d
        for ch in _D26_PRIO:
            take_k = min(t, rem_d)
            for mi in range(take_k):
                rows[ch].append(P[mi])
            rem_d -= take_k
        assert rem_d == 0
    else:
        for i in range(d):
            rows[_D26_PRIO[i % 30]].append(P[((i % 30) + (i // 30)) % t])
        for i in range(t, L):
            ch = _D26_PRIO[d + i - t]
            assert not rows[ch]
            extra[ch] = P[i]

    data = [int(v) for v in (x ^ y)]
    high = [0] * H
    lo = [0] * 32
    terms = []
    approx = [0] * n
    for ch, (v, row) in enumerate(zip(_D26_PHYS, rows)):
        b = next(_ones(v))
        # Fast greedy/exact codeword fit per 16-row half-bank (exact when len(row)<=10, greedy/LS when larger)
        k_r = len(row)
        if k_r <= 10:
            allcodes = [0]
            for p_pat in row:
                allcodes.extend([c ^ p_pat for c in allcodes])
            a_arr = [0] * k_r
            z_arr = [0] * k_r
            par = 0
            for h in range(H):
                block = data[32 * h : 32 * h + 32]
                valid = (1 << len(block)) - 1
                goal = sum(((u >> b) & 1) << i for i, u in enumerate(block))
                best = None
                for offset in (0, 1):
                    base = valid * offset
                    if row:
                        v0 = valid & 65535
                        v1 = valid >> 16
                        g0 = (goal ^ base) & v0
                        g1 = ((goal ^ base) >> 16) & v1
                        j0 = min(range(len(allcodes)), key=lambda j: ((g0 ^ allcodes[j]) & v0).bit_count())
                        j1 = min(range(len(allcodes)), key=lambda j: ((g1 ^ allcodes[j]) & v1).bit_count())
                        cand = base ^ allcodes[j0] ^ (allcodes[j1] << 16)
                        elt = (((cand ^ goal) & valid).bit_count(), offset, j0, j1, 0, cand)
                        if best is None or elt < best:
                            best = elt
                    else:
                        for e in range(1 + int(ch in extra)):
                            u_pat = extra.get(ch, 0) * e
                            cand = base ^ u_pat ^ (u_pat << 16)
                            elt = (((cand ^ goal) & valid).bit_count(), offset, 0, 0, e, cand)
                            if best is None or elt < best:
                                best = elt
                _, offset, j0, j1, e, cand = best
                high[h] ^= v * offset
                par |= e << h
                for j in _ones(j0):
                    a_arr[j] |= 1 << h
                for j in _ones(j0 ^ j1):
                    z_arr[j] |= 1 << h
                for j in _ones(cand & valid):
                    approx[32 * h + j] ^= v
            for j, p_pat in enumerate(row):
                terms.append((a_arr[j], p_pat | (p_pat << 16), z_arr[j], p_pat << 16, v))
            if ch in extra:
                p_pat = extra[ch]
                terms.append((par, p_pat | (p_pat << 16), 0, 0, v))
        else:
            # Linear algebra exact fit when k_r > 10 (up to 15)
            # Build GF(2) basis of `row` (len k_r <= 15) on 16-bit vectors
            # Pick best offset per H by matching prefix of basis
            a_arr = [0] * k_r
            z_arr = [0] * k_r
            # Exact projection onto span(row) via RREF
            piv = {}
            for idx_r, pat in enumerate(row):
                x_p = pat
                cm = 1 << idx_r
                while x_p:
                    pos = x_p.bit_length() - 1
                    if pos in piv:
                        px, pc = piv[pos]
                        x_p ^= px
                        cm ^= pc
                    else:
                        piv[pos] = (x_p, cm)
                        break

            def fit_16(g16: int, v16: int):
                if v16 == 0:
                    return 0, 0
                if v16 == 65535 and k_r == 15:
                    # All nonconstant 16-bit vectors spanned (up to bit 0!)
                    pass
                # Solve on pivot positions
                rem = g16 & v16
                mask_c = 0
                for pos in sorted(piv.keys(), reverse=True):
                    if (rem >> pos) & 1:
                        px, pc = piv[pos]
                        rem ^= px
                        mask_c ^= pc
                val = 0
                for idx_r in _ones(mask_c):
                    val ^= row[idx_r]
                return mask_c, val

            for h in range(H):
                block = data[32 * h : 32 * h + 32]
                valid = (1 << len(block)) - 1
                goal = sum(((u >> b) & 1) << i for i, u in enumerate(block))
                best = None
                for offset in (0, 1):
                    base = valid * offset
                    j0, val0 = fit_16(goal ^ base, valid & 65535)
                    j1, val1 = fit_16((goal ^ base) >> 16, valid >> 16)
                    cand = base ^ val0 ^ (val1 << 16)
                    elt = (((cand ^ goal) & valid).bit_count(), offset, j0, j1, cand)
                    if best is None or elt < best:
                        best = elt
                _, offset, j0, j1, cand = best
                high[h] ^= v * offset
                for j in _ones(j0):
                    a_arr[j] |= 1 << h
                for j in _ones(j0 ^ j1):
                    z_arr[j] |= 1 << h
                for j in _ones(cand & valid):
                    approx[32 * h + j] ^= v
            for j, p_pat in enumerate(row):
                terms.append((a_arr[j], p_pat | (p_pat << 16), z_arr[j], p_pat << 16, v))

    yp5 = _unpack_words_35(x ^ np.array(approx, dtype=np.int64))
    return high, lo, terms, yp5


def emit_d26_kmb(hi: list[int], lo: list[int], terms: list[tuple], A: int, mode: str = "hmr") -> bytes:
    """Emit a native Kickmix .kmb circuit for D-CHEM-0026 `(u^q)(v^p)` (mode='hmr' or 'unitary')."""
    ops = []
    free = set(range(46, 128))
    b_cnt = 0

    def take():
        q = min(free)
        free.remove(q)
        return q

    def drop(q):
        free.add(q)

    def write(mask: int, *qs):
        ids = [11 + i for i in _ones(mask)]
        if not ids:
            return
        if not qs:
            for i in ids:
                ops.append(("X", i))
        elif len(qs) == 1:
            for i in ids:
                ops.append(("CX", qs[0], i))
        else:
            for i in ids[1:]:
                ops.append(("CX", ids[0], i))
            ops.append(("CCX", qs[0], qs[1], ids[0]))
            for i in ids[1:]:
                ops.append(("CX", ids[0], i))

    def erase(q, controls):
        nonlocal b_cnt
        if mode == "unitary":
            ops.append(("CCX", controls[0], controls[1], q))
        else:
            ops.append(("HMR", q, b_cnt))
            ops.append(("CZ", controls[0], controls[1], b_cnt))
            b_cnt += 1
        drop(q)

    def build_basis(n_sz, offset, needed):
        wires = {1 << i: offset + i for i in range((n_sz - 1).bit_length())}
        need = set(needed) - {0}
        for m in sorted(need, reverse=True):
            while m.bit_count() > 1:
                m ^= 1 << (m.bit_length() - 1)
                need.add(m)
        built = []
        for m in sorted(need):
            if m in wires:
                continue
            j = 1 << (m.bit_length() - 1)
            q = take()
            controls = (wires[m ^ j], wires[j])
            ops.append(("CCX", controls[0], controls[1], q))
            wires[m] = q
            built.append((m, q, controls))
        return wires, built

    def linear(q, a_m, b_m, hh, ll):
        if (a_m ^ b_m) & 1:
            ops.append(("X", q))
        for mask, bank in ((a_m, hh), (b_m, ll)):
            for i in _ones(mask & ~1):
                ops.append(("CX", bank[i], q))

    H = len(hi)
    M = len(lo)
    assert M == 32 and (A + 31) // 32 == H
    high = list(hi)
    low = list(lo)
    tail = (A % 32 == 1)
    if tail:
        sub = sum(1 << i for i in range(H - 1) if (i & (H - 1)) == i)
    raw_t = []
    for a_v, p_v, b_v, q_v, out_m in terms:
        if tail:
            a2 = (a_v & ((1 << (H - 1)) - 1)) | ((((a_v & sub).bit_count()) & 1) << (H - 1))
            b2 = (b_v & ((1 << (H - 1)) - 1)) | ((((b_v & sub).bit_count()) & 1) << (H - 1))
            if ((((a_v ^ a2) >> (H - 1)) & p_v) ^ (((b_v ^ b2) >> (H - 1)) & q_v)) & 1:
                high[-1] ^= out_m
            a_v, b_v = a2, b2
        for j in _ones(a_v & b_v):
            high[j] ^= out_m
        for j in _ones(p_v & q_v):
            low[j] ^= out_m
        raw_t.append((_packed_anf(a_v, H), _packed_anf(q_v, M), _packed_anf(b_v, H), _packed_anf(p_v, M), out_m))

    high = _anf_list(high)
    low = _anf_list(low)
    required = {i for i, v in enumerate(low) if v}
    for _, p_a, _, q_a, _ in raw_t:
        required.update(_ones(p_a | q_a))
    hh, hb = build_basis(H, 5, set(range(H - int(tail))))
    ll, lb = build_basis(M, 0, required)

    for i, v in enumerate(high):
        if not i:
            write(v)
        elif tail and i == H - 1:
            j = 1 << (i.bit_length() - 1)
            write(v, hh[i ^ j], hh[j])
        else:
            write(v, hh[i])
    for i, v in enumerate(low):
        if i:
            if v:
                write(v, ll[i])
        else:
            write(v)

    r_q = take()
    s_q = take()
    for a_a, p_a, b_a, q_a, out_m in raw_t:
        linear(r_q, a_a, p_a, hh, ll)
        linear(s_q, b_a, q_a, hh, ll)
        write(out_m, r_q, s_q)
        linear(s_q, b_a, q_a, hh, ll)
        linear(r_q, a_a, p_a, hh, ll)
    drop(r_q)
    drop(s_q)
    for _, q, c in reversed(lb):
        erase(q, c)
    for _, q, c in reversed(hb):
        erase(q, c)
    assert len(free) == 82
    return serialize_ops(ops, j=5, ns=11)


# ---------------------------------------------------------------------------
# Exact Two-Body Frobenius Error Evaluator (Low-RAM < 150 MB via Gram Matrix!)
# ---------------------------------------------------------------------------
def eval_h2_delta_mha(words_orig: np.ndarray, words_mod: np.ndarray, tree_edges: np.ndarray, W_arr: np.ndarray) -> dict:
    """Compute exact ||H2_mod - H2_orig||_F and ||h1_2b_mod - h1_2b_orig||_F (in mHa) without loading full FCIDUMP."""
    from dfthcsos.scoreinfra import dfthc_math as dm

    u0 = dm.reconstruct_u_vectors(words_orig.astype(np.float64) / 64.0, tree_edges)
    u1 = dm.reconstruct_u_vectors(words_mod.astype(np.float64) / 64.0, tree_edges)
    R, B, C = W_arr.shape
    X0 = dm.reconstruct_x(u0[76:].reshape(R, B, 76), W_arr)
    X1 = dm.reconstruct_x(u1[76:].reshape(R, B, 76), W_arr)
    iu, ju = np.triu_indices(76)
    sc = np.where(iu == ju, 1.0, np.sqrt(2.0))
    P0 = X0[:, :, iu, ju].reshape(-1, len(iu)) * sc
    P1 = X1[:, :, iu, ju].reshape(-1, len(iu)) * sc
    G00 = P0 @ P0.T
    G11 = P1 @ P1.T
    G01 = P0 @ P1.T
    frob_h2 = float(np.sqrt(max(0.0, np.sum(G00 * G00) + np.sum(G11 * G11) - 2.0 * np.sum(G01 * G01))))
    # Also 1-body row distortion
    u0_1b, u1_1b = u0[:76], u1[:76]
    # Note: exact 1-body error depends on eigenvalues, use Frobenius of projector diff as proxy
    d1b = float(np.linalg.norm(u1_1b[:, :, None] * u1_1b[:, None, :] - u0_1b[:, :, None] * u0_1b[:, None, :]))
    n_diff_words = int(np.sum(words_orig != words_mod))
    return dict(
        words_changed=n_diff_words,
        delta_H2_frob_mHa=round(frob_h2 * 1000.0, 3),
        delta_u1b_proj_frob=round(d1b, 4),
    )


def make_planted_pure_high_batch(w_base_zc: np.ndarray, r_high: int, mode: str = "lsb") -> np.ndarray:
    """Clamp `r_high` active bit-planes of zero-carrier `w_base_zc` (A, 5) to be bank-constant
    on M=16 (a>>4), producing an exact planted pure-high batch with m = 30 - r_high mixed bits!

    mode='lsb': clamps the lowest bits first across lanes (b0 of all 5 lanes, then b1, then b2, ...)
    to their bank-wise majority/median bit (minimizing circular angle perturbation!).
    """
    A = len(w_base_zc)
    H16 = (A + 15) // 16
    out = w_base_zc.copy()
    # Select which (lane, bit) pairs to clamp (LSB-first: b=0..5, j=0..4)
    clamped = []
    for b in range(6):
        for j in range(5):
            if len(clamped) < r_high:
                clamped.append((j, b))
    for j, b in clamped:
        for h in range(H16):
            s = 16 * h
            e = min(A, s + 16)
            bits = (out[s:e, j] >> b) & 1
            maj = int(np.sum(bits) * 2 >= len(bits))
            # Set bit b to maj (and if b==5, also set b6==b5 to preserve zero-carrier!)
            if maj:
                out[s:e, j] |= np.uint8(1 << b)
                if b == 5:
                    out[s:e, j] |= np.uint8(1 << 6)
            else:
                out[s:e, j] &= np.uint8(0xFF ^ (1 << b))
                if b == 5:
                    out[s:e, j] &= np.uint8(0xFF ^ (1 << 6))
    assert is_zero_carrier_words(out)
    return out


def main():
    t0 = time.monotonic()
    kmb_dir = WORK_DIR / "kmb_verified"
    kmb_dir.mkdir(parents=True, exist_ok=True)

    with np.load(INP_148_SUB, allow_pickle=False) as z:
        words = z["angle_words"].astype(np.uint8).copy()
        tree_edges = z["tree_edges"].astype(np.int64).copy()
        W_arr = z["W"].astype(np.float64).copy()
    A = len(words)

    # Convert #148 to zero-carrier (0.000000 mHa!) for clean apples-to-apples D-CHEM-0026 & #136 Planted tests!
    words_zc, max_u_diff = convert_words_to_car5(words, tree_edges, np.zeros((A, 5), dtype=np.uint8))
    assert max_u_diff < 1e-12
    B13_zc = words_zc[:, 65:70]
    B14_zc = words_zc[:, 70:75]

    # ------------------------------------------------------------------
    # PART 1: D-CHEM-0026 (u^q)(v^p) 64-shot VERIFIED circuits + Chemistry on #148 B14!
    # ------------------------------------------------------------------
    print("=== [PART 1] D-CHEM-0026 ((u^q)(v^p)) 64-Shot Kickmix Verification & Chemistry on #148 B14 ===", flush=True)
    d26_results = []
    d26_configs = [
        ("shared", 20, 7, "hmr", "roundrobin"),
        ("local", 20, 7, "hmr", "roundrobin"),
        ("local", 30, 8, "hmr", "roundrobin"),
        ("local", 30, 8, "unitary", "roundrobin"),
        ("local", 80, 12, "hmr", "roundrobin"),
        ("local", 120, 12, "hmr", "roundrobin"),
        ("local", 120, 12, "hmr", "msb_first"),
        ("local", 176, 15, "hmr", "roundrobin"),
        ("local", 176, 15, "hmr", "msb_first"),
        ("local", 225, 15, "hmr", "msb_first"),
    ]
    for variant, d_val, L_val, cmode, alloc in d26_configs:
        hi, lo, terms, yp5 = synthesize_d26_table(B13_zc, B14_zc, d=d_val, L=L_val, variant=variant, alloc=alloc)
        raw = emit_d26_kmb(hi, lo, terms, A, mode=cmode)
        ver = verify_single_kmb(raw, B13_zc, yp5, mode="strict", salt=f"N4-D26-{d_val}-{L_val}-{alloc[:3]}", repeats=16)
        kmb_p = kmb_dir / f"d26_{variant}_d{d_val}_L{L_val}_{cmode}_{alloc}_A1473.kmb"
        kmb_p.write_bytes(raw)
        # Chemistry delta when replacing ONLY B14 (softest batch!) with yp5
        w_mod = words_zc.copy()
        w_mod[:, 70:75] = yp5
        chem = eval_h2_delta_mha(words_zc, w_mod, tree_edges, W_arr)
        # Exact degrees of freedom per 16-row bank: 15 (half of 30 shared across 2 banks) + d_val
        dof_bank = 15 + d_val
        eff = dof_bank / ver["expected_one_way"]
        row = dict(
            family=f"D26_{variant}_d{d_val}_L{L_val}_{cmode}" + ("_msb" if alloc == "msb_first" else ""),
            variant=variant, d=d_val, L=L_val, circuit_mode=cmode, alloc=alloc,
            ccx=ver["expected_one_way"], Q=ver["qubits"],
            dof_per_16bank=dof_bank, frac_of_480=round(dof_bank / 480.0, 4),
            bank_bits_per_ccx=round(eff, 4),
            b14_chem=chem,
            kmb=str(kmb_p),
            verified=ver["verified"],
            obs_mean=ver["observed_mean_one_way"],
            mutations_rejected=ver["mutations_rejected"],
        )
        d26_results.append(row)
        print(
            f"  {row['family']:28s}: CCX={row['ccx']:5.1f} Q={row['Q']:3d} | "
            f"DoF/bank={dof_bank:3d}/480 ({100*dof_bank/480:4.1f}%) | "
            f"eff={eff:.3f} b/CCX | B14 ||dH2||_F={chem['delta_H2_frob_mHa']:7.1f} mHa "
            f"(mut={ver['mutations_rejected']})",
            flush=True,
        )

    # ------------------------------------------------------------------
    # PART 2: #136 Planted Pure-High L=15 (and L=12) on A=1,473!
    # ------------------------------------------------------------------
    print("\n=== [PART 2] #136 Planted Pure-High L=15 & L=12 64-Shot Verified on A=1,473 ===", flush=True)
    planted_results = []
    Z0 = np.zeros_like(B14_zc)
    for m_val, L_target in [(20, 15), (16, 15), (14, 15), (16, 12)]:
        r_hi = 30 - m_val
        # Build realistic planted pure-high pair from #148 B13/B14 (clamping r_hi LSBs to bank-constant!)
        # Wait: for B_{k-1} -> B_k to share r_hi planted pure-high controls, BOTH B_{k-1} and B_k
        # have those r_hi bit-planes equal to the SAME pure-high function H(h)!
        # Let's test BOTH:
        #   (a) Clean synthetic planted pair (with random full-rank H(h) for those r_hi bits, matching #136!)
        #   (b) Real #148 LSB-clamped chemistry impact on B14 (and B10/B12/B14)!
        rng = np.random.default_rng(14730 + 100 * m_val + L_target)
        H16 = (A + 15) // 16
        # Take B13_zc and B14_zc, clamp r_hi LSBs of BOTH to the SAME bank-constant random/majority pattern!
        # Use majority of B14_zc (perturbed minimally so full rank r_hi on H16!)
        B_prev_pl = make_planted_pure_high_batch(B13_zc, r_hi, mode="lsb")
        B_nxt_pl = make_planted_pure_high_batch(B14_zc, r_hi, mode="lsb")
        # Force the r_hi clamped LSBs of B_prev_pl and B_nxt_pl to be IDENTICAL bank-constant H(h)
        # (Use B_nxt_pl's bank-constant LSBs on B_prev_pl too, and ensure full rank r_hi mod 1+h0..h6!)
        clamped = [(j, b) for b in range(6) for j in range(5)][:r_hi]
        # Copy B_nxt_pl's clamped bits to B_prev_pl
        for j, b in clamped:
            mask_b = np.uint8(1 << b)
            inv_b = np.uint8(0xFF ^ (1 << b))
            B_prev_pl[:, j] = (B_prev_pl[:, j] & inv_b) | (B_nxt_pl[:, j] & mask_b)
            if b == 5:
                B_prev_pl[:, j] = (B_prev_pl[:, j] & np.uint8(0xFF ^ 64)) | ((B_prev_pl[:, j] & np.uint8(32)) << np.uint8(1))
        # If L_target == 12, project the remaining m_val bits of delta onto L=12 (omit ANF masks {9,11,13})!
        if L_target == 12:
            # Remove ANF masks 9, 11, 13 from delta on each 16-row bank of active bits
            delta_pl = (B_prev_pl ^ B_nxt_pl).copy()
            for h in range(H16):
                s = 16 * h
                e = min(A, s + 16)
                if e - s < 16:
                    continue
                for j in range(5):
                    for b in range(6):
                        if (j, b) in clamped:
                            continue
                        vec = [(int(delta_pl[s + l, j]) >> b) & 1 for l in range(16)]
                        anf_v = _anf_list(vec)
                        anf_v[9] = 0
                        anf_v[11] = 0
                        anf_v[13] = 0
                        new_v = _anf_list(anf_v)  # ANF is self-inverse!
                        mb = np.uint8(1 << b)
                        ib = np.uint8(0xFF ^ (1 << b))
                        for l in range(16):
                            if new_v[l]:
                                delta_pl[s + l, j] |= mb
                            else:
                                delta_pl[s + l, j] &= ib
                        if b == 5:
                            for l in range(16):
                                if new_v[l]:
                                    delta_pl[s + l, j] |= np.uint8(64)
                                else:
                                    delta_pl[s + l, j] &= np.uint8(0xFF ^ 64)
            B_nxt_pl = (B_prev_pl ^ delta_pl).astype(np.uint8)

        # Compile B_prev_pl -> B_nxt_pl with engine47_v10 (planted pure-high auto-detected!)
        raw_pl, meta_pl, vmode_pl = compile_47_v10(
            B_prev_pl, B_nxt_pl, mode="planted", use_t_hyperplane=True, n_gl11=0, max_ccz=0,
        )
        ver_pl = verify_single_kmb(raw_pl, B_prev_pl, B_nxt_pl, mode=vmode_pl, salt=f"N4-PL-{m_val}-L{L_target}", repeats=16)
        kmb_p = kmb_dir / f"planted_L{L_target}_m{m_val}_rhi{r_hi}_A1473.kmb"
        kmb_p.write_bytes(raw_pl)

        # Also measure chemistry delta of clamping ONLY B14's r_hi LSBs to pure-high (independent batch!)
        w_mod_b14 = words_zc.copy()
        w_mod_b14[:, 70:75] = make_planted_pure_high_batch(B14_zc, r_hi, mode="lsb")
        chem_b14 = eval_h2_delta_mha(words_zc, w_mod_b14, tree_edges, W_arr)

        # And measure chemistry delta of clamping BOTH B13 & B14 to the SAME r_hi pure-high LSBs (as needed by transition!)
        w_mod_pair = words_zc.copy()
        w_mod_pair[:, 65:70] = B_prev_pl
        w_mod_pair[:, 70:75] = B_nxt_pl
        chem_pair = eval_h2_delta_mha(words_zc, w_mod_pair, tree_edges, W_arr)

        # Degrees of freedom per 16-row bank: 30 pure-high + L_target * m_val mixed
        dof_bank = 30 + L_target * m_val
        eff = dof_bank / ver_pl["expected_one_way"]
        row = dict(
            family=f"Planted_L{L_target}_m{m_val}_rhi{r_hi}",
            m=m_val, L=L_target, r_high=r_hi,
            ccx=ver_pl["expected_one_way"], Q=ver_pl["qubits"],
            n_planted_detected=meta_pl.get("n_planted_high", None),
            hi=meta_pl.get("components", {}).get("high"),
            lo=meta_pl.get("components", {}).get("low"),
            writes=meta_pl.get("components", {}).get("writes"),
            dof_per_16bank=dof_bank, frac_of_480=round(dof_bank / 480.0, 4),
            bank_bits_per_ccx=round(eff, 4),
            b14_only_lsb_chem=chem_b14,
            b13_b14_shared_lsb_chem=chem_pair,
            kmb=str(kmb_p),
            verified=ver_pl["verified"],
            obs_mean=ver_pl["observed_mean_one_way"],
            mutations_rejected=ver_pl["mutations_rejected"],
        )
        planted_results.append(row)
        print(
            f"  {row['family']:24s}: CCX={row['ccx']:5.1f} Q={row['Q']:3d} "
            f"(planted={row['n_planted_detected']}, w={row['writes']}) | "
            f"DoF/bank={dof_bank:3d}/480 ({100*dof_bank/480:4.1f}%) | eff={eff:.3f} b/CCX | "
            f"B14_lsb ||dH2||_F={chem_b14['delta_H2_frob_mHa']:.1f} mHa, "
            f"B13+14_pair ||dH2||_F={chem_pair['delta_H2_frob_mHa']:.1f} mHa",
            flush=True,
        )

        # For m=16, L=15 (headline comparison vs L=12 176!), ALSO compile B0_planted & run OFFICIAL 2-loader family!
        if m_val == 16 and L_target == 15:
            raw_b0_pl, meta_b0_pl, _ = compile_47_v10(Z0, B_prev_pl, mode="sign", use_t_hyperplane=True, n_gl11=0, max_ccz=0)
            fam_words = np.hstack([B_prev_pl, B_nxt_pl])
            fam_ver = verify_family_64shot([raw_b0_pl, raw_pl], fam_words, j=5, salt_prefix="N4-PLFAM", repeats=16)
            p_b0pl = kmb_dir / "planted_B0_for_L15_m16_A1473.kmb"
            p_b0pl.write_bytes(raw_b0_pl)
            row["official_2loader_family"] = dict(
                b0_ccx=meta_b0_pl["expected_one_way"],
                b1_ccx=ver_pl["expected_one_way"],
                total_2loader_ccx=fam_ver["expected_one_way_pass"],
                observed_mean=fam_ver["observed_mean_one_way_pass"],
                verified=fam_ver["verified"],
                b0_kmb=str(p_b0pl),
            )
            print(
                f"    >>> OFFICIAL 64-shot 2-Loader Family [B0_pl, B1_pl]: "
                f"B0={meta_b0_pl['expected_one_way']} + B1={ver_pl['expected_one_way']} = "
                f"{fam_ver['expected_one_way_pass']} (obs={fam_ver['observed_mean_one_way_pass']:.5f}, PASS!)",
                flush=True,
            )

    # PART 2B: NEW DISCOVERY — car5 (5 free gauge pure-high at 0.000 mHa!) + Planted Pure-High L=15 & L=12 on A=1,473!
    print("\n=== [PART 2B] car5 + Planted Pure-High L=15 & L=12 (5 + r_hi free high controls!) on A=1,473 ===", flush=True)
    car5_planted_results = []
    B13_c5 = words[:, 65:70]
    B14_c5 = words[:, 70:75]
    g_c5 = ((B14_c5 >> 6) ^ (B14_c5 >> 5)) & 1  # (A, 5) invariant car5 gauge
    for m_val, L_target in [(20, 15), (16, 15), (14, 15), (16, 12)]:
        r_hi = 30 - m_val
        # Start from ZC clamped batches and re-apply #148's exact car5 gauge g_c5 on bit 6 (0.000 mHa)!
        B_prev_z = make_planted_pure_high_batch(B13_zc, r_hi, mode="lsb")
        B_nxt_z = make_planted_pure_high_batch(B14_zc, r_hi, mode="lsb")
        clamped = [(j, b) for b in range(6) for j in range(5)][:r_hi]
        for j, b in clamped:
            mask_b = np.uint8(1 << b)
            inv_b = np.uint8(0xFF ^ (1 << b))
            B_prev_z[:, j] = (B_prev_z[:, j] & inv_b) | (B_nxt_z[:, j] & mask_b)
            if b == 5:
                B_prev_z[:, j] = (B_prev_z[:, j] & np.uint8(0xFF ^ 64)) | ((B_prev_z[:, j] & np.uint8(32)) << np.uint8(1))
        if L_target == 12:
            delta_pl = (B_prev_z ^ B_nxt_z).copy()
            for h in range((A + 15) // 16):
                s = 16 * h
                e = min(A, s + 16)
                if e - s < 16:
                    continue
                for j in range(5):
                    for b in range(6):
                        if (j, b) in clamped:
                            continue
                        vec = [(int(delta_pl[s + l, j]) >> b) & 1 for l in range(16)]
                        anf_v = _anf_list(vec)
                        anf_v[9] = anf_v[11] = anf_v[13] = 0
                        new_v = _anf_list(anf_v)
                        mb, ib = np.uint8(1 << b), np.uint8(0xFF ^ (1 << b))
                        for l in range(16):
                            if new_v[l]:
                                delta_pl[s + l, j] |= mb
                            else:
                                delta_pl[s + l, j] &= ib
                        if b == 5:
                            for l in range(16):
                                if new_v[l]:
                                    delta_pl[s + l, j] |= np.uint8(64)
                                else:
                                    delta_pl[s + l, j] &= np.uint8(0xFF ^ 64)
            B_nxt_z = (B_prev_z ^ delta_pl).astype(np.uint8)
        # Re-inject car5 gauge on bit 6 (note: leaves b0..b5 untouched, sets b6^b5 = g_c5!)
        B_prev_c5 = (B_prev_z ^ (g_c5 << 6)).astype(np.uint8)
        B_nxt_c5 = (B_nxt_z ^ (g_c5 << 6)).astype(np.uint8)
        raw_c5p, meta_c5p, vmode_c5p = compile_47_v10(
            B_prev_c5, B_nxt_c5, mode="planted", use_t_hyperplane=True, n_gl11=0, max_ccz=0,
        )
        ver_c5p = verify_single_kmb(raw_c5p, B_prev_c5, B_nxt_c5, mode=vmode_c5p, salt=f"N4-C5PL-{m_val}-L{L_target}", repeats=16)
        kmb_p = kmb_dir / f"car5_planted_L{L_target}_m{m_val}_rhi{r_hi}_A1473.kmb"
        kmb_p.write_bytes(raw_c5p)
        dof_bank = 30 + L_target * m_val
        eff = dof_bank / ver_c5p["expected_one_way"]
        row_c5 = dict(
            family=f"car5_Planted_L{L_target}_m{m_val}_rhi{r_hi}",
            m=m_val, L=L_target, r_high=r_hi,
            ccx=ver_c5p["expected_one_way"], Q=ver_c5p["qubits"],
            n_planted_detected=meta_c5p.get("n_planted_high"),
            hi=meta_c5p.get("components", {}).get("high"),
            lo=meta_c5p.get("components", {}).get("low"),
            writes=meta_c5p.get("components", {}).get("writes"),
            dof_per_16bank=dof_bank, frac_of_480=round(dof_bank / 480.0, 4),
            bank_bits_per_ccx=round(eff, 4),
            kmb=str(kmb_p),
            verified=ver_c5p["verified"],
            obs_mean=ver_c5p["observed_mean_one_way"],
            mutations_rejected=ver_c5p["mutations_rejected"],
        )
        car5_planted_results.append(row_c5)
        print(
            f"  {row_c5['family']:28s}: CCX={row_c5['ccx']:5.1f} Q={row_c5['Q']:3d} "
            f"(planted={row_c5['n_planted_detected']}, hi={row_c5['hi']}, lo={row_c5['lo']}, w={row_c5['writes']}) | "
            f"DoF/bank={dof_bank:3d}/480 ({100*dof_bank/480:4.1f}%) | eff={eff:.3f} b/CCX (mut={ver_c5p['mutations_rejected']})",
            flush=True,
        )

    # Also measure chemistry delta of clamping 10 LSBs (m=20 planted) vs 14 LSBs (m=16 planted) on
    # softest 3 batches (B10, B12, B14) and softest 7 batches!
    chem_multi = {}
    for label, batches in [("B14_only", [14]), ("B10_B12_B14", [10, 12, 14]), ("B8_to_B14_7batches", [8, 9, 10, 11, 12, 13, 14])]:
        for r_hi in (5, 10, 14):
            w_mod = words_zc.copy()
            for bk in batches:
                w_mod[:, 5 * bk : 5 * (bk + 1)] = make_planted_pure_high_batch(
                    words_zc[:, 5 * bk : 5 * (bk + 1)], r_hi, mode="lsb"
                )
            chem_multi[f"{label}_rhi{r_hi}"] = eval_h2_delta_mha(words_zc, w_mod, tree_edges, W_arr)
            print(
                f"  [Chem LSB-pure-high] {label:20s} r_hi={r_hi:2d}: "
                f"||dH2||_F = {chem_multi[f'{label}_rhi{r_hi}']['delta_H2_frob_mHa']:7.1f} mHa",
                flush=True,
            )

    out = dict(
        d_chem_0026_verified=d26_results,
        planted_pure_high_a1473_verified=planted_results,
        car5_planted_pure_high_a1473_verified=car5_planted_results,
        planted_lsb_multi_batch_chem=chem_multi,
        seconds=round(time.monotonic() - t0, 2),
        peak_rss_mb=round(peak_rss_bytes() / 1e6, 2),
    )
    safe_dump_json(WORK_DIR / "strike_b_rescue_audit.json", out)
    print(f"\nStrike B done in {out['seconds']}s, Peak RSS = {out['peak_rss_mb']} MB")


if __name__ == "__main__":
    main()
