# SPDX-License-Identifier: Apache-2.0
# Math only, extracted from #124, #136 and A100 job_04d by prepare142.py
import sys,numpy as np
d=sys.modules[__name__]
def each(mask):
    while mask:
        lo = mask & -mask
        yield lo.bit_length() - 1
        mask ^= lo
def ix(x):
    return (x & -x).bit_length() - 1
def pack(a):
    return int.from_bytes(np.packbits(a, bitorder="little"), "little")
def _bits(x: int):
    while x:
        lsb = x & -x
        yield lsb.bit_length() - 1
        x ^= lsb
def _add(S: dict[int, tuple[int, int]], x: int, tag: int = 0) -> int | None:
    t = tag
    while x:
        p = x.bit_length() - 1
        if p in S:
            vx, vt = S[p]
            x ^= vx
            t ^= vt
        else:
            S[p] = (x, t)
            return None
    return t
def _span(vecs) -> dict[int, tuple[int, int]]:
    S: dict[int, tuple[int, int]] = {}
    for x in vecs:
        _add(S, x, 0)
    return S
def _solve(S: dict[int, tuple[int, int]], x: int) -> int | None:
    t = 0
    while x:
        p = x.bit_length() - 1
        if p in S:
            vx, vt = S[p]
            x ^= vx
            t ^= vt
        else:
            return None
    return t
def _gf2_nullspace(M: np.ndarray) -> np.ndarray:
    R, C = M.shape
    piv: dict[int, int] = {}
    for r in range(R):
        v = 0
        for c in np.flatnonzero(M[r]):
            v |= 1 << int(c)
        while v:
            b = (v & -v).bit_length() - 1
            if b in piv:
                v ^= piv[b]
            else:
                piv[b] = v
                break
    pbits = sorted(piv.keys())
    for b in reversed(pbits):
        vb = piv[b]
        for b2 in pbits:
            if b2 < b and ((piv[b2] >> b) & 1):
                piv[b2] ^= vb
    free = [c for c in range(C) if c not in piv]
    ns = np.zeros((len(free), C), dtype=np.uint8)
    for idx, fb in enumerate(free):
        ns[idx, fb] = 1
        for pb, pv in piv.items():
            if (pv >> fb) & 1:
                ns[idx, pb] = 1
    return ns
def _gf2_col_basis(M: np.ndarray) -> tuple[list[int], list[int]]:
    """Find column basis of binary matrix M (rows x cols).
    Returns (basis_cols, expand_masks) where expand_masks[i] is bitmask of all
    columns whose expansion uses basis_cols[i].
    """
    nrows, ncols = M.shape
    col_ints = []
    for c in range(ncols):
        v = 0
        for r in np.flatnonzero(M[:, c]):
            v |= 1 << int(r)
        col_ints.append(v)

    piv: dict[int, tuple[int, int]] = {}
    basis_cols: list[int] = []
    col_reps: list[int] = []
    for c in range(ncols):
        v = col_ints[c]
        tag = 0
        while v:
            p = v.bit_length() - 1
            if p in piv:
                pv, pt = piv[p]
                v ^= pv
                tag ^= pt
            else:
                bi = len(basis_cols)
                basis_cols.append(c)
                piv[p] = (v, tag ^ (1 << bi))
                col_reps.append(1 << bi)
                break
        else:
            col_reps.append(tag)

    expand = [0] * len(basis_cols)
    for c, rep in enumerate(col_reps):
        for bi in _bits(rep):
            expand[bi] |= 1 << c
    return basis_cols, expand
def unpack_bits_35(arr: np.ndarray) -> np.ndarray:
    """Return (A, 7*J) uint8 bit matrix in little-endian (word_0 b0..b6, word_1 b0..b6, ...)."""
    a, j = arr.shape
    return np.unpackbits(arr[..., None], axis=-1, bitorder="little")[:, :, :7].reshape(a, 7 * j)
def contract_general(delta: np.ndarray, low_bits: int = 4):
    """Contract delta (A, J) into ANF mixed tensor x[H, M, m], fan, hi, lo, active_masks.

    Does NOT force-fit L into {8, 10, 12, 15} — returns exact sorted active_masks so
    L = 14 (omit {15}) and L = 13 (omit {14, 15}) work seamlessly!
    """
    a, j = delta.shape
    M = 1 << low_bits
    h = (a + M - 1) // M
    bits = unpack_bits_35(delta)
    high = [pack(c) for c in bits[::M].T]
    mixed = bits ^ bits[np.arange(a) % M] ^ bits[(np.arange(a) // M) * M] ^ bits[0]
    idx, fan = d._gf2_col_basis(mixed)
    x = np.zeros((h * M, len(idx)), dtype=np.uint8)
    x[:a] = mixed[:, idx]
    x = x.reshape(h, M, len(fan))
    lo = [sum(int(b) << i for i, b in enumerate(row)) for row in bits[:M]]
    lo[0] = 0
    b0_mask = sum(int(b) << q for q, b in enumerate(bits[0]))
    for i in range(1, M):
        lo[i] ^= b0_mask
    # Mobius transform on low axis
    for b_idx in range(low_bits):
        b = 1 << b_idx
        for i in range(M):
            if i & b:
                x[:, i] ^= x[:, i ^ b]
                lo[i] ^= lo[i ^ b]
    rem = a % M
    if rem:
        x[-1, rem:] = 0
    active = [i for i in range(1, M) if lo[i] or x[:, i].any()]
    return x, fan, high, lo, active
def detect_invariant_controls(
    prev: np.ndarray,
    nxt: np.ndarray,
    low_bits: int = 4,
) -> dict:
    """Detect ALL exact 0-CCX invariant linear parities across transition (prev -> nxt):
      1) invariant_zero_masks: basis of u in GF(2)^{7J} with u.prev == 0 AND u.nxt == 0 on all A rows
         (e.g. the 5 sign bits b6^b5 == 0 for zero-carrier tables, OR up to 10+ on narrower B0!).
      2) planted_high_controls: basis of u in GF(2)^{7J} (outside invariant_zero_masks) with
         u.prev == u.nxt == H(a >> low_bits) identically on all A rows (pure function of bank h!).
         These are #84 planted pure-high controls that inject FREE base wires directly into W.live!
    """
    a, j = prev.shape
    nb = 7 * j
    M_sz = 1 << low_bits
    H = (a + M_sz - 1) // M_sz

    bx = unpack_bits_35(prev)
    by = unpack_bits_35(nxt)
    bd = bx ^ by

    # 1) All invariant parities u: bd @ u == 0 (mod 2)
    inv_basis = d._gf2_nullspace(bd)  # shape (n_inv, nb)
    if len(inv_basis) == 0:
        return dict(
            invariant_zero_masks=[],
            planted_high_masks=[],
            planted_high_vecs=[],
            is_zero_carrier=bool(not np.any((prev ^ (prev >> 1)) & 32) and not np.any((nxt ^ (nxt >> 1)) & 32)),
        )

    # Evaluate each invariant parity on bx (equals by on all A rows!)
    vals = (bx @ inv_basis.T) & 1  # shape (A, n_inv)

    # 1a) Find invariant-ZERO subspace: vals @ c == 0 (mod 2)
    z_coeffs = d._gf2_nullspace(vals)
    zero_basis = (z_coeffs @ inv_basis) & 1 if len(z_coeffs) else np.zeros((0, nb), dtype=np.uint8)
    zero_masks = [sum(int(row[b]) << b for b in range(nb)) for row in zero_basis]

    # 1b) Find pure-HIGH subspace: vals[a] == vals[(a // M_sz) * M_sz] for all a in [0..A-1]
    base_idx = (np.arange(a) // M_sz) * M_sz
    diff_low = vals ^ vals[base_idx]  # (A, n_inv); 0 iff independent of low bits l!
    ph_coeffs = d._gf2_nullspace(diff_low)
    ph_all = (ph_coeffs @ inv_basis) & 1 if len(ph_coeffs) else np.zeros((0, nb), dtype=np.uint8)

    # Reduce ph_all modulo zero_basis so planted_high are strictly nonzero pure-high functions!
    z_span = d._span(zero_masks)
    planted_masks = []
    planted_vecs = []
    # Also keep only controls whose high-bank functions H(h) are linearly independent of {1, h_0..h_{hi-1}}
    hi_bits = 11 - low_bits
    h_span = d._span([(1 << H) - 1] + [pack((np.arange(H) >> b) & 1) for b in range(hi_bits)])
    for row in ph_all:
        mask = sum(int(row[b]) << b for b in range(nb))
        if d._add(z_span, mask) is None:
            # Compute high-bank vector H(h) for h = 0..H-1 (reading row h*M_sz)
            h_vals = (bx[::M_sz] @ row) & 1
            h_vec = pack(h_vals)
            # Only keep if linearly independent of base linear high wires AND previously kept planted controls!
            if d._add(h_span, h_vec) is None:
                planted_masks.append(mask)
                planted_vecs.append(h_vec)

    return dict(
        invariant_zero_masks=zero_masks,
        planted_high_masks=planted_masks,
        planted_high_vecs=planted_vecs,
        is_zero_carrier=bool(not np.any((prev ^ (prev >> 1)) & 32) and not np.any((nxt ^ (nxt >> 1)) & 32)),
    )
def _gf2_rank(M):
    import numpy as np
    A = M.copy() % 2
    r = 0
    for c in range(A.shape[1]):
        piv = np.where(A[r:, c] == 1)[0]
        if len(piv) == 0:
            continue
        A[[r, r + piv[0]]] = A[[r + piv[0], r]]
        for i in range(A.shape[0]):
            if i != r and A[i, c]:
                A[i] ^= A[r]
        r += 1
    return r
def make_car5_rows(A: int, seed: int = 1405):
    """Build exact rank-5 bank-constant car5 (A, 5) outside affine span(1, h0..h6)."""
    import numpy as np
    H16 = (A + 15) // 16
    rng = np.random.default_rng(seed + A)
    h_idx = np.arange(H16)
    base = np.column_stack(
        [np.ones(H16, dtype=np.uint8)] + [((h_idx >> b) & 1).astype(np.uint8) for b in range(7)]
    )
    r_base = _gf2_rank(base)
    for _ in range(256):
        car_bank = rng.integers(0, 2, size=(H16, 5), dtype=np.uint8)
        if _gf2_rank(np.hstack([base, car_bank])) == r_base + 5:
            return car_bank[np.arange(A) >> 4].astype(np.uint8)
    raise RuntimeError(f"Failed to sample rank-5 car5 for A={A}")
def canonicalize_with_car5(v_all, ed, car_rows):
    """Exact 0.000000 mHa Givens canonicalization enforcing b6^b5 == car_rows[a, k%5]."""
    import numpy as np
    STEP = np.pi / 64.0
    vv = np.array(v_all, dtype=np.float64, copy=True)
    n = len(vv)
    q_out = np.empty((n, 75), dtype=np.uint8)
    for kk in reversed(range(75)):
        pa, ch = int(ed[kk, 0]), int(ed[kk, 1])
        aa, bb = vv[:, pa], vv[:, ch]
        ln = np.hypot(aa, bb)
        sgn = np.where((aa < 0.0) | ((aa == 0.0) & (bb > 0.0)), -1.0, 1.0)
        ang = np.arctan2(sgn * bb, np.abs(aa))
        q_k = np.rint(ang / STEP).astype(int)
        is_p32 = (q_k == 32)
        if np.any(is_p32):
            q_k = np.where(is_p32, -32, q_k)
            sgn = np.where(is_p32, -sgn, sgn)
        mid_k = car_rows[:, kk % 5].astype(int) * 64
        q_out[:, kk] = ((q_k + mid_k) % 128).astype(np.uint8)
        vv[:, pa] = ln * sgn * np.where(mid_k == 0, 1.0, -1.0)
    return q_out
def _dp_xor_group(costs, goal=0):
    import numpy as np
    k, S = costs.shape
    dp = np.full((k + 1, S), np.inf)
    par = np.zeros((k, S), dtype=np.int32)
    dp[0, 0] = 0.0
    xor_idx = np.arange(S)[:, None] ^ np.arange(S)[None, :]
    for t_i in range(k):
        cand = dp[t_i][xor_idx] + costs[t_i][None, :]
        best_c = cand.argmin(axis=1)
        dp[t_i + 1] = cand[np.arange(S), best_c]
        par[t_i] = best_c
    ix = np.zeros(k, dtype=np.int32)
    cur = int(goal)
    for t_i in range(k - 1, -1, -1):
        c = int(par[t_i, cur])
        ix[t_i] = c
        cur ^= c
    return ix
def _build_balanced_lut(kl: int):
    import numpy as np
    if kl == 2:
        P = np.array([[1, 0, 1, 0, 1, 0], [0, 1, 0, 1, 0, 1]], dtype=np.uint8)
        F = np.array([[1, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0], [0, 0, 1, 0, 0, 0], [0, 0, 0, 1, 0, 0]], dtype=np.uint8)
    else:
        P = np.array([[1, 0, 0, 1, 0, 0], [0, 1, 0, 0, 1, 0], [0, 0, 1, 0, 0, 1]], dtype=np.uint8)
        F = np.array([[1, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0], [0, 0, 1, 0, 0, 0]], dtype=np.uint8)
    bits = ((np.arange(64)[:, None] >> np.arange(6)) & 1).astype(np.uint8)
    s_val = (((bits @ P.T) & 1) * (1 << np.arange(kl))[None, :]).sum(1)
    f_val = (((bits @ F.T) & 1) * (1 << np.arange(6 - kl))[None, :]).sum(1)
    inv = np.full((1 << kl, 1 << (6 - kl)), -1, dtype=np.int32)
    for d_v in range(64):
        inv[s_val[d_v], f_val[d_v]] = d_v
    return inv
def project_balanced_lane_r2l(qp, gp, hp, qc, gc_arr, hc, kl: int, L: int, move_mode: str):
    """Exact #140 Balanced GF(2) Coset DP supporting:
      move_mode='both'      (adjust both prev & curr)
      move_mode='prev_only' (curr FROZEN, adjust ONLY prev — Right-to-Left chained locking!)
      move_mode='curr_only' (prev FROZEN, adjust ONLY curr)
    Preserves car5 carrier bits automatically!
    """
    import numpy as np
    from shared_residue import parity
    n = len(qc)
    H = (n + 15) // 16
    n_full = n // 16
    QUADS = np.array([[0, 1, 8, 9], [2, 3, 10, 11], [4, 5, 12, 13]])
    car_p = parity(qp, 7).astype(np.uint8)
    car_c = parity(qc, 7).astype(np.uint8)
    xp = (((qp ^ (car_p << 6)).astype(int) & 63) ^ 32) - 32
    xc = (((qc ^ (car_c << 6)).astype(int) & 63) ^ 32) - 32
    y_grid = np.arange(-32, 32, dtype=np.int32)
    ord_u = np.argsort(y_grid & 63)
    y_by_u = y_grid[ord_u]
    w7_by_u = (y_by_u & 127).astype(np.uint8)

    dxp = y_by_u[None, :] - xp[:, None]
    bp = hp[:, None] * (dxp ** 2)
    cp = np.maximum(bp + gp[:, None] * dxp, 0.08 * bp)

    dxc = y_by_u[None, :] - xc[:, None]
    bc = hc[:, None] * (dxc ** 2)
    cc_arr = np.maximum(bc + gc_arr[:, None] * dxc, 0.08 * bc)

    xor_tbl = np.arange(64)[:, None] ^ np.arange(64)[None, :]
    cost_d = np.empty((n, 64), dtype=np.float64)
    if move_mode == "both":
        best_u = np.empty((n, 64), dtype=np.int32)
        for d_v in range(64):
            tot = cp + cc_arr[:, xor_tbl[d_v]]
            bu = tot.argmin(axis=1)
            best_u[:, d_v] = bu
            cost_d[:, d_v] = tot[np.arange(n), bu]
        bwp = (w7_by_u[best_u] ^ (car_p[:, None] << 6)).astype(np.uint8)
        bwc = (w7_by_u[best_u ^ np.arange(64)[None, :]] ^ (car_c[:, None] << 6)).astype(np.uint8)
    elif move_mode == "prev_only":
        uc = (xc & 63).astype(np.int32)
        for d_v in range(64):
            cost_d[:, d_v] = cp[np.arange(n), uc ^ d_v]
        bwp = (w7_by_u[uc[:, None] ^ np.arange(64)[None, :]] ^ (car_p[:, None] << 6)).astype(np.uint8)
        bwc = np.repeat(qc[:, None], 64, axis=1).astype(np.uint8)
    else:
        up = (xp & 63).astype(np.int32)
        for d_v in range(64):
            cost_d[:, d_v] = cc_arr[np.arange(n), up ^ d_v]
        bwp = np.repeat(qp[:, None], 64, axis=1).astype(np.uint8)
        bwc = (w7_by_u[up[:, None] ^ np.arange(64)[None, :]] ^ (car_c[:, None] << 6)).astype(np.uint8)

    inv_lut = _build_balanced_lut(kl)
    c_sf = cost_d[:, inv_lut]
    chosen_d = np.empty(n, dtype=np.int32)
    for h_i in range(H):
        lo, hi = 16 * h_i, min(n, 16 * (h_i + 1))
        s_h = int(c_sf[lo:hi].min(axis=2).sum(axis=0).argmin())
        blk_c = c_sf[lo:hi, s_h, :]
        if L == 15:
            f_ix = blk_c.argmin(axis=1)
        elif L == 14:
            f_ix = blk_c.argmin(axis=1) if h_i >= n_full else _dp_xor_group(blk_c, goal=0)
        elif L == 13:
            if h_i >= n_full:
                f_ix = blk_c.argmin(axis=1)
            else:
                f_ix = np.empty(16, dtype=np.int32)
                f_ix[0::2] = _dp_xor_group(blk_c[0::2], goal=0)
                f_ix[1::2] = _dp_xor_group(blk_c[1::2], goal=0)
        else:
            f_ix = blk_c.argmin(axis=1)
            for q_rows in QUADS:
                if int(q_rows.max()) < len(blk_c):
                    f_ix[q_rows] = _dp_xor_group(blk_c[q_rows], goal=0)
        chosen_d[lo:hi] = inv_lut[s_h, f_ix]
    ar = np.arange(n)
    return bwp[ar, chosen_d], bwc[ar, chosen_d]
def _labels_ghl(price, ix, k, rng):
    """Alternating minimization over common low truth table L[l] and per-bank high G[h]."""
    import numpy as np
    S = 1 << k
    z = np.arange(S)
    n = len(ix)
    low = rng.integers(0, S, size=16)
    high = np.zeros((n + 15) // 16, int)
    for it in range(3):
        part = np.zeros((len(high), S))
        for l in range(16):
            rows = ix[l::16]
            part[:len(rows)] += price[rows[:,None], z ^ low[l]]
        high = part.argmin(1)
        if it == 2:
            break
        part = np.zeros((16, S))
        for j, y in enumerate(high):
            rows = ix[j * 16 : j * 16 + 16]
            part[:len(rows)] += price[rows[:,None], z ^ y]
        low = part.argmin(1)
        low ^= low[0].copy()
    return (np.repeat(high, 16)[:n] ^ np.resize(low, n)).astype("u2")
def project_trellis_r2l(q, g_arr, h_arr, car_rows, nb: int, m: int, move_mode: str, seed: int = 4100):
    """Exact 30-bit trellis96.so projection on car5 with G[h]^L[l] syndrome!
    Supports move_mode='both' (paired 10-col) and move_mode='prev_only' (5-col B_{nb-1}, B_{nb} frozen!).
    """
    import numpy as np
    import codes

    A = len(q)
    k = 30 - m
    car_b = (car_rows << 6).astype(np.uint8)
    sl_p = slice((nb - 1) * 5, nb * 5)
    sl_c = slice(nb * 5, (nb + 1) * 5)
    sl_both = slice((nb - 1) * 5, (nb + 1) * 5)
    qp_zc = (q[:, sl_p] ^ car_b).astype(np.uint8)
    qc_zc = (q[:, sl_c] ^ car_b).astype(np.uint8)
    assert np.all((qp_zc >> 6) == ((qp_zc >> 5) & 1))
    assert np.all((qc_zc >> 6) == ((qc_zc >> 5) & 1))

    ar = np.arange(A)
    best = None
    for trial in range(4):
        t_seed = seed + 37 * nb + 101 * trial + 7 * m
        rng = np.random.default_rng(t_seed)
        if move_mode == "both":
            P = codes.masks(k, t_seed, paired=True)
            q_pair = np.hstack([qp_zc, qc_zc])
            price = codes.solve(q_pair, g_arr[:, sl_both], h_arr[:, sl_both], P, k, radius=14, floor=0.08)
            y = _labels_ghl(price, ar, k, rng)
            sc = float(price[ar, y].sum())
            if best is None or sc < best[0]:
                best = (sc, P, y, None)
        elif move_mode == "prev_only":
            P_half = codes.masks(k, t_seed, paired=False)
            curr_syn = codes.parity(qc_zc, P_half).astype(np.uint16)
            price_p = codes.solve(qp_zc, g_arr[:, sl_p], h_arr[:, sl_p], P_half, k, radius=14, floor=0.08)
            # price_delta[a, d] = price_p[a, d ^ curr_syn[a]] -> P_half*(qp^qc) == d!
            price_delta = price_p
            for i in range(0,A,32):
                ix = slice(i,i+32)
                price_delta[ix] = np.take_along_axis(price_p[ix], np.arange(1<<k,dtype=np.uint16)[None,:]^curr_syn[ix,None], axis=1)
            y_delta = _labels_ghl(price_delta, ar, k, rng)
            sc = float(price_delta[ar, y_delta].sum())
            if best is None or sc < best[0]:
                best = (sc, P_half, y_delta, curr_syn)
        else:
            raise ValueError(f"Unsupported trellis move_mode={move_mode}")

        from common import log
        log("race",nb=nb,m=m,seed=t_seed,score=sc,best=best[0],mode=move_mode)
        if move_mode=="both":del price
        else:del price_p,price_delta
    _, P_best, y_best, curr_syn = best
    q_out = q.copy()
    if move_mode == "both":
        q_pair = np.hstack([qp_zc, qc_zc])
        q_zc_new, _ = codes.solve(q_pair, g_arr[:, sl_both], h_arr[:, sl_both], P_best, k, y_best, radius=14, floor=0.08)
        q_out[:, sl_p] = (q_zc_new[:, :5] ^ car_b).astype(np.uint8)
        q_out[:, sl_c] = (q_zc_new[:, 5:] ^ car_b).astype(np.uint8)
    else:
        goal_p = (y_best ^ curr_syn).astype(np.uint16)
        qp_zc_new, _ = codes.solve(qp_zc, g_arr[:, sl_p], h_arr[:, sl_p], P_best, k, goal_p, radius=14, floor=0.08)
        assert np.array_equal(codes.parity(qp_zc_new ^ qc_zc, P_best), y_best)
        q_out[:, sl_p] = (qp_zc_new ^ car_b).astype(np.uint8)
    return q_out
def verify_layout_ranks(q, layout: dict):
    """Hard invariant check: every previously locked batch MUST preserve its M16 rank <= m."""
    from table import audit
    ranks = audit(q)["M16"]
    for b_idx, spec in layout.items():
        m_req = spec[1]
        if ranks[b_idx] > m_req:
            raise AssertionError(f"Rank regression on B{b_idx}: got {ranks[b_idx]} > {m_req}")
    return ranks
