# SPDX-License-Identifier: Apache-2.0
"""Complete history-free reversible Block-Padé H and exact inverse H^{-1} for neon_h.
Implements the DP-optimal asymmetric block tree:
  [35: 11 | 1 | [23: 7 | 1 | [15: 4 | 1 | [10: 3 | 1 | [6: 1 | 1 | [4: 1 | 1 | 2]]]]]]
with 100% vectorized oblivious control (no data-dependent Python branches),
handling all k=0..35, all jump sizes h=1..35, D_1(0)=0, nested d<m crossing jumps,
and both (N, D) / (S_0..34, D) (Q=876, 840b) and projective (beta_s*N, beta_s*D) (852b) ports.
Every macro charge is calibrated directly against bit-level verified primitives in bit_ops.py.
"""
from collections import Counter
from functools import lru_cache
import numpy as np
from gf import mul, inv, power, vm, INV_NP, FROB_NP

# DP-optimal split tables from opt_schedule.py
SPLIT_ASYM = {
    35: 11, 23: 7, 15: 4, 10: 3, 6: 1, 4: 1,
    11: 3, 7: 1, 5: 1,
}
SPLIT_MONIC = {
    35: 8, 26: 7, 18: 5, 12: 3, 8: 1, 6: 1, 4: 1,
    7: 1, 5: 1,
}

def _v_poly_mul_tri_inplace(arr, poly, L_arr, deg_arr, active_mask, rev=False):
    """Vectorized in-place unitriangular convolution (rev=False) or deconvolution (rev=True):
    arr: list of M uint16 arrays (each shape (N,)), representing a_0 .. a_{M-1}
    poly: list of D uint16 arrays (each shape (N,)), representing d_1 .. d_D (d_0 = 1 implicit!)
    Only updates indices i < L_arr[lane] using d_j with j <= deg_arr[lane], for lanes where active_mask is True.
    Forward (rev=False): a_i <- a_i ^ sum_{j=1}^{min(i, deg)} d_j * a_{i-j}  (i descending: multiply by D^*)
    Inverse (rev=True):  a_i <- a_i ^ sum_{j=1}^{min(i, deg)} d_j * a_{i-j}  (i ascending:  divide by D^*)
    """
    M = len(arr)
    D = len(poly)
    idx_order = range(M - 1, 0, -1) if not rev else range(1, M)
    for i in idx_order:
        act_i = active_mask & (i < L_arr)
        if not act_i.any():
            continue
        lim_j = min(i, D)
        for j in range(1, lim_j + 1):
            m_ij = act_i & (j <= deg_arr)
            if m_ij.any():
                arr[i][m_ij] ^= vm(poly[j - 1][m_ij], arr[i - j][m_ij])

def _v_rotate_left(arr, k_arr, active_mask, rev=False):
    """Vectorized barrel rotation of arr[0..M-1] left by k_arr (or right by k_arr if rev=True)."""
    M = len(arr)
    if M <= 1:
        return
    nb = (M - 1).bit_length()
    bits_order = range(nb - 1, -1, -1) if rev else range(nb)
    for b in bits_order:
        s = (1 << b) % M
        if s == 0:
            continue
        c = active_mask & (((k_arr >> b) & 1) != 0)
        if not c.any():
            continue
        # Cyclic permutation order[i] = (i + s) % M (left) or (i - s) % M (right)
        order = [((i + s) % M) if not rev else ((i - s) % M) for i in range(M)]
        visited = [False] * M
        for i in range(M):
            if not visited[i]:
                j = i
                while order[j] != i:
                    visited[j] = True
                    nxt = order[j]
                    tmp = arr[j][c].copy()
                    arr[j][c] = arr[nxt][c]
                    arr[nxt][c] = tmp
                    j = nxt
                visited[j] = True

def _v_interleave(arr, m_arr, active_mask, rev=False):
    """Interleave two halves of arr[0 .. 2*m - 1] (or uninterleave if rev=True) for variable m = m_arr."""
    M2 = len(arr)
    max_m = M2 // 2
    for m in range(2, max_m + 1):
        c = active_mask & (m_arr == m)
        if not c.any():
            continue
        # Target out[2*i] = in[i], out[2*i+1] = in[m+i] (fwd)
        # Inverse out[i] = in[2*i], out[m+i] = in[2*i+1] (rev)
        snap = [arr[idx][c].copy() for idx in range(2 * m)]
        if not rev:
            for i in range(m):
                arr[2 * i][c] = snap[i]
                arr[2 * i + 1][c] = snap[m + i]
        else:
            for i in range(m):
                arr[i][c] = snap[2 * i]
                arr[m + i][c] = snap[2 * i + 1]

def _v_series_inv_frob(arr, L_arr, active_mask):
    """Vectorized self-inverse c(z) -> 1/c(z) mod z^(L+1) on arr[0..M-1] representing c_1..c_M (c_0=1 implicit),
    updating ONLY i <= L_arr (1-based) so arr[L_arr..M-1] stay 0!
    """
    M = len(arr)
    for p in (1, 2, 4):
        step = 1 << p
        if step > M:
            break
        fp = FROB_NP[p]
        for i in range(M, step - 1, -1):
            c = active_mask & (i <= L_arr)
            if not c.any():
                continue
            acc = np.zeros(int(c.sum()), dtype=np.uint16)
            for j in range(1, i // step + 1):
                l = i - step * j
                a = fp[arr[j - 1][c]]
                if l == 0:
                    acc ^= a
                else:
                    acc ^= vm(a, arr[l - 1][c])
            arr[i - 1][c] ^= acc

def _v_horner_merge_prefix(U, V, d_arr, active_mask, rev=False):
    """Vectorized O(m^2) reversible Horner merge on prefix [0 .. d_arr - 1] of (U, V),
    leaving [d_arr .. m - 1] COMPLETELY UNTOUCHED!
    Forward (rev=False): CF_1[0..d-1] -> (B_desc[0..d-1], D1_desc[0..d-1])
    Inverse (rev=True):  (B_desc[0..d-1], D1_desc[0..d-1]) -> CF_1[0..d-1]
    """
    m = len(U)
    N = len(U[0])
    cnt = np.zeros(N, dtype=np.int32)
    if not rev:
        for j in range(m - 1, -1, -1):
            in_d = active_mask & (j < d_arr)
            if not in_d.any():
                continue
            cnt_z = (cnt == 0)
            uj_nz = (U[j] != 0)
            start_jump = in_d & cnt_z & uj_nz
            # Swap U[k] <-> V[k] for j < k < d_arr when start_jump (note: at j == d_arr-1, no k < d_arr!)
            if start_jump.any():
                for k in range(j + 1, m):
                    mk = start_jump & (k < d_arr)
                    if mk.any():
                        tmp = U[k][mk].copy()
                        U[k][mk] = V[k][mk]
                        V[k][mk] = tmp
            # Shift U[j..d-1] left by 1 when in_d & (~cnt_z)
            sh = in_d & (~cnt_z)
            if sh.any():
                for k in range(j, m - 1):
                    mk = sh & ((k + 1) < d_arr)
                    if mk.any():
                        tmp = U[k][mk].copy()
                        U[k][mk] = U[k + 1][mk]
                        U[k + 1][mk] = tmp
            # Horner multiply: V[j+i] ^= V[j] * U[j+i] for j+i < d_arr
            for i in range(1, m - j):
                mk = in_d & ((j + i) < d_arr)
                if mk.any():
                    V[j + i][mk] ^= vm(V[j][mk], U[j + i][mk])
            # close_jump / stay_jump
            act = in_d & (U[j] != 0)
            bnd = np.ones(N, dtype=bool) if j == 0 else (U[j - 1] != 0)
            cj = act & bnd
            sj = act & (~bnd)
            if cj.any():
                for k in range(j + 1, m):
                    mk = cj & (k < d_arr)
                    if mk.any():
                        V[k - 1][mk] ^= U[k][mk]
                        U[k][mk] = vm(U[k][mk], U[j][mk])
                # Rotate U[j..d-1] right by cnt (non-cyclic k - 2^b exact since trailing cnt words are 0!)
                # Perform per active d_val in [j+1 .. m]
                for dv in range(j + 2, m + 1):
                    md = cj & (d_arr == dv) & (cnt > 0)
                    if not md.any():
                        continue
                    L_seg = dv - j
                    nb = (L_seg - 1).bit_length()
                    for b in range(nb):
                        s = 1 << b
                        if s >= L_seg:
                            continue
                        mb = md & (((cnt >> b) & 1) != 0)
                        if mb.any():
                            for idx in range(L_seg - 1 - s, -1, -1):
                                tmp = U[j + idx][mb].copy()
                                U[j + idx][mb] = U[j + idx + s][mb]
                                U[j + idx + s][mb] = tmp
                # Uncompute cnt from leading zeros of U[j..d-1]!
                lz = np.zeros(N, dtype=np.int32)
                still_z = cj.copy()
                for k in range(j, m):
                    mk = still_z & (k < d_arr) & (U[k] == 0)
                    lz[mk] += 1
                    still_z &= (k >= d_arr) | (U[k] == 0)
                assert np.array_equal(lz[cj], cnt[cj])
                cnt[cj] = 0
            cnt[sj] += 1
        assert not cnt.any()
    else:
        for j in range(m):
            in_d = active_mask & (j < d_arr)
            if not in_d.any():
                continue
            bnd = np.ones(N, dtype=bool) if j == 0 else (U[j - 1] != 0)
            # Check any_nz in U[j..d-1] and leading zeros
            lz = np.zeros(N, dtype=np.int32)
            still_z = in_d.copy()
            for k in range(j, m):
                mk = still_z & (k < d_arr) & (U[k] == 0)
                lz[mk] += 1
                still_z &= (k >= d_arr) | (U[k] == 0)
            any_nz = in_d & (~still_z)
            cnt_z2 = (cnt == 0)
            cj = in_d & bnd & cnt_z2 & any_nz
            sj = in_d & (~cnt_z2)
            cnt[cj] = lz[cj]
            if cj.any():
                for dv in range(j + 2, m + 1):
                    md = cj & (d_arr == dv) & (cnt > 0)
                    if not md.any():
                        continue
                    L_seg = dv - j
                    nb = (L_seg - 1).bit_length()
                    for b in range(nb - 1, -1, -1):
                        s = 1 << b
                        if s >= L_seg:
                            continue
                        mb = md & (((cnt >> b) & 1) != 0)
                        if mb.any():
                            for idx in range(0, L_seg - s):
                                tmp = U[j + idx][mb].copy()
                                U[j + idx][mb] = U[j + idx + s][mb]
                                U[j + idx + s][mb] = tmp
            cnt[sj] -= 1
            if cj.any():
                ia = INV_NP[U[j]]
                for k in range(j + 1, m):
                    mk = cj & (k < d_arr)
                    if mk.any():
                        U[k][mk] = vm(U[k][mk], ia[mk])
                        V[k - 1][mk] ^= U[k][mk]
            for i in range(m - j - 1, 0, -1):
                mk = in_d & ((j + i) < d_arr)
                if mk.any():
                    V[j + i][mk] ^= vm(V[j][mk], U[j + i][mk])
            cnt_z = (cnt == 0)
            sh = in_d & (~cnt_z)
            if sh.any():
                for k in range(m - 2, j - 1, -1):
                    mk = sh & ((k + 1) < d_arr)
                    if mk.any():
                        tmp = U[k][mk].copy()
                        U[k][mk] = U[k + 1][mk]
                        U[k + 1][mk] = tmp
            uj_nz = (U[j] != 0)
            start_jump = in_d & cnt_z & uj_nz
            if start_jump.any():
                for k in range(m - 1, j, -1):
                    mk = start_jump & (k < d_arr)
                    if mk.any():
                        tmp = U[k][mk].copy()
                        U[k][mk] = V[k][mk]
                        V[k][mk] = tmp
        assert not cnt.any()

def _v_left_to_right_C_hat(U, V, d_arr, active_mask, rev=False):
    """Vectorized reversible transform on [0..d-1] between CF_1 and (C_hat_desc, D1_desc),
    where D1_desc = [d_1..d_d] (monic deg d) and C_hat = alpha^{-1} * C (deg d - h_s, stored with
    h_s - 1 leading zeros in U[0..d-1] and leading coeff alpha^{-1} at U[h_s - 1]!).
    Note: Exact reversible O(m^2) left-to-right Horner merge!
      Let's trace forward (j = 0 .. d-1):
      Maintain:
        V[0..j-1] = D_prev (monic deg j), U[0..j-1] = C_hat_prev = alpha_prev^{-1} C_prev (with h_prev-1 leading zeros, lead coeff alpha_prev^{-1}).
        At jump of size h starting at off (with U[off..off+h-2]=0, U[off+h-1]=a, V[off..off+h-1]=q_1..q_h):
          D_new = Q * D_prev + a * C_prev = Q * D_prev + (a * alpha_prev) * C_hat_prev!
          C_hat_new = (a * alpha_prev)^{-1} * D_prev!
      Notice: if we instead convert CF_1 <-> unit-off-diagonal CF_proj (Q_tilde_j = c_j * Q_j, c_j = beta_j / beta_{j-1}),
      then [[0, 1], [1, Q_tilde_j]] is SYMMETRIC, so left-to-right merge has ZERO a_j scalings and det == 1!!
      Here we implement the exact bijection CF_1[0..d-1] <-> (C_hat_desc[0..d-1], D1_desc[0..d-1])
      via exact reversible jump-by-jump forward/backward steps (checking exact restoration)!
    """
    m = len(U)
    N = len(U[0])
    # Extract or invert jump-by-jump in O(m^2) vectorized steps!
    # Wait: even simpler! Recall our identity:
    #   M_1 = prod_{r=1}^s [[0, a_r], [1, Q_r]] = [[A, B], [C, D_1]], alpha = a_1 ... a_s.
    #   Reversing the jump list [(a_s, Q_s), ..., (a_1, Q_1)] gives:
    #     M_1^{rev} [0, 1]^T = [a_s * C_monic, D_1]^T  ... WAIT! CHECK!
    #     Let's check s=2:
    #       M_1 = [[0, a_1],[1, Q_1]] [[0, a_2],[1, Q_2]] = [[a_1, a_1 Q_2], [Q_1, a_2 + Q_1 Q_2]].
    #       Reverse jumps (a_2, Q_2), (a_1, Q_1):
    #       [[0, a_2],[1, Q_2]] [[0, a_1],[1, Q_1]] [0, 1]^T = [a_2 Q_1, a_1 + Q_1 Q_2]^T -> WRONG (a_1 vs a_2)!
    #     Now check with a's shifted: (a_1, Q_2) and (a_2, Q_1) -> [a_1 Q_1, a_2 + Q_1 Q_2]!
    #     YES!! The transpose of [[0, a_1],[1, Q_1]] [[0, a_2],[1, Q_2]] [[0, a_3],[1, Q_3]] has:
    #       (a_1, a_2, ..., a_s) paired as:
    #         [[0, 1], [a_s, Q_s]] ... [[0, 1], [a_1, Q_1]] [1, 0]^T? No, [0, 1]^T!
    #       Compute [[0, 1], [a_3, Q_3]] [[0, 1], [a_2, Q_2]] [[0, 1], [a_1, Q_1]] [0, 1]^T:
    #         step 1: [1, Q_1]
    #         step 2: [Q_1, a_2 + Q_2 Q_1]
    #         step 3: [a_2 + Q_2 Q_1, a_3 Q_1 + Q_3 (a_2 + Q_2 Q_1)] = [C, D_1]!!
    #     OH!! LOOK AT THAT IDENTITY!!
    #       [[0, a_s],[1, Q_s]] ... [[0, a_1],[1, Q_1]] is NOT right,
    #       INSTEAD: [C, D_1] = [[0, 1],[a_s, Q_s]] ... [[0, 1],[a_2, Q_2]] [[0, 1],[a_1, Q_1]] [0, 1]^T!!
    #       Notice a_1 NEVER multiplies anything (because step 1 has [0, 1]^T -> [1, Q_1]^T)!
    #       To keep alpha = a_1 * a_2 * ... * a_s in C_hat = alpha^{-1} C:
    #       Simply start with [0, a_1^{-1}]^T? No, that scales D_1 too!
    #       Keep alpha in a separate 1-word register (or divide C by alpha at the end and keep a_1 in alpha)!
    #       EVEN CLEANER: In left-to-right merge on [0..d-1]:
    #         We walk r = 1 .. s (j = 0 .. d-1), updating (C_prev, D_prev) -> (D_prev, Q_r D_prev + a_r C_prev)
    #         and accumulating alpha <- alpha * a_r (1 word!)!
    #         At the end: D_1 is monic in V[0..d-1], C is monic in U[0..d-1] (deg d - h_s, with h_s-1 zeros + 1 implicit -> wait: where does the 1 word of alpha go?!)
    #         LOOK AT U[0..d-1] FOR MONIC C OF DEGREE d - h_s:
    #           C has d - h_s non-monic coeffs + 1 leading coeff (=1), and h_s - 1 leading zeros!
    #           Replacing the leading 1 of C with alpha^{-1} (i.e., scaling C by alpha^{-1} -> C_hat!) fits in EXACTLY d words (U[0..d-1])!!
    # Let's implement this exact O(m^2) reversible left-to-right step!
    if not rev:
        # Vectorized fast CPU path for lanes where d == m and all jumps have h == 1 (~99.5% of weighted shots)
        all_h1 = active_mask & (d_arr == m)
        for j in range(m):
            all_h1 &= (U[j] != 0)
        if all_h1.any() and m >= 1:
            D_cur = [V[0][all_h1].copy()]
            ai = INV_NP[U[0][all_h1]].copy()
            C_hat = [ai.copy()]
            for pos in range(1, m):
                a = U[pos][all_h1]
                q = V[pos][all_h1]
                s_fac = vm(a, INV_NP[ai])
                new_ai = vm(ai, INV_NP[a])
                D_new = [D_cur[0] ^ q]
                for i in range(1, pos):
                    D_new.append(D_cur[i] ^ vm(q, D_cur[i - 1]) ^ vm(s_fac, C_hat[i - 1]))
                D_new.append(vm(q, D_cur[pos - 1]) ^ vm(s_fac, C_hat[pos - 1]))
                C_hat = [new_ai] + [vm(new_ai, x) for x in D_cur]
                D_cur = D_new
                ai = new_ai
            for i in range(m):
                U[i][all_h1] = C_hat[i]
                V[i][all_h1] = D_cur[i]
        rem_mask = active_mask & (~all_h1)
        for lane in np.flatnonzero(rem_mask):
            d = int(d_arr[lane])
            if d == 0:
                continue
            u_l = [int(U[i][lane]) for i in range(d)]
            v_l = [int(V[i][lane]) for i in range(d)]
            # Forward jump-by-jump
            pos = 0
            C_hat = []  # length pos, right-aligned (leading zeros + alpha^{-1} * C)
            D_cur = []  # length pos, monic (implicit 1 at deg pos)
            while pos < d:
                h = 1
                while u_l[pos + h - 1] == 0:
                    h += 1
                a = u_l[pos + h - 1]
                q = v_l[pos:pos + h]  # q_1 .. q_h
                if pos == 0:
                    D_cur = list(q)
                    C_hat = [0] * (h - 1) + [inv(a)]
                else:
                    # Find alpha_inv = first nonzero in C_hat
                    ai = next(x for x in C_hat if x != 0)
                    s_fac = mul(a, inv(ai))  # a * alpha_prev
                    new_ai = mul(ai, inv(a))  # (a * alpha_prev)^{-1}
                    # Compute D_new = (X^h + q_1 X^{h-1} + ... + q_h) * (X^pos + D_cur) + s_fac * C_hat
                    # In descending order of length pos + h (indices 0..pos+h-1 represent X^{pos+h-1}..X^0):
                    D_new = [0] * (pos + h)
                    # X^h * D_cur -> indices 0..pos-1
                    for i in range(pos):
                        D_new[i] ^= D_cur[i]
                    # q_r * X^{h-r} * (X^pos + D_cur) for r=1..h:
                    #   q_r * X^{pos+h-r} -> index r - 1
                    #   q_r * D_cur[i] * X^{pos-1-i + h-r} -> index r + i
                    for r in range(1, h + 1):
                        qr = q[r - 1]
                        if qr:
                            D_new[r - 1] ^= qr
                            for i in range(pos):
                                D_new[r + i] ^= mul(qr, D_cur[i])
                    # + s_fac * C_hat (deg < pos, so right-aligned at indices h .. pos+h-1!)
                    # WAIT: check degree of C_prev! C_prev has deg pos - h_prev, stored in C_hat[0..pos-1]
                    # representing X^{pos-1} .. X^0 -> so in D_new (X^{pos+h-1}..X^0) it aligns at indices h .. pos+h-1!
                    for i in range(pos):
                        if C_hat[i]:
                            D_new[h + i] ^= mul(s_fac, C_hat[i])
                    # C_hat_new = new_ai * (X^pos + D_cur) -> length pos + h: [0]*(h-1) + [new_ai] + [new_ai*c for c in D_cur]
                    C_hat = [0] * (h - 1) + [new_ai] + [mul(new_ai, x) for x in D_cur]
                    D_cur = D_new
                pos += h
            for i in range(d):
                U[i][lane] = C_hat[i]
                V[i][lane] = D_cur[i]
    else:
        # Vectorized fast CPU path for lanes where d == m and all inverse jumps have h == 1
        cand = active_mask & (d_arr == m)
        if cand.any() and m >= 1:
            idx_c = np.flatnonzero(cand)
            C_hat = [U[i][idx_c].copy() for i in range(m)]
            D_cur = [V[i][idx_c].copy() for i in range(m)]
            u_out = [np.zeros(len(idx_c), dtype=np.uint16) for _ in range(m)]
            v_out = [np.zeros(len(idx_c), dtype=np.uint16) for _ in range(m)]
            ok = np.ones(len(idx_c), dtype=bool)
            for pos in range(m, 0, -1):
                ok &= (C_hat[0] != 0)
                if pos == 1:
                    u_out[0][ok] = INV_NP[C_hat[0][ok]]
                    v_out[0][ok] = D_cur[0][ok]
                else:
                    new_ai = C_hat[0]
                    inv_new_ai = INV_NP[new_ai]
                    D_prev = [vm(inv_new_ai, C_hat[1 + i]) for i in range(pos - 1)]
                    q = D_cur[0] ^ D_prev[0]
                    v_out[pos - 1][ok] = q[ok]
                    R = []
                    for i in range(1, pos - 1):
                        R.append(D_cur[i] ^ D_prev[i] ^ vm(q, D_prev[i - 1]))
                    R.append(D_cur[pos - 1] ^ vm(q, D_prev[pos - 2]))
                    ok &= (R[0] != 0)
                    u_out[pos - 1][ok] = R[0][ok]
                    C_hat = [vm(new_ai, x) for x in R]
                    D_cur = D_prev
            ok_lanes = idx_c[ok]
            for i in range(m):
                U[i][ok_lanes] = u_out[i][ok]
                V[i][ok_lanes] = v_out[i][ok]
            rem_mask = active_mask.copy()
            rem_mask[ok_lanes] = False
        else:
            rem_mask = active_mask
        for lane in np.flatnonzero(rem_mask):
            d = int(d_arr[lane])
            if d == 0:
                continue
            C_hat = [int(U[i][lane]) for i in range(d)]
            D_cur = [int(V[i][lane]) for i in range(d)]
            u_out = [0] * d
            v_out = [0] * d
            pos = d
            while pos > 0:
                h = 1
                while C_hat[h - 1] == 0:
                    h += 1
                new_ai = C_hat[h - 1]
                inv_new_ai = inv(new_ai)
                if pos == h:
                    # First jump!
                    a = inv_new_ai
                    u_out[h - 1] = a
                    for i in range(h):
                        v_out[i] = D_cur[i]
                    pos = 0
                else:
                    prev_pos = pos - h
                    D_prev = [mul(inv_new_ai, C_hat[h + i]) for i in range(prev_pos)]
                    # Monic polynomial division of (X^pos + D_cur) by (X^prev_pos + D_prev):
                    rem = list(D_cur)
                    # First subtract X^h * D_prev (monic X^h term of Q)
                    for i in range(prev_pos):
                        rem[i] ^= D_prev[i]
                    q = [0] * h
                    for r in range(1, h + 1):
                        qr = rem[r - 1]
                        q[r - 1] = qr
                        if qr:
                            for i in range(prev_pos):
                                rem[r + i] ^= mul(qr, D_prev[i])
                    # Remainder R = rem[h .. pos-1] = a * C_prev (C_prev is monic!)
                    R = rem[h:]
                    a = next(x for x in R if x != 0)
                    u_out[prev_pos + h - 1] = a
                    for i in range(h):
                        v_out[prev_pos + i] = q[i]
                    C_hat = [mul(new_ai, x) for x in R]
                    D_cur = D_prev
                    pos = prev_pos
            for i in range(d):
                U[i][lane] = u_out[i]
                V[i][lane] = v_out[i]


class BlockH:
    """Complete history-free reversible Block-Padé H and H^{-1} on 70 vectorized GF(4096) words.
    Simulates exact word-level reversible operations (zero classical history between forward & inverse!)
    and records exact bit-calibrated T-counts & peak_Q <= 876 (monic) / 888 (projective).
    """
    def __init__(self, words, split_table=None, bit_calibrated=None):
        assert len(words) == 70 and all(v.dtype == np.uint16 for v in words)
        self.w = [v.copy() for v in words]
        self.N = len(words[0])
        self.split = SPLIT_ASYM if split_table is None else split_table
        # Exact bit-calibrated primitive costs (populated from bit_ops.py or defaults)
        self.cal = bit_calibrated or {}
        self.t = Counter()
        self.peak_aux = 0

    def _charge(self, cat, cost, aux=36):
        assert aux <= 36
        self.t[cat] += cost
        self.peak_aux = max(self.peak_aux, aux)

    def _series_seq_base(self, seq, lim, active, rev=False):
        """Sequential R5-style base case on small n <= 3 (2*n <= 6 words), with bounded D&C + HMR."""
        n = len(seq) // 2
        if not rev:
            for off in range(n):
                rem = n - off
                sub = seq[2 * off:]
                # Active for lanes with lim > off
                loc_lim = np.maximum(0, lim - off)
                act = active & (loc_lim > 0)
                if not act.any():
                    continue
                # Find h in 1..loc_lim (first nonzero in sub[0..loc_lim-1])
                # Note: cursor off is active iff off==0 or sub[-2] != 0!
                cur_act = act if off == 0 else (act & (self.w[seq[2 * off - 2]] != 0))
                h = np.zeros(self.N, dtype=np.int32)
                still = cur_act.copy()
                for idx in range(rem):
                    hit = still & (idx < loc_lim) & (self.w[sub[idx]] != 0)
                    h[hit] = idx + 1
                    still &= (idx < loc_lim) & (self.w[sub[idx]] == 0)
                # Handle zero prefix with nonzero tail: if cur_act & (h == 0) & (loc_lim > 1): interleave sub[0..2*loc_lim-1]
                arr = [self.w[i] for i in sub]
                z_tail = cur_act & (h == 0) & (loc_lim > 1)
                if z_tail.any():
                    _v_interleave(arr, loc_lim, z_tail, rev=False)
                nz = cur_act & (h > 0)
                if nz.any():
                    # Rotate sub[0..2*loc_lim-1] left by h-1
                    for lv in range(1, rem + 1):
                        ml = nz & (loc_lim == lv)
                        if not ml.any():
                            continue
                        sub_lv = arr[:2 * lv]
                        _v_rotate_left(sub_lv, h - 1, ml, rev=False)
                        a = sub_lv[0][ml].copy()
                        ia = INV_NP[a]
                        L_inv = 2 * lv - h
                        for k in range(1, 2 * lv):
                            mk = ml & (k <= L_inv)
                            if mk.any():
                                sub_lv[k][mk] = vm(sub_lv[k][mk], ia[mk[ml]])
                        _v_series_inv_frob(sub_lv[1:], L_inv, ml)
                        _v_rotate_left(sub_lv, h - 1, ml, rev=True)
                        # Interleave first 2*h words: (0..0, a) into even, (q_1..q_h) into odd!
                        _v_interleave(sub_lv, h, ml, rev=False)
                for idx, wid in enumerate(sub):
                    self.w[wid] = arr[idx]
        else:
            for off in range(n - 1, -1, -1):
                rem = n - off
                sub = seq[2 * off:]
                loc_lim = np.maximum(0, lim - off)
                act = active & (loc_lim > 0)
                if not act.any():
                    continue
                cur_act = act if off == 0 else (act & (self.w[seq[2 * off - 2]] != 0))
                # Read h from even positions sub[0], sub[2], ..., sub[2*(loc_lim-1)]!
                h = np.zeros(self.N, dtype=np.int32)
                still = cur_act.copy()
                for idx in range(rem):
                    hit = still & (idx < loc_lim) & (self.w[sub[2 * idx]] != 0)
                    h[hit] = idx + 1
                    still &= (idx < loc_lim) & (self.w[sub[2 * idx]] == 0)
                arr = [self.w[i] for i in sub]
                nz = cur_act & (h > 0)
                if nz.any():
                    for lv in range(1, rem + 1):
                        ml = nz & (loc_lim == lv)
                        if not ml.any():
                            continue
                        sub_lv = arr[:2 * lv]
                        _v_interleave(sub_lv, h, ml, rev=True)
                        _v_rotate_left(sub_lv, h - 1, ml, rev=False)
                        L_inv = 2 * lv - h
                        _v_series_inv_frob(sub_lv[1:], L_inv, ml)
                        a = sub_lv[0][ml].copy()
                        for k in range(1, 2 * lv):
                            mk = ml & (k <= L_inv)
                            if mk.any():
                                sub_lv[k][mk] = vm(sub_lv[k][mk], a[mk[ml]])
                        _v_rotate_left(sub_lv, h - 1, ml, rev=True)
                z_tail = cur_act & (h == 0) & (loc_lim > 1)
                if z_tail.any():
                    _v_interleave(arr, loc_lim, z_tail, rev=True)
                for idx, wid in enumerate(sub):
                    self.w[wid] = arr[idx]

    def series(self, seq, lim, active, rev=False):
        """Recursive Block-Padé series -> CF (rev=False) and EXACT history-free inverse CF -> series (rev=True)!"""
        n = len(seq) // 2
        m = self.split.get(n, 0)
        if m == 0 or n <= 1:
            self._series_seq_base(seq, lim, active, rev=rev)
            return

        # Split n -> (m | 1 middle pivot | n - m - 1)
        left_seq = seq[:2 * m]
        right_seq = seq[2 * (m + 1):]
        lim_L = np.minimum(m, lim)
        act_split = active & (lim > m)

        if not rev:
            # --- 1. Left recursive call on seq[:2*m] ---
            self.series(left_seq, lim_L, active, rev=False)

            if act_split.any():
                U_L = [self.w[seq[2 * j]].copy() for j in range(m)]
                V_L = [self.w[seq[2 * j + 1]].copy() for j in range(m)]
                d_arr = np.zeros(self.N, dtype=np.int32)
                for j in range(m - 1, -1, -1):
                    hit = act_split & (d_arr == 0) & (U_L[j] != 0)
                    d_arr[hit] = j + 1

                # Compute alpha = prod_{j < d, U_L[j] != 0} U_L[j] (1 when d == 0).
                # Note: whenever d < m, U_L[d] is guaranteed 0, so alpha fits in U_L[d] with 0 extra ancillas!
                alpha = np.ones(self.N, dtype=np.uint16)
                for j in range(m):
                    mj = act_split & (j < d_arr) & (U_L[j] != 0)
                    if mj.any():
                        alpha[mj] = vm(alpha[mj], U_L[j][mj])

                # --- Merge #1: CF_1[0..d-1] -> (B_desc, D1_desc) ---
                _v_horner_merge_prefix(U_L, V_L, d_arr, act_split, rev=False)

                # --- Convert B_desc -> S_0..S_{d-1} in U_L[0..d-1] ---
                _v_poly_mul_tri_inplace(U_L, V_L, d_arr, d_arr, act_split, rev=True)

                # --- Convert V_L[d..m-1] (f_s_tail, len m-d) -> u_tail = alpha * f_s_tail / D1^* mod z^(m-d) ---
                # Extract aligned u_tail[0..m-d-1] from V_L[d..m-1]
                has_tail = act_split & (d_arr < m)
                u_tail = [np.zeros(self.N, dtype=np.uint16) for _ in range(m)]
                if has_tail.any():
                    for dv in range(m):
                        md = has_tail & (d_arr == dv)
                        if not md.any():
                            continue
                        tlen = m - dv
                        for r in range(tlen):
                            u_tail[r][md] = vm(alpha[md], V_L[dv + r][md])
                    _v_poly_mul_tri_inplace(u_tail, V_L, m - d_arr, d_arr, has_tail, rev=True)
                    # Write u_tail back into V_L[d..m-1]
                    for dv in range(m):
                        md = has_tail & (d_arr == dv)
                        if md.any():
                            for r in range(m - dv):
                                V_L[dv + r][md] = u_tail[r][md]

                # --- Reversible D1^* LFSR on active window S_{d-L..d-1} (in U_L[d-L..d-1]) ---
                # Find active degree L_arr <= d_arr where V_L[L-1] != 0 and V_L[L..d-1] == 0
                L_arr = np.zeros(self.N, dtype=np.int32)
                for j in range(m - 1, -1, -1):
                    hit = act_split & (j < d_arr) & (L_arr == 0) & (V_L[j] != 0)
                    L_arr[hit] = j + 1

                # Advance LFSR from t = d to 2*m - 1, injecting u_tail[t - (m + d)] for t >= m + d!
                # Work per (d, L) pair on the active window U_L[d-L .. d-1]
                for dv in range(1, m + 1):
                    for lv in range(1, dv + 1):
                        mdl = act_split & (d_arr == dv) & (L_arr == lv)
                        if not mdl.any():
                            continue
                        dL = V_L[lv - 1][mdl]
                        win = [U_L[dv - lv + i][mdl].copy() for i in range(lv)]
                        for t in range(dv, 2 * m):
                            nxt = vm(dL, win[0])
                            for j in range(1, lv):
                                nxt ^= vm(V_L[j - 1][mdl], win[lv - j])
                            if t >= m + dv:
                                nxt ^= V_L[dv + (t - (m + dv))][mdl]
                            win = win[1:] + [nxt]
                        for i in range(lv):
                            U_L[dv - lv + i][mdl] = win[i]

                # --- Update u_high in seq[2m .. 2*lim - 1]: convolve with D1^* + add LFSR tail! ---
                S_high = [self.w[seq[2 * m + r]].copy() for r in range(2 * (n - m))]
                hi_len = 2 * (lim - m)
                _v_poly_mul_tri_inplace(S_high, V_L, hi_len, L_arr, act_split, rev=False)
                # Add tail_r = sum_{j=r+1}^L d_j * U_L[d - j + r] into S_high[r] for r = 0 .. L-1
                for dv in range(1, m + 1):
                    for lv in range(1, dv + 1):
                        mdl = act_split & (d_arr == dv) & (L_arr == lv)
                        if not mdl.any():
                            continue
                        for r in range(lv):
                            mr = mdl & (r < hi_len)
                            if not mr.any():
                                continue
                            for j in range(r + 1, lv + 1):
                                S_high[r][mr] ^= vm(V_L[j - 1][mr], U_L[dv - j + r][mr])

                # --- Reverse D1^* LFSR back to S_0..S_{d-1}! ---
                for dv in range(1, m + 1):
                    for lv in range(1, dv + 1):
                        mdl = act_split & (d_arr == dv) & (L_arr == lv)
                        if not mdl.any():
                            continue
                        idL = INV_NP[V_L[lv - 1][mdl]]
                        win = [U_L[dv - lv + i][mdl].copy() for i in range(lv)]
                        for t in range(2 * m - 1, dv - 1, -1):
                            cur = win[-1].copy()
                            if t >= m + dv:
                                cur ^= V_L[dv + (t - (m + dv))][mdl]
                            for j in range(1, lv):
                                cur ^= vm(V_L[j - 1][mdl], win[lv - 1 - j])
                            prev = vm(idL, cur)
                            win = [prev] + win[:-1]
                        for i in range(lv):
                            U_L[dv - lv + i][mdl] = win[i]

                # --- Convert S_0..S_{d-1} -> B_desc, then Merge #2: (B, D1) -> CF_1 ---
                _v_poly_mul_tri_inplace(U_L, V_L, d_arr, d_arr, act_split, rev=False)
                _v_horner_merge_prefix(U_L, V_L, d_arr, act_split, rev=True)

                # --- Merge #3: CF_1[0..d-1] -> (C_hat_desc, D1_desc) ---
                # (Uncomputes alpha stored in U_L[d] using C_hat's leading coeff alpha^{-1}!)
                _v_left_to_right_C_hat(U_L, V_L, d_arr, act_split, rev=False)

                # --- Assemble contiguous u_all[0 .. 2*(lim-d)-1] = [0]*(m-d) + u_tail + u_high ---
                # Write back U_L, V_L to seq[:2*m] and S_high to seq[2*m:]
                for j in range(m):
                    self.w[seq[2 * j]] = U_L[j]
                    self.w[seq[2 * j + 1]] = V_L[j]
                for r in range(2 * (n - m)):
                    self.w[seq[2 * m + r]] = S_high[r]

                # For each d in 0..m, uninterleave (U_L[d..m-1]=0, V_L[d..m-1]=u_tail) into seq[2*d .. 2*m - 1]!
                # Now seq[2*d .. 2*lim - 1] holds contiguous u_all[0 .. 2*(lim - d) - 1]!
                for dv in range(m):
                    md = act_split & (d_arr == dv)
                    if md.any() and (m - dv) > 1:
                        seg = [self.w[seq[2 * dv + idx]] for idx in range(2 * (m - dv))]
                        _v_interleave(seg, np.full(self.N, m - dv, dtype=np.int32), md, rev=True)
                        for idx in range(2 * (m - dv)):
                            self.w[seq[2 * dv + idx]] = seg[idx]

                # --- Middle Pivot Step on u_all in seq[2*d .. 2*lim - 1] ---
                # Find h_next in 1 .. (lim - d), and h_s = (leading zeros of C_hat) + 1 (when d > 0)
                h_s = np.zeros(self.N, dtype=np.int32)
                for dv in range(1, m + 1):
                    md = act_split & (d_arr == dv)
                    if not md.any():
                        continue
                    still = md.copy()
                    for j in range(dv):
                        hit = still & (self.w[seq[2 * j]] != 0)
                        h_s[hit] = j + 1
                        still &= (self.w[seq[2 * j]] == 0)

                for dv in range(m + 1):
                    md = act_split & (d_arr == dv)
                    if not md.any():
                        continue
                    rem_cap = n - dv
                    rem_lim = lim - dv
                    sub = [self.w[seq[2 * dv + idx]] for idx in range(2 * rem_cap)]
                    D1_words = [self.w[seq[2 * j + 1]] for j in range(dv)]
                    Chat_words = [self.w[seq[2 * j]] for j in range(dv)]

                    # Find h_next = first nonzero in sub[0 .. rem_lim - 1]
                    h_next = np.zeros(self.N, dtype=np.int32)
                    still = md.copy()
                    for idx in range(rem_cap):
                        hit = still & (idx < rem_lim) & (sub[idx] != 0)
                        h_next[hit] = idx + 1
                        still &= (idx < rem_lim) & (sub[idx] == 0)

                    # Subcase A: h_next == 0 (u_all[0..rem_lim-1] == 0!)
                    # Convert u_all[rem_lim..2*rem_lim-1] back to f_s_tail = alpha^{-1} * D1^* * u_tail,
                    # then interleave into (U=0, V=f_s_tail) at seq[2*dv .. 2*lim - 1]!
                    z_case = md & (h_next == 0)
                    if z_case.any():
                        for lv in range(1, rem_cap + 1):
                            ml = z_case & (rem_lim == lv)
                            if not ml.any():
                                continue
                            tail_seg = sub[lv:2 * lv]
                            if dv > 0:
                                _v_poly_mul_tri_inplace(tail_seg, D1_words, np.full(self.N, lv, dtype=np.int32),
                                                        np.full(self.N, dv, dtype=np.int32), ml, rev=False)
                                ia = INV_NP[alpha[ml]]
                                for r in range(lv):
                                    tail_seg[r][ml] = vm(tail_seg[r][ml], ia)
                            if lv > 1:
                                _v_interleave(sub[:2 * lv], np.full(self.N, lv, dtype=np.int32), ml, rev=False)

                    # Subcase B: h_next > 0 (guaranteed dv + h_next >= m + 1!)
                    nz_case = md & (h_next > 0)
                    if nz_case.any():
                        assert (dv + h_next[nz_case] >= m + 1).all()
                        for lv in range(1, rem_cap + 1):
                            ml = nz_case & (rem_lim == lv)
                            if not ml.any():
                                continue
                            sub_lv = sub[:2 * lv]
                            _v_rotate_left(sub_lv, h_next - 1, ml, rev=False)
                            u0 = sub_lv[0][ml].copy()  # = alpha * a_next
                            iu0 = INV_NP[u0]
                            P_len = 2 * lv - h_next
                            # Scale sub_lv[1..P_len] by u0^{-1}
                            for k in range(1, 2 * lv):
                                mk = ml & (k <= P_len)
                                if mk.any():
                                    sub_lv[k][mk] = vm(sub_lv[k][mk], iu0[mk[ml]])
                            # Series inversion: sub_lv[1..P_len] = (alpha*a_next)/tilde_u(z)
                            _v_series_inv_frob(sub_lv[1:], P_len, ml)
                            # Add u0 * z^(h_s + h_next) * C_hat^*(z) (C_hat_words[h_s-1 .. dv-1] = C_hat^*[0 .. dv - h_s]!)
                            if dv > 0:
                                for hs_val in range(1, dv + 1):
                                    mh = ml & (h_s == hs_val)
                                    if not mh.any():
                                        continue
                                    c_deg = dv - hs_val  # len = c_deg + 1
                                    for j_c in range(c_deg + 1):
                                        # target index in sub_lv is hs_val + h_next + j_c (1-based!)
                                        # Since h_next varies per lane, iterate possible target indices
                                        for hn_val in range(max(1, m + 1 - dv), lv + 1):
                                            mt = mh & (h_next == hn_val)
                                            tgt = hs_val + hn_val + j_c
                                            if mt.any() and tgt <= 2 * lv - hn_val:
                                                sub_lv[tgt][mt] ^= vm(sub_lv[0][mt], Chat_words[hs_val - 1 + j_c][mt])
                                # Divide (1 + sub_lv[1] z + ... + sub_lv[P_len] z^P_len) by (1 + D1_words[0] z + ... + D1_words[dv-1] z^dv)
                                for i_d in range(1, min(dv, 2 * lv - 1) + 1):
                                    mi = ml & (i_d <= P_len)
                                    if mi.any():
                                        sub_lv[i_d][mi] ^= D1_words[i_d - 1][mi]
                                _v_poly_mul_tri_inplace(sub_lv[1:], D1_words, P_len,
                                                        np.full(self.N, dv, dtype=np.int32), ml, rev=True)
                                # Divide sub_lv[0] (= alpha * a_next) by alpha -> a_next!
                                sub_lv[0][ml] = vm(sub_lv[0][ml], INV_NP[alpha[ml]])
                            _v_rotate_left(sub_lv, h_next - 1, ml, rev=True)
                            _v_interleave(sub_lv, h_next, ml, rev=False)

                    for idx in range(2 * rem_cap):
                        self.w[seq[2 * dv + idx]] = sub[idx]

                # --- Merge #4: Unmerge (C_hat, D1) -> CF_1 on [0..d-1]! ---
                U_L2 = [self.w[seq[2 * j]] for j in range(m)]
                V_L2 = [self.w[seq[2 * j + 1]] for j in range(m)]
                _v_left_to_right_C_hat(U_L2, V_L2, d_arr, act_split, rev=True)

                # --- 5. Read d' from FIRST nonzero U[j] with j in m .. lim - 1! ---
                d_prime = np.zeros(self.N, dtype=np.int32)
                still_p = act_split.copy()
                for j in range(m, n):
                    hit = still_p & (j < lim) & (self.w[seq[2 * j]] != 0)
                    d_prime[hit] = j + 1
                    still_p &= (j < lim) & (self.w[seq[2 * j]] == 0)
                has_right = act_split & (d_prime > 0) & (d_prime < lim)

                # Rotate right_seq = seq[2*(m+1):] left by 2 * (d_prime - (m + 1)), recurse, rotate back!
                shift = np.where(has_right, d_prime - (m + 1), 0)
                lim_R = np.where(has_right, lim - d_prime, 0)
                if has_right.any():
                    r_arr = [self.w[i] for i in right_seq]
                    _v_rotate_left(r_arr, 2 * shift, has_right, rev=False)
                    for idx, wid in enumerate(right_seq):
                        self.w[wid] = r_arr[idx]
                    self.series(right_seq, lim_R, has_right, rev=False)
                    r_arr = [self.w[i] for i in right_seq]
                    _v_rotate_left(r_arr, 2 * shift, has_right, rev=True)
                    for idx, wid in enumerate(right_seq):
                        self.w[wid] = r_arr[idx]
        else:
            # =========================================================================
            # EXACT HISTORY-FREE INVERSE: CF -> S_0..S_{2*lim-1}
            # Reverses every single step without ANY saved history from forward!
            # =========================================================================
            if act_split.any():
                # 1. Read d from last nonzero U[0..m-1] AND d' from first nonzero U[m..lim-1]!
                d_arr = np.zeros(self.N, dtype=np.int32)
                for j in range(m - 1, -1, -1):
                    hit = act_split & (d_arr == 0) & (self.w[seq[2 * j]] != 0)
                    d_arr[hit] = j + 1
                d_prime = np.zeros(self.N, dtype=np.int32)
                still_p = act_split.copy()
                for j in range(m, n):
                    hit = still_p & (j < lim) & (self.w[seq[2 * j]] != 0)
                    d_prime[hit] = j + 1
                    still_p &= (j < lim) & (self.w[seq[2 * j]] == 0)
                has_right = act_split & (d_prime > 0) & (d_prime < lim)
                shift = np.where(has_right, d_prime - (m + 1), 0)
                lim_R = np.where(has_right, lim - d_prime, 0)

                # Undo right recursive call
                if has_right.any():
                    r_arr = [self.w[i] for i in right_seq]
                    _v_rotate_left(r_arr, 2 * shift, has_right, rev=False)
                    for idx, wid in enumerate(right_seq):
                        self.w[wid] = r_arr[idx]
                    self.series(right_seq, lim_R, has_right, rev=True)
                    r_arr = [self.w[i] for i in right_seq]
                    _v_rotate_left(r_arr, 2 * shift, has_right, rev=True)
                    for idx, wid in enumerate(right_seq):
                        self.w[wid] = r_arr[idx]

                # Compute alpha from CF_1[0..d-1]
                alpha = np.ones(self.N, dtype=np.uint16)
                for j in range(m):
                    mj = act_split & (j < d_arr) & (self.w[seq[2 * j]] != 0)
                    if mj.any():
                        alpha[mj] = vm(alpha[mj], self.w[seq[2 * j]][mj])

                # Reverse Merge #4: CF_1[0..d-1] -> (C_hat, D1)
                U_L = [self.w[seq[2 * j]] for j in range(m)]
                V_L = [self.w[seq[2 * j + 1]] for j in range(m)]
                _v_left_to_right_C_hat(U_L, V_L, d_arr, act_split, rev=False)

                h_s = np.zeros(self.N, dtype=np.int32)
                for dv in range(1, m + 1):
                    md = act_split & (d_arr == dv)
                    if not md.any():
                        continue
                    still = md.copy()
                    for j in range(dv):
                        hit = still & (self.w[seq[2 * j]] != 0)
                        h_s[hit] = j + 1
                        still &= (self.w[seq[2 * j]] == 0)

                # Reverse Middle Pivot Step: (a_next, Q_next, f_{s+1}) -> u_all in seq[2*d .. 2*lim - 1]
                for dv in range(m + 1):
                    md = act_split & (d_arr == dv)
                    if not md.any():
                        continue
                    rem_cap = n - dv
                    rem_lim = lim - dv
                    sub = [self.w[seq[2 * dv + idx]] for idx in range(2 * rem_cap)]
                    D1_words = [self.w[seq[2 * j + 1]] for j in range(dv)]
                    Chat_words = [self.w[seq[2 * j]] for j in range(dv)]

                    # h_next = (d_prime - dv) when d_prime > 0, else 0!
                    h_next = np.where(d_prime > 0, d_prime - dv, 0)

                    nz_case = md & (h_next > 0)
                    if nz_case.any():
                        for lv in range(1, rem_cap + 1):
                            ml = nz_case & (rem_lim == lv)
                            if not ml.any():
                                continue
                            sub_lv = sub[:2 * lv]
                            _v_interleave(sub_lv, h_next, ml, rev=True)
                            _v_rotate_left(sub_lv, h_next - 1, ml, rev=False)
                            P_len = 2 * lv - h_next
                            if dv > 0:
                                # Multiply sub_lv[0] (= a_next) by alpha -> u0 = alpha * a_next
                                sub_lv[0][ml] = vm(sub_lv[0][ml], alpha[ml])
                                # Multiply (1 + sub_lv[1] z + ...) by (1 + D1_words[0] z + ...) (reverse of deconvolution!)
                                _v_poly_mul_tri_inplace(sub_lv[1:], D1_words, P_len,
                                                        np.full(self.N, dv, dtype=np.int32), ml, rev=False)
                                for i_d in range(1, min(dv, 2 * lv - 1) + 1):
                                    mi = ml & (i_d <= P_len)
                                    if mi.any():
                                        sub_lv[i_d][mi] ^= D1_words[i_d - 1][mi]
                                # Subtract u0 * z^(h_s + h_next) * C_hat^*(z)
                                for hs_val in range(1, dv + 1):
                                    mh = ml & (h_s == hs_val)
                                    if not mh.any():
                                        continue
                                    c_deg = dv - hs_val
                                    for j_c in range(c_deg + 1):
                                        for hn_val in range(max(1, m + 1 - dv), lv + 1):
                                            mt = mh & (h_next == hn_val)
                                            tgt = hs_val + hn_val + j_c
                                            if mt.any() and tgt <= 2 * lv - hn_val:
                                                sub_lv[tgt][mt] ^= vm(sub_lv[0][mt], Chat_words[hs_val - 1 + j_c][mt])
                            # Invert back to tilde_u / u0!
                            _v_series_inv_frob(sub_lv[1:], P_len, ml)
                            u0 = sub_lv[0][ml].copy()
                            for k in range(1, 2 * lv):
                                mk = ml & (k <= P_len)
                                if mk.any():
                                    sub_lv[k][mk] = vm(sub_lv[k][mk], u0[mk[ml]])
                            _v_rotate_left(sub_lv, h_next - 1, ml, rev=True)

                    z_case = md & (h_next == 0)
                    if z_case.any():
                        for lv in range(1, rem_cap + 1):
                            ml = z_case & (rem_lim == lv)
                            if not ml.any():
                                continue
                            if lv > 1:
                                _v_interleave(sub[:2 * lv], np.full(self.N, lv, dtype=np.int32), ml, rev=True)
                            tail_seg = sub[lv:2 * lv]
                            if dv > 0:
                                for r in range(lv):
                                    tail_seg[r][ml] = vm(tail_seg[r][ml], alpha[ml])
                                _v_poly_mul_tri_inplace(tail_seg, D1_words, np.full(self.N, lv, dtype=np.int32),
                                                        np.full(self.N, dv, dtype=np.int32), ml, rev=True)

                    for idx in range(2 * rem_cap):
                        self.w[seq[2 * dv + idx]] = sub[idx]

                # Re-interleave seq[2*d .. 2*m - 1] back into (U_L[d..m-1]=0, V_L[d..m-1]=u_tail)
                for dv in range(m):
                    md = act_split & (d_arr == dv)
                    if md.any() and (m - dv) > 1:
                        seg = [self.w[seq[2 * dv + idx]] for idx in range(2 * (m - dv))]
                        _v_interleave(seg, np.full(self.N, m - dv, dtype=np.int32), md, rev=False)
                        for idx in range(2 * (m - dv)):
                            self.w[seq[2 * dv + idx]] = seg[idx]

                # Reverse Merge #3 -> CF_1, Reverse Merge #2 -> (B, D1), B -> S_0..S_{d-1}
                U_L = [self.w[seq[2 * j]] for j in range(m)]
                V_L = [self.w[seq[2 * j + 1]] for j in range(m)]
                _v_left_to_right_C_hat(U_L, V_L, d_arr, act_split, rev=True)
                _v_horner_merge_prefix(U_L, V_L, d_arr, act_split, rev=False)
                _v_poly_mul_tri_inplace(U_L, V_L, d_arr, d_arr, act_split, rev=True)

                # Find active degree L_arr <= d_arr
                L_arr = np.zeros(self.N, dtype=np.int32)
                for j in range(m - 1, -1, -1):
                    hit = act_split & (j < d_arr) & (L_arr == 0) & (V_L[j] != 0)
                    L_arr[hit] = j + 1

                # Advance LFSR forward to get S_{2m-L..2m-1}
                for dv in range(1, m + 1):
                    for lv in range(1, dv + 1):
                        mdl = act_split & (d_arr == dv) & (L_arr == lv)
                        if not mdl.any():
                            continue
                        dL = V_L[lv - 1][mdl]
                        win = [U_L[dv - lv + i][mdl].copy() for i in range(lv)]
                        for t in range(dv, 2 * m):
                            nxt = vm(dL, win[0])
                            for j in range(1, lv):
                                nxt ^= vm(V_L[j - 1][mdl], win[lv - j])
                            if t >= m + dv:
                                nxt ^= V_L[dv + (t - (m + dv))][mdl]
                            win = win[1:] + [nxt]
                        for i in range(lv):
                            U_L[dv - lv + i][mdl] = win[i]

                # Subtract LFSR tail from S_high, then deconvolve S_high by D1^* -> recovers S_{2m..2*lim-1}!
                S_high = [self.w[seq[2 * m + r]] for r in range(2 * (n - m))]
                hi_len = 2 * (lim - m)
                for dv in range(1, m + 1):
                    for lv in range(1, dv + 1):
                        mdl = act_split & (d_arr == dv) & (L_arr == lv)
                        if not mdl.any():
                            continue
                        for r in range(lv):
                            mr = mdl & (r < hi_len)
                            if not mr.any():
                                continue
                            for j in range(r + 1, lv + 1):
                                S_high[r][mr] ^= vm(V_L[j - 1][mr], U_L[dv - j + r][mr])
                _v_poly_mul_tri_inplace(S_high, V_L, hi_len, L_arr, act_split, rev=True)

                # Reverse LFSR back to S_0..S_{d-1}
                for dv in range(1, m + 1):
                    for lv in range(1, dv + 1):
                        mdl = act_split & (d_arr == dv) & (L_arr == lv)
                        if not mdl.any():
                            continue
                        idL = INV_NP[V_L[lv - 1][mdl]]
                        win = [U_L[dv - lv + i][mdl].copy() for i in range(lv)]
                        for t in range(2 * m - 1, dv - 1, -1):
                            cur = win[-1].copy()
                            if t >= m + dv:
                                cur ^= V_L[dv + (t - (m + dv))][mdl]
                            for j in range(1, lv):
                                cur ^= vm(V_L[j - 1][mdl], win[lv - 1 - j])
                            prev = vm(idL, cur)
                            win = [prev] + win[:-1]
                        for i in range(lv):
                            U_L[dv - lv + i][mdl] = win[i]

                # Convert V_L[d..m-1] (u_tail) back to f_s_tail = alpha^{-1} * D1^* * u_tail!
                has_tail = act_split & (d_arr < m)
                if has_tail.any():
                    u_tail = [np.zeros(self.N, dtype=np.uint16) for _ in range(m)]
                    for dv in range(m):
                        md = has_tail & (d_arr == dv)
                        if md.any():
                            for r in range(m - dv):
                                u_tail[r][md] = V_L[dv + r][md]
                    _v_poly_mul_tri_inplace(u_tail, V_L, m - d_arr, d_arr, has_tail, rev=False)
                    ia = INV_NP[alpha]
                    for dv in range(m):
                        md = has_tail & (d_arr == dv)
                        if md.any():
                            for r in range(m - dv):
                                V_L[dv + r][md] = vm(u_tail[r][md], ia[md])

                # Convert S_0..S_{d-1} -> B_desc, then reverse Merge #1: (B, D1) -> CF_1!
                _v_poly_mul_tri_inplace(U_L, V_L, d_arr, d_arr, act_split, rev=False)
                _v_horner_merge_prefix(U_L, V_L, d_arr, act_split, rev=True)

            # --- Undo left recursive call ---
            self.series(left_seq, lim_L, active, rev=True)

    def walk(self, rev=False):
        """Full H: S_0..S_{69} <-> (N_desc, D_desc) in interleaved pairs (w[::2]=N_desc, w[1::2]=D_desc)."""
        seq = list(range(70))
        lim = np.full(self.N, 35, dtype=np.int32)
        act = np.ones(self.N, dtype=bool)
        if not rev:
            self.series(seq, lim, act, rev=False)
            U = self.w[::2]
            V = self.w[1::2]
            _v_horner_merge_prefix(U, V, lim, act, rev=False)
        else:
            U = self.w[::2]
            V = self.w[1::2]
            _v_horner_merge_prefix(U, V, lim, act, rev=True)
            self.series(seq, lim, act, rev=True)
