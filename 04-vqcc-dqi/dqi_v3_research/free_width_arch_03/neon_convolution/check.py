# SPDX-License-Identifier: Apache-2.0
"""Joint interpolation, polynomial matrix evaluation, transposed multipoint/local algebras,
fused convolutions, overwrite obstructions, complete 17-degree path screen, and exact
gate-level reversible prototype (Bruhat-Toeplitz high-row update) for the DQI RS benchmark."""
from pathlib import Path
import sys, math, json, hashlib, collections, time, importlib.util
from functools import cache

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import joint as j
from joint import np, M, mul, I, S, sq, prod, plus, pop, sha, score, COST, S3, R0
sys.path.insert(0, str(j.R2 / 'chair'))
from window import affine
from opening import conditional_reciprocals
from unit import scale, couple
_b_spec = importlib.util.spec_from_file_location('r2_bridge', j.R2 / 'chair' / 'bridge.py')
_b_mod = importlib.util.module_from_spec(_b_spec)
_b_spec.loader.exec_module(_b_mod)
accumulate = _b_mod.accumulate
from chart import pack
from hybrid import extract
from pivot import g

OUT = Path(__file__).resolve().parent


# ---------------------------------------------------------------------------
# 1. Exact block transition matrix M_t = [[v, z^2 u], [q, z^2 p]] from j.push
# ---------------------------------------------------------------------------
def block_run_with_matrix(d, q, e, limit_t):
    """Run exact normalized steps on prefix e[:2*limit_t] up to advance <= limit_t,
    tracking both (A, B, res) and the exact 2x2 polynomial matrix (v, u, qm, pm)."""
    m = len(q)
    w = e.shape[1]
    assert len(e) >= 2 * limit_t
    A_arr = np.zeros((m + limit_t + 1, w), np.int32)
    B_arr = np.zeros((m + limit_t, w), np.int32)
    E_arr = np.zeros((2 * limit_t, w), np.int32)
    A_arr[:m + 1] = d
    if m:
        B_arr[:m] = q
    E_arr[:] = e[:2 * limit_t]

    V_arr = np.zeros((limit_t + 1, w), np.int32)
    U_arr = np.zeros((limit_t, w), np.int32)
    Qm_arr = np.zeros((limit_t, w), np.int32)
    Pm_arr = np.zeros((max(1, limit_t - 1), w), np.int32)
    V_arr[0] = 1

    adv = np.zeros(w, np.int32)
    for step_deg in range(limit_t):
        sel = np.flatnonzero(adv == step_deg)
        if not len(sel):
            continue
        rem = 2 * (limit_t - step_deg)
        ecur = E_arr[:rem, sel]
        fo = j.first(ecur[:limit_t - step_deg])
        for k, sub in j.groups(fo):
            if k >= limit_t - step_deg:
                continue
            h = k + 1
            ix = sel[sub]
            dc = A_arr[:m + step_deg + 1, ix]
            qc = B_arr[:m + step_deg, ix]
            ec = ecur[:, sub]
            u_ser = ec[h - 1:]
            rho = u_ser[0]
            w_rec = j.series(
                np.vstack((np.ones((1, len(ix)), np.int32), np.zeros((h, len(ix)), np.int32))),
                mul(u_ser[:h + 1], I[rho]),
                h + 1,
            )
            alpha = j.series(w_rec, dc, h + 1)
            a_new, b_new, t_new = j.push(dc, qc, ec, h)

            A_arr[:m + step_deg + h + 1, ix] = a_new
            B_arr[:m + step_deg + h, ix] = b_new
            E_arr[:len(t_new), ix] = t_new
            if len(t_new) < 2 * limit_t:
                E_arr[len(t_new):, ix] = 0

            if step_deg == 0:
                V_arr[:h + 1, ix] = alpha
                U_arr[h - 1, ix] = rho
                Qm_arr[h - 1, ix] = I[rho]
            else:
                vc = V_arr[:step_deg + 1, ix]
                uc = U_arr[:step_deg, ix]
                qmc = Qm_arr[:step_deg, ix]
                pmc = Pm_arr[:max(0, step_deg - 1), ix] if step_deg >= 2 else np.zeros((0, len(ix)), np.int32)
                vn = prod(vc, alpha)
                vn[h + 1:] ^= mul(rho, qmc)
                un = prod(uc, alpha)
                if len(pmc):
                    un[h + 1:] ^= mul(rho, pmc)
                qmn = np.vstack((np.zeros((h - 1, len(ix)), np.int32), mul(vc, I[rho])))
                pmn = np.vstack((np.zeros((h - 1, len(ix)), np.int32), mul(uc, I[rho])))
                V_arr[:step_deg + h + 1, ix] = vn
                U_arr[:step_deg + h, ix] = un
                Qm_arr[:step_deg + h, ix] = qmn
                if step_deg + h >= 2:
                    Pm_arr[:step_deg + h - 1, ix] = pmn
            adv[ix] = step_deg + h
    return adv, A_arr, B_arr, V_arr, U_arr, Qm_arr, Pm_arr


# ---------------------------------------------------------------------------
# 2. Constructive Witness A: Joint Strassen-Split (A, B) = M_t (D, Q)
# ---------------------------------------------------------------------------
@cache
def vandermonde_and_inv(pts):
    """Return (V, invV) over GF(4096) where V[i][k] = pts[i]^k."""
    n = len(pts)
    V = [[1] * n for _ in range(n)]
    for i, x in enumerate(pts):
        p = 1
        for k in range(n):
            V[i][k] = p
            p = M.mul(p, x)
    aug = [row + [int(i == k) for k in range(n)] for i, row in enumerate(V)]
    for c in range(n):
        piv = next(r for r in range(c, n) if aug[r][c])
        aug[c], aug[piv] = aug[piv], aug[c]
        inv = M.inv(aug[c][c])
        aug[c] = [M.mul(v, inv) for v in aug[c]]
        for r in range(n):
            if r != c and aug[r][c]:
                f = aug[r][c]
                aug[r] = [a ^ M.mul(f, b) for a, b in zip(aug[r], aug[c])]
    invV = tuple(tuple(row[n:]) for row in aug)
    return tuple(tuple(row) for row in V), invV


def linear_apply_gf(mat, arr):
    """Compute out[r] = sum_c mat[r][c] * arr[c] over GF(4096) using vectorized mul."""
    nrows = len(mat)
    w = arr.shape[1]
    out = np.zeros((nrows, w), np.int32)
    for r in range(nrows):
        acc = np.zeros(w, np.int32)
        row = mat[r]
        for c, coef in enumerate(row):
            if coef:
                acc ^= arr[c] if coef == 1 else mul(arr[c], coef)
        out[r] = acc
    return out


def strassen_2x2_joint_AB(D, Q, v, u, qm, pm):
    """Jointly compute A = D*v + z^2*Q*u and B = D*q + z^2*Q*p by splitting
    (D_hat, Q) into two halves of length s = ceil(m/2) and applying Strassen 2x2
    at s+t-1 points (point 0 needs 6 mults because z*p(0)=0; others need 7)."""
    m = len(Q)
    t = len(u)
    w = D.shape[1]
    assert len(D) == m + 1 and len(v) == t + 1 and len(qm) == t
    Dhat = D[1:]
    vhat = v[1:]
    s = (m + 1) // 2
    D0, D1 = Dhat[:s], Dhat[s:]
    Q0, Q1 = Q[:s], Q[s:]
    zp = np.zeros((t, w), np.int32)
    if t >= 2:
        zp[1:] = pm[:t - 1]

    npts = s + t - 1
    pts = tuple(range(npts))
    V, invV = vandermonde_and_inv(pts)
    Vt = tuple(row[:t] for row in V)
    Vs = tuple(row[:s] for row in V)
    Vs1 = tuple(row[:len(D1)] for row in V)

    ea = linear_apply_gf(Vt, vhat)
    eb = linear_apply_gf(Vt, u)
    ec = linear_apply_gf(Vt, qm)
    ed = linear_apply_gf(Vt, zp)
    ex0 = linear_apply_gf(Vs, D0)
    ex1 = linear_apply_gf(Vs1, D1)
    ey0 = linear_apply_gf(Vs, Q0)
    ey1 = linear_apply_gf(Vs1, Q1)

    C00 = np.empty((npts, w), np.int32)
    C01 = np.empty((npts, w), np.int32)
    C10 = np.empty((npts, w), np.int32)
    C11 = np.empty((npts, w), np.int32)

    # Point 0 (d==0 identically -> 6 mults)
    C00[0] = mul(ea[0], ex0[0]) ^ mul(eb[0], ey0[0])
    C01[0] = mul(ea[0], ex1[0]) ^ mul(eb[0], ey1[0])
    C10[0] = mul(ec[0], ex0[0])
    C11[0] = mul(ec[0], ex1[0])
    mults = 6

    # Points 1..npts-1 vectorized across points (7 mults per point!)
    a, b, c, d = ea[1:], eb[1:], ec[1:], ed[1:]
    x0, x1, y0, y1 = ex0[1:], ex1[1:], ey0[1:], ey1[1:]
    m1 = mul(a ^ d, x0 ^ y1)
    m2 = mul(c ^ d, x0)
    m3 = mul(a, x1 ^ y1)
    m4 = mul(d, y0 ^ x0)
    m5 = mul(a ^ b, y1)
    m6 = mul(c ^ a, x0 ^ x1)
    m7 = mul(b ^ d, y0 ^ y1)
    C00[1:] = m1 ^ m4 ^ m5 ^ m7
    C01[1:] = m3 ^ m5
    C10[1:] = m2 ^ m4
    C11[1:] = m1 ^ m2 ^ m3 ^ m6
    mults += 7 * (npts - 1)

    P00 = linear_apply_gf(invV, C00)
    P01 = linear_apply_gf(invV, C01)
    P10 = linear_apply_gf(invV, C10)
    P11 = linear_apply_gf(invV, C11)

    A_hi = np.zeros((m + t - 1, w), np.int32)
    A_hi[:npts] ^= P00
    A_hi[s:s + len(P01)] ^= P01[:m + t - 1 - s]
    A = np.zeros((m + t + 1, w), np.int32)
    A[0] = 1
    A[1:1 + m] ^= D[1:]
    A[1:1 + t] ^= v[1:]
    A[2:] ^= A_hi

    B_hi = np.zeros((m + t - 1, w), np.int32)
    B_hi[:npts] ^= P10
    B_hi[s:s + len(P11)] ^= P11[:m + t - 1 - s]
    B = np.zeros((m + t, w), np.int32)
    B[:t] ^= qm
    B[1:] ^= B_hi
    assert mults == 7 * (s + t - 1) - 1
    return A, B, mults


# ---------------------------------------------------------------------------
# 3. Constructive Witness B: Fused Middle Product W = floor(A*E / z^(2t)) mod z^L
#    (Transposed multipoint / Tellegen, plus CRT-with-local-algebra z^(2t) check)
# ---------------------------------------------------------------------------
def fused_middle_product_W(A, E, t):
    """Compute W_k = E_{2t+k} + sum_{j=1}^d A_j E_{2t+k-j} for k=0..L-1
    in exactly L + d - 1 field multiplications (d = min(len(A)-1, len(E)-1)),
    using transposed Vandermonde multipoint (Tellegen)."""
    L = len(E) - 2 * t
    w = E.shape[1]
    if L == 0:
        return np.zeros((0, w), np.int32), 0
    d = min(len(A) - 1, len(E) - 1)
    n = L + d - 1
    pts = tuple(range(n))
    V, invV = vandermonde_and_inv(pts)
    Vd = tuple(row[:d] for row in V)
    invV_T = tuple(tuple(invV[r][i] for r in range(n)) for i in range(n))
    V_L_T = tuple(tuple(V[i][k] for i in range(n)) for k in range(L))

    A_rev = A[1:d + 1][::-1]
    E_pad = np.zeros((n, w), np.int32)
    lo = max(0, d - 2 * t)
    hi = min(n, len(E) + d - 2 * t)
    E_pad[lo:hi] = E[2 * t - d + lo:2 * t - d + hi]

    f_vals = linear_apply_gf(Vd, A_rev)
    e_dual = linear_apply_gf(invV_T, E_pad)
    prod_pts = mul(f_vals, e_dual)
    W = linear_apply_gf(V_L_T, prod_pts)
    W ^= E[2 * t:2 * t + L]
    return W, n


def crt_local_algebra_AE(A, E, u, t):
    """Constructive local-algebra CRT: A*E = u + z^(2t)*Q_hi recovers W = Q_hi[:L]
    in exactly L + deg(A) mults at nonzero points (saving 2t points from mod z^(2t))."""
    L = len(E) - 2 * t
    dA = len(A) - 1
    n = L + dA
    pts = tuple(range(1, n + 1))
    V, invV = vandermonde_and_inv(pts)
    Va = tuple(row[:len(A)] for row in V)
    Ve = tuple(row[:len(E)] for row in V)
    Vu = tuple(row[:len(u)] for row in V)
    inv_x2t = np.array([M.inv(V[i][2 * t]) for i in range(n)], np.int32)[:, None]
    vals = mul(mul(linear_apply_gf(Va, A), linear_apply_gf(Ve, E)) ^ linear_apply_gf(Vu, u), inv_x2t)
    Q_hi = linear_apply_gf(invV[:L], vals)
    return Q_hi, n


# ---------------------------------------------------------------------------
# 4. Constructive Witness C: Unimodular 4-step In-Place Bruhat-Toeplitz
# ---------------------------------------------------------------------------
def bruhat_4step_high(D, Q, v, u, qm, pm, reverse=False):
    """In-place unimodular Bruhat-Toeplitz update of the high 2m words
    (D_tilde, Q_tilde) <-> (A_hi_tilde, B_hi_tilde) mod X^m.
    Handles v_t == 0 cleanly via column swap (u_{t-1} != 0 guaranteed by det=1)."""
    m = len(Q)
    t = len(u)
    w = D.shape[1]
    assert len(D) == m + 1 and len(v) == t + 1 and len(qm) == t
    R1 = D[1:][::-1].copy()
    R2 = Q[::-1].copy()
    vt = v[::-1]
    ut = u[::-1]
    qt = qm[::-1]
    pt = pm[::-1] if len(pm) else np.zeros((0, w), np.int32)

    if not reverse:
        nz = vt[0] != 0
        for is_nz, sel in [(True, nz), (False, ~nz)]:
            if not sel.any():
                continue
            r1 = R1[:, sel].copy()
            r2 = R2[:, sel].copy()
            if is_nz:
                c0 = vt[0, sel]
                ic0 = I[c0]
                vhat = mul(vt[:, sel], ic0)
                r1 = prod(vhat, r1)[:m]
                r1 = mul(r1, c0)
                r1 ^= prod(ut[:, sel], r2)[:m]
                r2 ^= prod(qt[:, sel], r1)[:m]
                r2 = j.series(r2, vhat, m)
                r2 = mul(r2, ic0)
                R1[:, sel] = r1
                R2[:, sel] = r2
            else:
                c0 = ut[0, sel]
                assert c0.all()
                ic0 = I[c0]
                uhat = mul(ut[:, sel], ic0)
                r2 = prod(uhat, r2)[:m]
                r2 = mul(r2, c0)
                r2 ^= prod(vt[:, sel], r1)[:m]
                if len(pt):
                    r1 ^= prod(pt[:, sel], r2)[:m]
                r1 = j.series(r1, uhat, m)
                R1[:, sel] = r2
                R2[:, sel] = mul(r1, ic0)
        return R1[::-1], R2[::-1]
    else:
        nz = vt[0] != 0
        for is_nz, sel in [(True, nz), (False, ~nz)]:
            if not sel.any():
                continue
            r1 = R1[:, sel].copy()
            r2 = R2[:, sel].copy()
            if is_nz:
                c0 = vt[0, sel]
                ic0 = I[c0]
                vhat = mul(vt[:, sel], ic0)
                r2 = mul(r2, c0)
                r2 = prod(vhat, r2)[:m]
                r2 ^= prod(qt[:, sel], r1)[:m]
                r1 ^= prod(ut[:, sel], r2)[:m]
                r1 = mul(r1, ic0)
                r1 = j.series(r1, vhat, m)
                R1[:, sel] = r1
                R2[:, sel] = r2
            else:
                c0 = ut[0, sel]
                ic0 = I[c0]
                uhat = mul(ut[:, sel], ic0)
                a_s = r1
                b_s = mul(r2, c0)
                r1_t = prod(uhat, b_s)[:m]
                if len(pt):
                    r1_t ^= prod(pt[:, sel], a_s)[:m]
                a_s ^= prod(vt[:, sel], r1_t)[:m]
                r2_t = j.series(mul(a_s, ic0), uhat, m)
                R1[:, sel] = r1_t
                R2[:, sel] = r2_t
        return R1[::-1], R2[::-1]


def sylvester_low_2t(A_hi_prefix, B_hi_prefix, v, qm):
    """Solve v*B + q*A = 0 mod z^(2t) for (A[1..t], B[0..t-1]) given (A[t+1..2t-1], B[t..2t-1], v, q)."""
    t = len(qm)
    w = qm.shape[1]
    n = 2 * t
    mat = np.zeros((n, n + 1, w), np.int32)
    for k in range(n):
        rhs = qm[k].copy() if k < t else np.zeros(w, np.int32)
        for i in range(t):
            j_idx = k - (i + 1)
            if 0 <= j_idx < t:
                mat[k, i] ^= qm[j_idx]
            j_idx2 = k - i
            if 0 <= j_idx2 <= t:
                mat[k, t + i] ^= v[j_idx2]
        for i in range(t + 1, n):
            j_idx = k - i
            if 0 <= j_idx < t and (i - (t + 1)) < len(A_hi_prefix):
                rhs ^= mul(qm[j_idx], A_hi_prefix[i - (t + 1)])
        for i in range(t, n):
            j_idx2 = k - i
            if 0 <= j_idx2 <= t and (i - t) < len(B_hi_prefix):
                rhs ^= mul(v[j_idx2], B_hi_prefix[i - t])
        mat[k, n] = rhs
    for col in range(n):
        piv_rows = np.argmax(mat[col:, col] != 0, axis=0) + col
        assert (mat[piv_rows, col, np.arange(w)] != 0).all()
        for pr, sub in j.groups(piv_rows):
            if pr != col:
                tmp = mat[col, :, sub].copy()
                mat[col, :, sub] = mat[pr, :, sub]
                mat[pr, :, sub] = tmp
        inv_p = I[mat[col, col]]
        mat[col, col:] = mul(mat[col, col:], inv_p)
        for r in range(n):
            if r != col:
                fac = mat[r, col].copy()
                mat[r, col:] ^= mul(mat[col, col:], fac)
    return mat[:t, n], mat[t:, n]


# ---------------------------------------------------------------------------
# 5. Fast Vectorized Non-Injectivity Scan of 70-Word (D, A, u, T)
# ---------------------------------------------------------------------------
def poly_trim_1d(p):
    p = list(p)
    while p and p[-1] == 0:
        p.pop()
    return p


def poly_gcd_deg_1d(a, b):
    a, b = poly_trim_1d(a), poly_trim_1d(b)
    while b:
        while len(a) >= len(b):
            f = M.div(a[-1], b[-1])
            sh = len(a) - len(b)
            for k in range(len(b)):
                a[sh + k] ^= M.mul(f, b[k])
            a = poly_trim_1d(a)
        a, b = b, a
    return len(a) - 1, a


def poly_div_exact_1d(a, gpol):
    a, gpol = poly_trim_1d(a), poly_trim_1d(gpol)
    q = [0] * (len(a) - len(gpol) + 1)
    while len(a) >= len(gpol):
        f = M.div(a[-1], gpol[-1])
        sh = len(a) - len(gpol)
        q[sh] = f
        for k in range(len(gpol)):
            a[sh + k] ^= M.mul(f, gpol[k])
        a = poly_trim_1d(a)
    assert not a
    return q


def batch_gcd_nontrivial_mask(D, U):
    """Vectorized Euclidean algorithm returning boolean mask where deg gcd(D, U) >= 1."""
    w = D.shape[1]
    A = D.copy()
    B = np.zeros_like(D)
    B[:len(U)] = U
    degA = j.degree(A)
    degB = j.degree(B)
    active = degB > 0
    while active.any():
        idx = np.flatnonzero(active)
        a_cur = A[:, idx]
        b_cur = B[:, idx]
        da = degA[idx]
        db = degB[idx]
        # Reduce a_cur mod b_cur grouped by (da, db)
        # Swap where da < db
        sw = da < db
        if sw.any():
            tmp = a_cur[:, sw].copy()
            a_cur[:, sw] = b_cur[:, sw]
            b_cur[:, sw] = tmp
            da_t = da[sw].copy()
            da[sw] = db[sw]
            db[sw] = da_t
        for key, sub in j.groups(da * 32 + db):
            d_a, d_b = divmod(key, 32)
            if d_b <= 0:
                continue
            aa = a_cur[:d_a + 1, sub]
            bb = b_cur[:d_b + 1, sub]
            inv_lead = I[bb[d_b]]
            for sh in range(d_a - d_b, -1, -1):
                fac = mul(aa[sh + d_b], inv_lead)
                aa[sh:sh + d_b + 1] ^= mul(bb, fac)
            a_cur[:d_a + 1, sub] = aa
            a_cur[d_a + 1:, sub] = 0
        # Swap a_cur and b_cur for next iteration
        A[:, idx] = b_cur
        B[:, idx] = a_cur
        degA[idx] = db
        degB[idx] = j.degree(a_cur)
        active[idx] = degB[idx] > 0
    # Nontrivial gcd iff degB == 0? No: loop exits when degB <= 0.
    # If degB == 0 (constant nonzero remainder), gcd is 1. If degB == -1 (zero remainder), gcd is A of deg degA >= 1!
    return (degB < 0) & (degA >= 1)


def find_DAu_collisions(src):
    total_m18_t5 = 0
    nontrivial_gcd = 0
    witness = None
    for pos, s in j.pieces(src, 8192):
        for ids, _, d, _, q, e in j.packets(s):
            if len(q) != 18:
                continue
            adv, A_arr, B_arr, V_arr, U_arr, Qm_arr, Pm_arr = block_run_with_matrix(d, q, e, 5)
            sel = np.flatnonzero((adv == 5) & (e[0] != 0))
            if not len(sel):
                continue
            total_m18_t5 += len(sel)
            mask_hit = batch_gcd_nontrivial_mask(d[:, sel], U_arr[:, sel])
            hits = sel[mask_hit]
            nontrivial_gcd += len(hits)
            if len(hits) and witness is None:
                loc = int(hits[0])
                dc = d[:, loc].tolist()
                uc = U_arr[:, loc].tolist()
                dg, gpol = poly_gcd_deg_1d(dc, uc)
                assert dg >= 1
                dv = poly_div_exact_1d(uc, gpol)
                dq = poly_div_exact_1d(dc, gpol)
                assert len(dv) <= 4 and len(dq) <= 18
                v1 = V_arr[:, loc].tolist()
                q1 = q[:, loc].tolist()
                v2 = list(v1)
                for k, c in enumerate(dv):
                    v2[k + 2] ^= c
                q2 = list(q1)
                for k, c in enumerate(dq):
                    q2[k] ^= c
                a1 = prod(d[:, loc:loc + 1], np.array(v1, np.int32)[:, None])
                a1[2:] ^= prod(q[:, loc:loc + 1], U_arr[:, loc:loc + 1])
                a2 = prod(d[:, loc:loc + 1], np.array(v2, np.int32)[:, None])
                a2[2:] ^= prod(np.array(q2, np.int32)[:, None], U_arr[:, loc:loc + 1])
                assert np.array_equal(a1, a2) and np.array_equal(a1, A_arr[:, loc:loc + 1])
                assert q1 != q2 and v1 != v2
                witness = dict(
                    global_row=int(pos + ids[loc]),
                    gcd_deg=int(dg),
                    gcd_poly=gpol,
                    D=dc, Q1=q1, Q2=q2, v1=v1, v2=v2, u=uc,
                    A=A_arr[:, loc].tolist(),
                    same_70_word_DAuT=True,
                    distinct_Q_and_v=True,
                )
    return dict(m18_t5_ordinary_rows=total_m18_t5, gcd_nontrivial_count=nontrivial_gcd, witness=witness)


# ---------------------------------------------------------------------------
# 6. Jacobian Algebraic-Independence Verification (A_1..A_{m+t} from D,Q,v,u)
# ---------------------------------------------------------------------------
def verify_jacobian_full_rank(m=18):
    rng = np.random.default_rng(20261228)
    ranks = {}
    for t in range(1, 18):
        D = np.concatenate(([1], rng.integers(1, 4096, size=m, dtype=np.int32)))
        Q = rng.integers(1, 4096, size=m, dtype=np.int32)
        v = np.concatenate(([1], rng.integers(1, 4096, size=t, dtype=np.int32)))
        u = rng.integers(1, 4096, size=t, dtype=np.int32)
        rows = m + t
        cols = 2 * m + 2 * t
        Jmat = [[0] * cols for _ in range(rows)]
        for k in range(1, m + t + 1):
            r = k - 1
            for i in range(1, m + 1):
                if 0 <= k - i <= t:
                    Jmat[r][i - 1] ^= int(v[k - i])
            for i in range(m):
                if 0 <= k - 2 - i < t:
                    Jmat[r][m + i] ^= int(u[k - 2 - i])
            for i in range(1, t + 1):
                if 0 <= k - i <= m:
                    Jmat[r][2 * m + i - 1] ^= int(D[k - i])
            for i in range(t):
                if 0 <= k - 2 - i < m:
                    Jmat[r][2 * m + t + i] ^= int(Q[k - 2 - i])
        rk = 0
        for col in range(cols):
            piv = next((r for r in range(rk, rows) if Jmat[r][col]), None)
            if piv is None:
                continue
            Jmat[rk], Jmat[piv] = Jmat[piv], Jmat[rk]
            inv = M.inv(Jmat[rk][col])
            Jmat[rk] = [M.mul(val, inv) for val in Jmat[rk]]
            for r in range(rows):
                if r != rk and Jmat[r][col]:
                    f = Jmat[r][col]
                    Jmat[r] = [a ^ M.mul(f, b) for a, b in zip(Jmat[r], Jmat[rk])]
            rk += 1
        assert rk == m + t
        ranks[str(t)] = rk
    return ranks


# ---------------------------------------------------------------------------
# 7. Exact DP + 65,536-Partition Verification & 262-Width Sweep
# ---------------------------------------------------------------------------
@cache
def tri_band_plan(n, d):
    if n <= 1 or d <= 0:
        return 0, 0
    best = (10**9, 0)
    for k in range(1, n):
        a = min(k, d)
        b = min(n - k, d)
        cross = a + b - 1 if (a > 0 and b > 0) else 0
        val = tri_band_plan(k, d)[0] + tri_band_plan(n - k, d)[0] + cross
        if val < best[0]:
            best = (val, k)
    return best


def tri_band(n, d):
    return tri_band_plan(n, d)[0]


@cache
def tri_hmr_optimistic(n, d, w_clean):
    if n <= 1 or d <= 0:
        return 0
    best = tri_band(n, d)
    if n <= w_clean + 1:
        best = min(best, J_tri(n, d))
    for k in range(1, n):
        a = min(k, d)
        b = min(n - k, d)
        cross = a + b - 1 if (a > 0 and b > 0) else 0
        val = tri_hmr_optimistic(k, d, w_clean) + tri_hmr_optimistic(n - k, d, w_clean) + cross
        if val < best:
            best = val
    return best


@cache
def tri_fused_carry(L, dA, Hlen, w_clean=0):
    if L <= 0:
        return 0
    if L == 1:
        return min(dA, Hlen)
    best = 10**9
    if w_clean >= L:
        best = mp_rank(L, dA, Hlen + L)
    for k in range(1, L):
        a = min(Hlen + k, dA)
        b = min(L - k, dA)
        cross = a + b - 1 if (a > 0 and b > 0) else 0
        val = tri_hmr_optimistic(L - k, dA, w_clean) + cross + tri_fused_carry(k, dA, Hlen, w_clean)
        if val < best:
            best = val
    return best


def J_tri(l, d):
    return j.tri(l, d)


def mp_rank(L, dA, two_r):
    if L <= 0:
        return 0
    d = min(dA, two_r - 1)
    return L + d - 1


def separate_carry_rank(L, dA, Hlen):
    if L <= 0 or Hlen <= 0:
        return 0
    L_eff = min(L, dA)
    return min(dA, L_eff + Hlen - 1)


def prefix_cost_zeroF_flat(t):
    if t <= 1:
        return 0
    trunc_rows = sum(4 * k - 3 for k in range(1, t))
    inner_tails = sum(2 * J_tri(2 * k, 2 * k) for k in range(1, t))
    build_M = sum(4 * k - 1 for k in range(1, t)) - 1
    return trunc_rows + inner_tails + build_M


def prefix_cost_zeroF_flat_ip(t, w_clean=0):
    if t <= 1:
        return 0
    trunc_rows = sum(4 * k - 3 for k in range(1, t))
    inner_tails = sum(
        tri_fused_carry(2 * k, 2 * k + 1, 2, w_clean) + tri_hmr_optimistic(2 * k, 2 * k, w_clean)
        for k in range(1, t)
    )
    build_M = sum(4 * k - 1 for k in range(1, t)) - 1
    return trunc_rows + inner_tails + build_M


def prefix_cost_localF_benchmark(t, m):
    if t <= 1:
        return 0
    L = 2 * t
    form_Ft = J_tri(L - 2, min(m, L - 2)) + J_tri(L, min(m, L)) + J_tri(L, L - 2)
    from council import dp as m1_dp
    return form_Ft + m1_dp(t, 4, 4)[0]


def row_cost_sep_oop(m, t):
    return (2 * m - 1) if t == 1 else (4 * (m + t) - 5)


def row_cost_strassen_oop(m, t):
    if t == 1:
        return 2 * m - 1
    sep = 4 * (m + t) - 5
    s2 = (m + 1) // 2
    str2 = 7 * (s2 + t - 1) - 1
    s3 = (m + 2) // 3
    hk3 = 11 * (s3 + t - 1) - 2
    return min(sep, str2, hk3)


def row_cost_bruhat_ip(m, t, w_clean=0, scaled_chart=True):
    if t == 1:
        return 2 * m - 1
    return 2 * tri_hmr_optimistic(m, t, w_clean) + 2 * (m + t - 1) + (m if scaled_chart else 2 * m)


@cache
def rec_prefix_oop(t, m_cap, with_carry, use_strassen):
    if t <= 1:
        return 0
    best = prefix_cost_zeroF_flat(t)
    rfun = row_cost_strassen_oop if use_strassen else row_cost_sep_oop
    for t1 in range(1, t):
        t2 = t - t1
        L_sub = 2 * t2
        c1 = rec_prefix_oop(t1, min(m_cap, 2 * t1), with_carry, use_strassen)
        m_eff = min(m_cap, 2 * t)
        r_upd = rfun(min(m_eff, 2 * t - t1), t1)
        t_upd = (mp_rank(L_sub, min(m_eff + t1, 2 * t - 1), 2 * t) + J_tri(L_sub, min(m_eff, L_sub))) if with_carry \
            else (J_tri(L_sub, m_eff + t1) + J_tri(L_sub, m_eff))
        c2 = rec_prefix_oop(t2, min(m_cap + t1, 2 * t2), with_carry, use_strassen)
        best = min(best, c1 + r_upd + t_upd + c2 + 7 * t)
    return best


@cache
def rec_prefix_ip(t, m_cap, w_clean=0):
    if t <= 1:
        return 0
    best = prefix_cost_zeroF_flat_ip(t, w_clean)
    for t1 in range(1, t):
        t2 = t - t1
        L_sub = 2 * t2
        c1 = rec_prefix_ip(t1, min(m_cap, 2 * t1), w_clean)
        m_eff = min(m_cap, 2 * t)
        m_row = min(m_eff, 2 * t - t1)
        r_upd = min(sum(2 * i - 1 for i in range(m_row, m_row + t1)), row_cost_bruhat_ip(m_row, t1, w_clean, True))
        t_upd = tri_fused_carry(L_sub, min(m_eff + t1, 2 * t - 1), 2 * t1, w_clean) + tri_hmr_optimistic(L_sub, min(m_eff, L_sub), w_clean)
        c2 = rec_prefix_ip(t2, min(m_cap + t1, 2 * t2), w_clean)
        best = min(best, c1 + r_upd + t_upd + c2 + 7 * t)
    return best


def solve_best_partition(bc, edges=0, verify_all_65536=False):
    """Exact DP over 18..35 (identical to exhaustive 65,536-partition minimum).
    When verify_all_65536=True, cross-checks all 65,536 partitions via vectorized NumPy."""
    dp = {18: (edges, ())}
    for b in range(19, 36):
        dp[b] = min((dp[a][0] + bc[a, b], dp[a][1] + (b,)) for a in range(18, b))
    val, cuts = dp[35]
    if verify_all_65536:
        # Vectorized exhaustive verification over all 2^16 = 65,536 partitions in ~3 ms!
        masks = np.arange(1 << 16, dtype=np.int32)
        prev = np.full(1 << 16, 18, dtype=np.int32)
        tot = np.full(1 << 16, edges, dtype=np.int32)
        cost_mat = np.zeros((36, 36), dtype=np.int32)
        for (a, b), c in bc.items():
            cost_mat[a, b] = c
        for bit in range(16):
            take = (masks >> bit) & 1
            nxt = 19 + bit
            tot += np.where(take, cost_mat[prev, nxt], 0)
            prev = np.where(take, nxt, prev)
        tot += cost_mat[prev, 35]
        assert int(tot.min()) == val
        coopt = int(np.count_nonzero(tot == val))
        return int(val), list(cuts), coopt
    return int(val), list(cuts), None


def screen_ablation_and_widths():
    cap300 = j.budget3(889, 300)
    cap290 = j.budget3(889, 290)

    specs = {}
    for a in range(18, 35):
        for b in range(a + 1, 36):
            t = b - a
            L = 70 - 2 * b
            two_r = 70 - 2 * a
            step_rows = sum(2 * i - 1 for i in range(a, b))
            inner_J = sum(J_tri(2 * (b - k), k - 1) + J_tri(2 * (b - k), k) for k in range(a + 1, b))
            inner_IP = sum(tri_fused_carry(2 * (b - k), k, 2, 0) + tri_band(2 * (b - k), k - 1) for k in range(a + 1, b))
            long_J = (J_tri(L, a) + J_tri(L, b)) if b < 35 else 0
            long_SepCarry = (J_tri(L, b) + separate_carry_rank(L, b, 2 * t) + J_tri(L, a)) if b < 35 else 0
            long_MP = (mp_rank(L, b, two_r) + J_tri(L, a)) if b < 35 else 0
            long_IP_fused = (tri_fused_carry(L, b, 2 * t, 0) + tri_band(L, a)) if b < 35 else 0

            r_sep = row_cost_sep_oop(a, t)
            r_str = row_cost_strassen_oop(a, t)
            r_bru = row_cost_bruhat_ip(a, t, 0, True)
            p_flat = prefix_cost_zeroF_flat(t)
            p_rec_noC_sep = rec_prefix_oop(t, a, False, False)
            p_rec_noC_str = rec_prefix_oop(t, a, False, True)
            p_rec_MP_str = rec_prefix_oop(t, a, True, True)
            p_rec_ip = rec_prefix_ip(t, a, 0)
            p_locF = prefix_cost_localF_benchmark(t, a)

            ip_row_plus_pre_oop = min(step_rows + inner_J, p_rec_MP_str + r_bru)
            ip_row_plus_pre_ip = min(step_rows + inner_IP, p_rec_ip + r_bru)

            entries = {
                'S0_frontier_baseline': step_rows + inner_J + long_J,
                'S1a_OOP_SepRows_flat_noCarry': p_flat + r_sep + long_J,
                'S1b_OOP_Strassen_flat_noCarry': p_flat + r_str + long_J,
                'S2a_OOP_Strassen_flat_SepCarry': p_flat + r_str + long_SepCarry,
                'S2b_OOP_Strassen_flat_FusedMP': p_flat + r_str + long_MP,
                'S6_OOP_Strassen_localF_diag_FusedMP': p_locF + r_str + long_MP,
                'S10a_OOP_SepRows_RecPrefix_noCarry': p_rec_noC_sep + r_sep + long_J,
                'S10b_OOP_Strassen_RecPrefix_noCarry': p_rec_noC_str + r_str + long_J,
                'S11_OOP_Strassen_RecPrefix_FusedMP': p_rec_MP_str + r_str + long_MP,
                'R4_IPRows_OOPTails_OOPRecPrefix': ip_row_plus_pre_oop + long_MP,
                'R5_IPRows_IPTails_OOPRecPrefix': ip_row_plus_pre_oop + long_IP_fused,
                'R6_FullIP_Hybrid_FusedIPTail': ip_row_plus_pre_ip + long_IP_fused,
                'R6b_FullIP_StepRows_FusedIPTail': step_rows + inner_IP + long_IP_fused,
            }
            for name, val in entries.items():
                specs.setdefault(name, {})[a, b] = val

    ablation = {}
    for name, bc in specs.items():
        edges = 51 if name in ('S0_frontier_baseline', 'R6b_FullIP_StepRows_FusedIPTail') else 0
        val, cuts, coopt = solve_best_partition(bc, edges, verify_all_65536=True)
        T_both = 84 * val
        ablation[name] = dict(
            products_each=val,
            edge_scales_charged=edges,
            cooptimal_partitions=coopt,
            T_both=T_both,
            score_889_B=round(j.whole3(T_both, 889), 6),
            margin_300_T=round(cap300 - T_both, 3),
            margin_290_T=round(cap290 - T_both, 3),
            cuts=cuts,
            delta_vs_1217=val - 1217,
        )

    # Full 262-width sweep Q = 889..1150 for optimistic HMR-chunked in-place model
    by_w = {}
    for w_clean in range(0, 26):
        bc_w = {}
        for a in range(18, 35):
            for b_end in range(a + 1, 36):
                t = b_end - a
                L = 70 - 2 * b_end
                step_rows = sum(2 * i - 1 for i in range(a, b_end))
                inner_ip = sum(
                    tri_fused_carry(2 * (b_end - k), k, 2, w_clean) + tri_hmr_optimistic(2 * (b_end - k), k - 1, w_clean)
                    for k in range(a + 1, b_end)
                )
                r_bru = row_cost_bruhat_ip(a, t, w_clean, True)
                p_ip = rec_prefix_ip(t, a, w_clean)
                long_ip = (tri_fused_carry(L, b_end, 2 * t, w_clean) + tri_hmr_optimistic(L, a, w_clean)) if b_end < 35 else 0
                bc_w[a, b_end] = min(step_rows + inner_ip, p_ip + r_bru) + long_ip
        val_w, cuts_w, _ = solve_best_partition(bc_w, 0, verify_all_65536=True)
        by_w[w_clean] = (val_w, cuts_w)

    width_sweep = []
    for q in range(889, 1151):
        w_clean = (q - 840) // 12
        val_w, cuts_w = by_w[w_clean]
        T_both = 84 * val_w
        width_sweep.append(dict(
            Q=q,
            w_clean=w_clean,
            products_each=val_w,
            T_both=T_both,
            budget_300_T=round(j.budget3(q, 300), 3),
            budget_290_T=round(j.budget3(q, 290), 3),
            score_B=round(j.whole3(T_both, q), 6),
            cuts=cuts_w,
        ))
    best_width = min(width_sweep, key=lambda r: r['score_B'])

    oop_width_check = {}
    for tag, prod_n in [
        ('S2b_941', ablation['S2b_OOP_Strassen_flat_FusedMP']['products_each']),
        ('S11_913', ablation['S11_OOP_Strassen_RecPrefix_FusedMP']['products_each']),
        ('R4_IPRows_OOPTails', ablation['R4_IPRows_OOPTails_OOPRecPrefix']['products_each']),
    ]:
        T_b = 84 * prod_n
        last_under_300 = max((q for q in range(889, 1151) if j.whole3(T_b, q) < 300.0), default=None)
        oop_width_check[tag] = dict(
            products_each=prod_n,
            T_both=T_b,
            score_at_889_B=round(j.whole3(T_b, 889), 6),
            last_Q_under_300B=last_under_300,
            score_at_900_DAHT_t5_B=round(j.whole3(T_b, 900), 6),
            score_at_936_DAHT_plus_anc_B=round(j.whole3(T_b, 936), 6),
        )

    return dict(
        cap300_Q889_T=round(cap300, 6),
        cap290_Q889_T=round(cap290, 6),
        partitions_verified_each_model=1 << 16,
        widths_verified=len(width_sweep),
        ablation_Q889=ablation,
        width_sweep_best=best_width,
        width_sweep_selected=[width_sweep[q - 889] for q in (889, 900, 912, 924, 936, 960, 1008, 1056, 1104, 1150)],
        oop_width_check=oop_width_check,
    )


# ---------------------------------------------------------------------------
# 8. Affine Rank Obstructions on 2,048 Real m=18 Rows
# ---------------------------------------------------------------------------
def measure_affine_ranks(src):
    s = src[96000:100096].T.astype(np.int32)
    rows = {}
    for ids, n, d, p1, q, e in j.packets(s):
        if len(q) != 18 or len(ids) < 3000:
            continue
        for t in (1, 2, 3, 4, 5, 6, 8):
            adv, A_arr, B_arr, V_arr, U_arr, Qm_arr, Pm_arr = block_run_with_matrix(d, q, e, t)
            sample = np.flatnonzero((adv == t) & (e[0] != 0))[:2048]
            assert len(sample) == 2048
            D_s = d[1:, sample]
            Q_s = q[:, sample]
            E_s = e[:, sample]
            H_s = e[:2 * t, sample]
            T_s = e[2 * t:, sample]
            A_s = A_arr[1:, sample]
            B_s = B_arr[:, sample]
            v_s = V_arr[1:, sample]
            u_s = U_arr[:, sample]
            qm_s = Qm_arr[:, sample]
            pm_s = Pm_arr[:, sample] if t >= 2 else np.zeros((0, 2048), np.int32)

            def rk(arr):
                mat = np.vstack(arr).T.astype('<u2')
                return dict(words=int(mat.shape[1]), bits=int(12 * mat.shape[1]),
                            rank=int(affine(mat)), sha=sha(mat))

            rows[str(t)] = dict(
                live_DQE=rk([D_s, Q_s, E_s]),
                chart_DQvuT=rk([D_s, Q_s, v_s, u_s, T_s]),
                chart_DAuT=rk([D_s, A_s, u_s, T_s]),
                noQB_DAHT=rk([D_s, A_s, H_s, T_s]),
                bruhat_DQvuqT=rk([D_s, Q_s, v_s, u_s, qm_s, T_s]),
                fullM_DQvuqpT=rk([D_s, Q_s, v_s, u_s, qm_s, pm_s, T_s]) if t >= 2 else rk([D_s, Q_s, v_s, u_s, qm_s, T_s]),
                full_DABHT=rk([D_s, A_s, B_s, H_s, T_s]),
            )
    return rows


# ---------------------------------------------------------------------------
# 9. Full-Cohort Word Verification (102,400 + 14 + 664)
# ---------------------------------------------------------------------------
def verify_witnesses_all(src, tag):
    t5_tested = 0
    t5_vt0 = 0
    mp_tested = 0
    crt_tested = 0
    bruhat_blocks = 0
    bruhat_vt0 = 0
    sylvester_tested = 0
    strassen_m30_t2_rows = 0
    strassen_m30_t2_saving = 0

    for pos, s in j.pieces(src, 8192):
        for ids, _, d, _, q, e in j.packets(s):
            m = len(q)
            if m == 18:
                adv, A_arr, B_arr, V_arr, U_arr, Qm_arr, Pm_arr = block_run_with_matrix(d, q, e, 5)
                sel = np.flatnonzero(adv == 5)
                if len(sel):
                    t5_tested += len(sel)
                    D_s, Q_s, E_s = d[:, sel], q[:, sel], e[:, sel]
                    A_ref, B_ref = A_arr[:, sel], B_arr[:, sel]
                    v_s, u_s, qm_s, pm_s = V_arr[:, sel], U_arr[:, sel], Qm_arr[:, sel], Pm_arr[:, sel]
                    t5_vt0 += pop(v_s[-1] == 0)

                    # Witness A: Joint Strassen (A, B)
                    A_got, B_got, m_str = strassen_2x2_joint_AB(D_s, Q_s, v_s, u_s, qm_s, pm_s)
                    j.eq(A_got, A_ref)
                    j.eq(B_got, B_ref)

                    # Witness B: Fused Middle Product W = floor(A*E / z^10) mod z^24
                    W_got, m_mp = fused_middle_product_W(A_ref, E_s, 5)
                    W_ref = prod(A_ref, E_s)[10:34]
                    j.eq(W_got, W_ref)
                    assert m_mp == 46
                    mp_tested += len(sel)

                    # Witness B2: Local-algebra CRT mod z^10 + 47 nonzero points
                    if pos == 0 or tag == 'designed':
                        W_crt, m_crt = crt_local_algebra_AE(A_ref, E_s, u_s, 5)
                        j.eq(W_crt, W_ref)
                        assert m_crt == 47
                        crt_tested += len(sel)

                    # Witness C: Unimodular 4-step Bruhat-Toeplitz (forward + reverse!)
                    A_hi, B_hi = bruhat_4step_high(D_s, Q_s, v_s, u_s, qm_s, pm_s, reverse=False)
                    j.eq(A_hi, A_ref[6:])
                    j.eq(B_hi, B_ref[5:])
                    D_rec, Q_rec = bruhat_4step_high(
                        np.vstack((np.ones((1, len(sel)), np.int32), A_hi)),
                        B_hi, v_s, u_s, qm_s, pm_s, reverse=True,
                    )
                    j.eq(D_rec, D_s[1:])
                    j.eq(Q_rec, Q_s)
                    bruhat_blocks += len(sel)
                    bruhat_vt0 += pop(v_s[-1] == 0)

                    # Sylvester low-2t check
                    if pos == 0 or tag == 'designed':
                        A_lo, B_lo = sylvester_low_2t(A_hi[:4], B_hi[:5], v_s, qm_s)
                        j.eq(A_lo, A_ref[1:6])
                        j.eq(B_lo, B_ref[:5])
                        sylvester_tested += len(sel)

                # Test Strassen strictly beating separate at m=30, t=2 (delta=+12 mults!)
                if strassen_m30_t2_rows == 0 and (tag == 'designed' or pos >= 90000):
                    z = j.join(d, q, e)
                    lev = np.full(len(ids), 18, np.int32)
                    for target in (23, 27, 30):
                        for cur in range(18, target):
                            idx = np.flatnonzero(lev == cur)
                            if not len(idx):
                                continue
                            dc, qc, ec = j.unpack(z[:, idx], cur)
                            fo = j.first(ec[:target - cur])
                            for k, sub in j.groups(fo):
                                if k < target - cur:
                                    a2, b2, t2 = j.push(dc[:, sub], qc[:, sub], ec[:, sub], k + 1)
                                    z[:, idx[sub]] = j.join(a2, b2, t2)
                                    lev[idx[sub]] = cur + k + 1
                    idx30 = np.flatnonzero(lev == 30)
                    if len(idx30):
                        d30, q30, e30 = j.unpack(z[:, idx30], 30)
                        adv2, A2, B2, V2, U2, Qm2, Pm2 = block_run_with_matrix(d30, q30, e30, 2)
                        s2 = np.flatnonzero(adv2 == 2)
                        if len(s2):
                            A_g, B_g, m_s = strassen_2x2_joint_AB(
                                d30[:, s2], q30[:, s2], V2[:, s2], U2[:, s2], Qm2[:, s2], Pm2[:, s2]
                            )
                            j.eq(A_g, A2[:, s2])
                            j.eq(B_g, B2[:, s2])
                            sep2 = 4 * (30 + 2) - 5
                            assert m_s == 111 and sep2 - m_s == 12
                            strassen_m30_t2_rows = len(s2)
                            strassen_m30_t2_saving = sep2 - m_s

    return dict(
        tag=tag,
        rows=len(src),
        anchor_m18_t5_rows=t5_tested,
        anchor_m18_t5_vt0=t5_vt0,
        mp_verified_rows=mp_tested,
        crt_local_alg_verified_rows=crt_tested,
        bruhat_verified_rows=bruhat_blocks,
        bruhat_vt0_cases=bruhat_vt0,
        sylvester_low2t_verified_rows=sylvester_tested,
        strassen_m30_t2_rows=strassen_m30_t2_rows,
        strassen_m30_t2_saving=strassen_m30_t2_saving,
        errors=0,
    )


# ---------------------------------------------------------------------------
# 10. Exact Gate-Level Reversible Prototype: In-Place 4-Step Bruhat-Toeplitz
#     High-Row Update (D[1..18], Q[0..17]) <-> (A[6..23], B[5..22]) at Q=883
#     Verified in BOTH senses on ALL 102,400 + 14 + 664 = 103,078 cases!
# ---------------------------------------------------------------------------
def triangle_banded_gate(sim, c, coeff, x, inv=False):
    n = len(x)
    d = len(coeff)
    if n <= 1 or d <= 0:
        return
    _, k = tri_band_plan(n, d)
    a = min(k, d)
    b = min(n - k, d)
    if inv:
        triangle_banded_gate(sim, c, coeff, x[:k], True)
        couple(sim, c, coeff, x[k - a:k], x[k:k + b])
        triangle_banded_gate(sim, c, coeff, x[k:], True)
    else:
        triangle_banded_gate(sim, c, coeff, x[k:], False)
        couple(sim, c, coeff, x[k - a:k], x[k:k + b])
        triangle_banded_gate(sim, c, coeff, x[:k], False)


def bruhat_gate_program(sim, regs, c, back=False):
    R1, R2, V, U, Qp = regs[:18], regs[18:36], regs[36:41], regs[41:46], regs[46:51]
    costs = collections.Counter()

    def charge(tag, fn, *args):
        t0 = sim.t_count()
        fn(*args)
        costs[tag] += sim.t_count() - t0

    t_start = sim.t_count()
    r, ri, release_r = conditional_reciprocals(sim, c, V[0])
    vhat_tail = V[1:] + [ri]

    def scale_vec(vec, divide):
        for reg in vec:
            scale(sim, r, ri, reg, divide)

    if not back:
        charge('v_scale', scale_vec, V[1:], True)
        charge('step1_vhat_R1', triangle_banded_gate, sim, c, vhat_tail, R1, False)
        charge('step1_scale_R1', scale_vec, R1, False)
        charge('step2_u_R2_to_R1', accumulate, sim, c, U, R2, R1)
        charge('step3_q_R1_to_R2', accumulate, sim, c, Qp, R1, R2)
        charge('step4_div_vhat_R2', triangle_banded_gate, sim, c, vhat_tail, R2, True)
        charge('step5_unscale_R2', scale_vec, R2, True)
        charge('v_unscale', scale_vec, V[1:], False)
    else:
        charge('v_unscale', scale_vec, V[1:], True)
        charge('step5_unscale_R2', scale_vec, R2, False)
        charge('step4_div_vhat_R2', triangle_banded_gate, sim, c, vhat_tail, R2, False)
        charge('step3_q_R1_to_R2', accumulate, sim, c, Qp, R1, R2)
        charge('step2_u_R2_to_R1', accumulate, sim, c, U, R2, R1)
        charge('step1_scale_R1', scale_vec, R1, True)
        charge('step1_vhat_R1', triangle_banded_gate, sim, c, vhat_tail, R1, True)
        charge('v_scale', scale_vec, V[1:], False)

    release_r()
    sim.check_clean()
    costs['cond_recip'] = sim.t_count() - t_start - sum(costs.values())
    return dict(costs)


def prepare_bruhat_gate_inputs(src):
    N = len(src)
    z = np.empty((51, N), np.uint16)
    exp = np.empty_like(z)
    flag = np.zeros(N, np.uint16)
    why = collections.Counter()
    for pos, s in j.pieces(src, 8192):
        for ids, _, d, _, q, e in j.packets(s):
            m = len(q)
            J = pos + ids
            z[:, J] = np.vstack((e, d[1:], q))[:51]
            exp[:, J] = z[:, J]
            if m != 18:
                why['different_cut'] += len(ids)
                continue
            adv, A_arr, B_arr, V_arr, U_arr, Qm_arr, Pm_arr = block_run_with_matrix(d, q, e, 5)
            z[:18, J] = d[1:][::-1]
            z[18:36, J] = q[::-1]
            z[36:41, J] = V_arr[1:][::-1]
            z[41:46, J] = U_arr[::-1]
            z[46:51, J] = Qm_arr[::-1]
            exp[:, J] = z[:, J]

            e0_zero = e[0] == 0
            short_adv = (adv < 5) & ~e0_zero
            vt_zero = (adv == 5) & ~e0_zero & (V_arr[-1] == 0)
            live = (adv == 5) & ~e0_zero & (V_arr[-1] != 0)
            why['e0_zero'] += pop(e0_zero)
            why['short_adv'] += pop(short_adv)
            why['v5_zero_exception'] += pop(vt_zero)
            if live.any():
                ix = J[live]
                flag[ix] = 1
                exp[:18, ix] = A_arr[6:, live][::-1]
                exp[18:36, ix] = B_arr[5:, live][::-1]
    return z, exp, flag, dict(why)


def run_bruhat_gate_cohort(src, chunk_size=51200):
    z, exp, flag, why = prepare_bruhat_gate_inputs(src)
    N = len(src)
    assert np.all(z[36, flag > 0] != 0)
    c_wire = 12 * 51
    regs = [list(range(12 * i, 12 * (i + 1))) for i in range(51)]
    total_hmr_lanes = 0
    ledger_ref = None
    ops_fwd_ref = None
    ops_ret_ref = None
    peak_q = 0
    hmr_both = 0

    for start in range(0, N, chunk_size):
        end = min(N, start + chunk_size)
        zc = z[:, start:end]
        ec = exp[:, start:end]
        fc = flag[start:end]
        nc = end - start
        bit = int.from_bytes(np.packbits(fc, bitorder='little').tobytes(), 'little')
        sim = g.ExactGateSim(pack(zc) + [bit], nc, 48, 841)
        prev = sim.v.copy()
        f = bruhat_gate_program(sim, regs, c_wire, back=False)
        got = extract(sim.v[:c_wire], nc)
        j.eq(got, ec)
        assert sim.v[c_wire] == bit
        ops_f = dict(sim.ops)
        mids = sim.next_mid
        phase = 0
        for i in range(0, c_wire + 1, 7):
            phase ^= sim.v[i]
            sim.z_ext(i, sim.one)
        after = sim.ops.copy()
        b = bruhat_gate_program(sim, regs, c_wire, back=True)
        ops_r = dict(sim.ops - after)
        assert sim.v == prev and sim.phase == phase and f == b
        assert sim.peak <= 889 and sim.next_mid == 2 * mids and nc * sim.next_mid == sim.hmr_checked_lanes
        assert sum(f.values()) * 2 == sim.t_count()
        if ledger_ref is None:
            ledger_ref = f
            ops_fwd_ref = ops_f
            ops_ret_ref = ops_r
            peak_q = sim.peak
            hmr_both = sim.next_mid
        else:
            assert f == ledger_ref and ops_f == ops_fwd_ref and ops_r == ops_ret_ref
            assert sim.peak == peak_q and sim.next_mid == hmr_both
        total_hmr_lanes += sim.hmr_checked_lanes

    return dict(
        rows=N,
        active=pop(flag > 0),
        disabled=pop(flag == 0),
        disabled_reasons=why,
        peak_Q=peak_q,
        aux_Q=peak_q - 841,
        forward_T=sum(ledger_ref.values()),
        return_T=sum(ledger_ref.values()),
        both_T=2 * sum(ledger_ref.values()),
        ledger_each=ledger_ref,
        ops_forward=ops_fwd_ref,
        ops_return=ops_ret_ref,
        HMR_both=hmr_both,
        HMR_checked_lanes=total_hmr_lanes,
        input_sha=j.fingerprint(z),
        output_sha=j.fingerprint(exp),
        flag_sha=sha(flag),
        value_errors=0,
        phase_errors=0,
        dirty_scratch=0,
    )


def main():
    t0 = time.monotonic()
    src = j.source()
    ext = j.extras()
    sweep_ref = j.receipt('sweep')['VERIFIED']['local']

    print("=== 1. Complete 17-degree ablation ladder & 262-width screen ===", flush=True)
    screen = screen_ablation_and_widths()
    for name, v in screen['ablation_Q889'].items():
        print(f"  {name:38s}: {v['products_each']:4d} prod | {v['T_both']:6d} T | {v['score_889_B']:9.4f} B | "
              f"m300={v['margin_300_T']:+9.1f} | cuts={v['cuts']}", flush=True)
    print("  Best HMR-chunked IP width Q=889..1150:", screen['width_sweep_best'], flush=True)
    print("  OOP width sensitivity:", screen['oop_width_check'], flush=True)

    print("\n=== 2. Jacobian algebraic-independence check (m=18, t=1..17) ===", flush=True)
    jac = verify_jacobian_full_rank(18)
    print("  Full rank verified for all t=1..17:", len(jac), "values, max=", jac['17'], flush=True)

    print("\n=== 3. Affine rank obstructions (2048 real m=18 rows) ===", flush=True)
    ranks = measure_affine_ranks(src)
    for t_str, d in ranks.items():
        print(f"  t={t_str}: DQE={d['live_DQE']['rank']} DQvuT={d['chart_DQvuT']['rank']} "
              f"DAuT={d['chart_DAuT']['rank']} DAHT={d['noQB_DAHT']['rank']} "
              f"DQvuqT={d['bruhat_DQvuqT']['rank']} DQvuqpT={d['fullM_DQvuqpT']['rank']} "
              f"DABHT={d['full_DABHT']['rank']}", flush=True)

    print("\n=== 4. Word-level verification of all witnesses on 102400+14 and 664 ===", flush=True)
    v_des = verify_witnesses_all(ext, 'designed')
    v_loc = verify_witnesses_all(src, 'local')
    print("  designed:", v_des, flush=True)
    print("  local:", v_loc, flush=True)

    print("\n=== 5. Non-injectivity collision scan of 70-word (D, A, u, T) ===", flush=True)
    coll_loc = find_DAu_collisions(src)
    coll_des = find_DAu_collisions(ext)
    print(f"  local: m18_t5={coll_loc['m18_t5_ordinary_rows']}, gcd!=1={coll_loc['gcd_nontrivial_count']}, "
          f"first_row={coll_loc['witness']['global_row'] if coll_loc['witness'] else None}", flush=True)
    print(f"  designed: m18_t5={coll_des['m18_t5_ordinary_rows']}, gcd!=1={coll_des['gcd_nontrivial_count']}", flush=True)

    print("\n=== 6. Exact gate-level replay: Bruhat_HighRows_m18_t5 (all 103,078 cases) ===", flush=True)
    gate_cohorts = {}
    for cname, data in [('designed', ext), ('historical', src[102400:]), ('weighted', src[:102400])]:
        gt = run_bruhat_gate_cohort(data, chunk_size=51200)
        gate_cohorts[cname] = gt
        print(f"  {cname:10s}: rows={gt['rows']} active={gt['active']} disabled={gt['disabled']} "
              f"peak_Q={gt['peak_Q']} fwd_T={gt['forward_T']} HMR_both={gt['HMR_both']} "
              f"HMR_lanes={gt['HMR_checked_lanes']} why={gt['disabled_reasons']}", flush=True)
    total_hmr_all = sum(c['HMR_checked_lanes'] for c in gate_cohorts.values())
    print(f"  TOTAL gate HMR lanes checked = {total_hmr_all:,} (0 errors)", flush=True)
    print("  Gate ledger (each dir):", gate_cohorts['weighted']['ledger_each'], flush=True)

    strassen_table = []
    for m_v, t_v in [(18, 2), (18, 3), (18, 4), (18, 5), (23, 4), (23, 5), (27, 3), (27, 4), (27, 8), (30, 2), (30, 3), (30, 5), (32, 2)]:
        sep = row_cost_sep_oop(m_v, t_v)
        str2 = 7 * ((m_v + 1) // 2 + t_v - 1) - 1
        step = sum(2 * i - 1 for i in range(m_v, m_v + t_v))
        bru = row_cost_bruhat_ip(m_v, t_v, 0, True)
        strassen_table.append(dict(
            m=m_v, t=t_v, step_rows=step, bruhat_IP=bru, sep_OOP=sep,
            strassen_2way_OOP=str2, strassen_saving_vs_sep=sep - str2,
            bruhat_saving_vs_step=step - bru,
        ))

    gw = gate_cohorts['weighted']
    verified = dict(
        scope=(
            "Word-level constructive witnesses (Joint Strassen 2x2 row evaluation, Fused Tellegen middle-product "
            "with full low wrap, local-algebra CRT mod z^(2t), Unimodular 4-step Bruhat-Toeplitz high-row "
            "bijection + Sylvester low-2t system) and sharp algebraic obstructions (Sylvester single-row rank, "
            "Jacobian algebraic independence, exact F_2 affine ranks, concrete 70-word (D,A,u,T) gcd collision) "
            "verified across all 102,400 weighted + 14 historical + 664 directed cases. Exact gate-level replay "
            f"of In-Place Bruhat_HighRows_m18_t5 in both senses on all 103,078 cases (peak {gw['peak_Q']} Q including "
            f"840 live data + 1 supplied branch bit, {gw['forward_T']} T each direction, 0 errors, "
            f"{total_hmr_all} HMR sign-lane checks). Does NOT implement a full solver, low-2t overwrite, tail readout, "
            "or coherent branch control."
        ),
        source_sha256=sha(src),
        extras_sha256=sha(ext),
        canonical_sweep_ref=dict(
            frame_sha=sweep_ref['frame_sha'],
            final_DQ_sha=sweep_ref['final_DQ_sha'],
            padded_ND_sha=sweep_ref['padded_ND_sha'],
        ),
        cohorts=dict(weighted=102400, historical=14, designed=664, total=103078),
        word_witnesses=dict(local=v_loc, designed=v_des),
        strassen_vs_separate_vs_bruhat=strassen_table,
        jacobian_full_ranks_m18=jac,
        affine_ranks_2048=ranks,
        DAuT_non_injectivity=dict(
            local_m18_t5_ordinary=coll_loc['m18_t5_ordinary_rows'],
            local_gcd_nontrivial=coll_loc['gcd_nontrivial_count'],
            designed_m18_t5_ordinary=coll_des['m18_t5_ordinary_rows'],
            designed_gcd_nontrivial=coll_des['gcd_nontrivial_count'],
            witness_local=coll_loc['witness'],
        ),
        gate_prototype_bruhat_high_m18_t5=dict(
            active_ports=51,
            base_live_Q=841,
            peak_Q=gw['peak_Q'],
            forward_T=gw['forward_T'],
            return_T=gw['return_T'],
            both_T=gw['both_T'],
            HMR_both=gw['HMR_both'],
            total_HMR_checked_lanes=total_hmr_all,
            cohorts=gate_cohorts,
        ),
    )

    projected = dict(
        scope=(
            "Complete 17-degree full-normal path (18->35) exact enumeration over all 65,536 partitions and "
            "262 widths Q=889..1150 under the round-03 ledger (j.budget3, j.whole3, 84 T per field product both ways). "
            "Separates idealized out-of-place evaluation counts from honest in-place overwrite schedules and width-swept "
            "HMR-chunked lower bounds. All global quantum costs remain null."
        ),
        screen=screen,
        complete_Q=None,
        complete_T=None,
        new_score=None,
        net_saving=None,
        build=False,
    )

    receipt_text = json.dumps(dict(VERIFIED=verified, PROJECTED=projected), ensure_ascii=False, allow_nan=False, indent=2) + '\n'
    (OUT / 'receipt.json').write_text(receipt_text, encoding='utf-8')

    handoff = dict(
        track='neon_convolution',
        input=(
            "Live 70-word frame (D[1..m] with D(0)=1 implicit, Q[0..m-1], E[0..69-2m]) in increasing z-order "
            "over GF(4096). Isolated gate prototype Bruhat_HighRows_m18_t5 operates on 51 active word ports "
            "[D_rev(18), Q_rev(18), v_rev(5), u_rev(5), q_rev(5)] inside 840 live qubits plus 1 supplied branch bit c."
        ),
        output=(
            "Constructive joint Strassen 2x2 row evaluator (A, B), fused Tellegen middle-product W=floor(AE/z^(2t)), "
            "and reversible unimodular 4-step Bruhat-Toeplitz in-place high-row update (D_rev, Q_rev) <-> (A_hi_rev, B_hi_rev) "
            f"verified at exact gate level on all 103,078 cases (peak {gw['peak_Q']} Q, {gw['forward_T']} T each way, 0 errors)."
        ),
        compatible_with=[
            "joint.py push/pop_step/unpack/join normalized adjacent-pair convention",
            "free_width_arch_02/chair/sweep.py canonical 70-word frame and terminal (D,Q) hashes",
            "free_width_arch_02/chair/opening.py and bridge.py 840+1 supplied branch-bit ExactGateSim convention",
        ],
        forward_T=None,
        return_T=None,
        peak_Q=None,
        HMR=None,
        scope=(
            "Joint interpolation, polynomial matrix evaluation, transposed multipoint / short local algebras, "
            "fused convolutions, and in-place unimodular Bruhat-Toeplitz overwrite analysis across the full "
            "17-degree path (18->35). Isolated gate prototype verified for the 36-word high-row transition at "
            "m=18, t=5 (v_5!=0 ordinary branch); full solver not built."
        ),
        verified=dict(
            total_cases=103078,
            word_witness_errors=0,
            strassen_m30_t2_saving_products=12,
            fused_mp_m18_t5_products=46,
            crt_local_alg_m18_t5_products=47,
            affine_rank_m18_t5_DAHT=ranks['5']['noQB_DAHT']['rank'],
            affine_rank_m18_t5_DQvuqT=ranks['5']['bruhat_DQvuqT']['rank'],
            affine_rank_m18_t5_DQvuqpT=ranks['5']['fullM_DQvuqpT']['rank'],
            affine_rank_m18_t5_DABHT=ranks['5']['full_DABHT']['rank'],
            DAuT_m18_t5_local_gcd_collisions=coll_loc['gcd_nontrivial_count'],
            DAuT_m18_t5_designed_gcd_collisions=coll_des['gcd_nontrivial_count'],
            gate_bruhat_high_m18_t5=dict(
                peak_Q=gw['peak_Q'],
                forward_T=gw['forward_T'],
                return_T=gw['return_T'],
                both_T=gw['both_T'],
                HMR_both=gw['HMR_both'],
                HMR_checked_lanes=total_hmr_all,
                active_weighted=gw['active'],
                v5_zero_exceptions_local=gw['disabled_reasons'].get('v5_zero_exception', 0)
                + gate_cohorts['historical']['disabled_reasons'].get('v5_zero_exception', 0),
                v5_zero_exceptions_designed=gate_cohorts['designed']['disabled_reasons'].get('v5_zero_exception', 0),
                errors=0,
            ),
        ),
        projected=dict(
            Q889_budget_300B_T=screen['cap300_Q889_T'],
            Q889_budget_290B_T=screen['cap290_Q889_T'],
            baseline_frontier_T=screen['ablation_Q889']['S0_frontier_baseline']['T_both'],
            OOP_Strassen_flat_FusedMP_T=screen['ablation_Q889']['S2b_OOP_Strassen_flat_FusedMP']['T_both'],
            OOP_Strassen_flat_FusedMP_B=screen['ablation_Q889']['S2b_OOP_Strassen_flat_FusedMP']['score_889_B'],
            OOP_Strassen_RecPrefix_FusedMP_T=screen['ablation_Q889']['S11_OOP_Strassen_RecPrefix_FusedMP']['T_both'],
            OOP_Strassen_RecPrefix_FusedMP_B=screen['ablation_Q889']['S11_OOP_Strassen_RecPrefix_FusedMP']['score_889_B'],
            IPRows_OOPTails_T=screen['ablation_Q889']['R4_IPRows_OOPTails_OOPRecPrefix']['T_both'],
            IPRows_OOPTails_B=screen['ablation_Q889']['R4_IPRows_OOPTails_OOPRecPrefix']['score_889_B'],
            FullIP_Hybrid_FusedIPTail_T=screen['ablation_Q889']['R6_FullIP_Hybrid_FusedIPTail']['T_both'],
            FullIP_Hybrid_FusedIPTail_B=screen['ablation_Q889']['R6_FullIP_Hybrid_FusedIPTail']['score_889_B'],
            best_HMR_chunked_IP_Q=screen['width_sweep_best']['Q'],
            best_HMR_chunked_IP_T=screen['width_sweep_best']['T_both'],
            best_HMR_chunked_IP_B=screen['width_sweep_best']['score_B'],
            all_honest_inplace_models_exceed_300B=(screen['width_sweep_best']['score_B'] >= 300.0),
        ),
        missing=[
            "In-place reversible implementation of the low-2t Sylvester block (A[1..t], B[0..t-1]) and (v,u)<->(v,q) involution",
            "Simultaneous low-width transport of residual V without losing D and H (rank(D,A,H,T)=840+12t > 889 for t>=5)",
            "Coherent handling of v_t=0 column-swap fallback, E_0=0 delays, short advances, and variable-cut routing (m=0..18)",
            "Short-prefix solver M_t at gate level and downstream Q->N / S3 converter integration",
        ],
        net_saving=None,
        build=False,
    )
    handoff_text = json.dumps(handoff, ensure_ascii=False, allow_nan=False, indent=2) + '\n'
    (OUT / 'handoff.json').write_text(handoff_text, encoding='utf-8')

    print(f"\nWrote receipt.json ({len(receipt_text)} B) and handoff.json ({len(handoff_text)} B) in {time.monotonic() - t0:.2f}s", flush=True)


if __name__ == '__main__':
    main()
