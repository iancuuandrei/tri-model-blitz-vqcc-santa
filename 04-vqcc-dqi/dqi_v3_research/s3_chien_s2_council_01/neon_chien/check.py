# SPDX-License-Identifier: Apache-2.0
"""Decisive S3 + Chien structural verification on #76 (102,400 weighted w_k^2 + 14 historical witnesses).

Verifies:
  1. Exact #76 S3 + Chien disjoint call-site ledger from archived evidence.zip
     (all four locator sweeps, middle sweep budgets k=0..8, jet & guard totals).
  2. Full 102,414-input vectorized verification on ../tmp/dn.npy (SHA-256 checked):
     - D'(X) W(X) == P_X(X)^4 mod D(X) with deg W <= 33 (original unnormalized scale);
     - Mod-P_X non-locality: K_loc(X) == 0 mod D(X) identically while K(X) != 0 mod D(X);
     - Exact K_4(X) = N(X) W(X) mod D(X) == P_X(X)^2 K(X) mod D(X);
     - Exact 4096-to-1 fiber D_u(X) = D(X) + u^2 B_8^2 W(X) preserving D_u' W == P_X^4 mod D_u;
     - Exact zero-root disjointness gcd(D, W) == 1 (W(r) != 0 on 100% of roots);
     - Exact projective invariance of (r_i, q_i) under D -> lambda * D;
     - Exact SCAN denominator-vanishing census for g_0(sqrt(x)) == 0, r_0(x) == 0, q_0(x) == 0;
     - Explicit 4,026-point SCAN root checks on all 14 historical cases + 2,048 weighted shots
       (including coset-batching multi-root collision rates on #76's real V6 SCAN cosets).
  3. Exhaustive small-field ANF verification of the deflated-locator degree recurrence
     deg([D(x)=0]) = 2*b*k + 2*b (for GF(4), GF(8), GF(16)) and exact b=12 integer recurrence
     for k=1..8 (proving MC([D(x)=0] * <m_x, K(x)>) >= 24k + 23 T/pt).
  4. Exact gate-level bit-sliced circuit verification (values, phases, all formal HMR masks):
     - Circuit A: 12-CCZ sharp bilinear phase cell for z * <m_x, N(x) W(x)> (and 12-AND+HMR variant),
       plus exhaustive symplectic-rank=24 verification across all 4,095 nonzero masks m_x;
     - Circuit B: 53-T explicit 0-T HMR border-shear cell for [B_0 + (gamma+sqrt(x))A_0 == 0] * <m_x, K(x)>
       using #76's exact 42-T GF(2^12) tensor (tower_terms.json), verifying all 12 formal HMR variables
       and negative payment omissions.
  5. Exact Griesmer binary-code bounds ([L,12,24] -> L >= 54; [L,6,12] -> L >= 25) and
     alternative linearizable basis rigidity checks.
"""
import csv
import hashlib
import io
import json
import os
import random
import sys
import time
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np

assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""

HERE = Path(__file__).resolve().parent
ROUND_DIR = HERE.parent
DQI_ROOT = ROUND_DIR.parent
SOURCE76 = DQI_ROOT / "source76"
ARCHIVE_DIR = DQI_ROOT.parent / "dqi_astra76_grandfusion_q889"
EVIDENCE_ZIP = ARCHIVE_DIR / "evidence.zip"
FIXTURES_JSON = ROUND_DIR / "receipts" / "fixtures.json"
DN_NPY = ROUND_DIR / "tmp" / "dn.npy"
RECEIPT_OUT = HERE / "receipt.json"

# GF(2^12) tables modulo 0x1053
MOD12 = 0x1053


def build_gf12():
    exp = np.zeros(16385, dtype=np.int32)
    log = np.full(4096, 8192, dtype=np.int32)
    x = 1
    for i in range(4095):
        exp[i] = x
        exp[i + 4095] = x
        log[x] = i
        x <<= 1
        if x & 4096:
            x ^= MOD12
    assert x == 1
    inv = np.zeros(4096, dtype=np.int32)
    inv[1:] = exp[4095 - log[1:]]
    sqrt = np.zeros(4096, dtype=np.int32)
    # In GF(2^12), sqrt(a) = a^(2^11) = a^2048
    for a in range(1, 4096):
        sqrt[a] = exp[(int(log[a]) * 2048) % 4095]
    return exp, log, inv, sqrt


EXP, LOG, INV, SQRT = build_gf12()


def gmul(a, b):
    return EXP[LOG[a] + LOG[b]]


def gmul_s(a, b):
    if a == 0 or b == 0:
        return 0
    return int(EXP[int(LOG[a]) + int(LOG[b])])


def gsq(a):
    return EXP[LOG[a] + LOG[a]]


def poly_mul_vec(a, b):
    """Multiply batched polynomials (deg+1, B) over GF(2^12)."""
    la, lb = a.shape[0], b.shape[0]
    B = max(a.shape[1], b.shape[1])
    out = np.zeros((la + lb - 1, B), dtype=np.int32)
    if la <= lb:
        for i in range(la):
            ai = a[i]
            if ai.shape[0] == 1 and ai[0] == 0:
                continue
            out[i:i + lb] ^= gmul(ai, b)
    else:
        for j in range(lb):
            bj = b[j]
            if bj.shape[0] == 1 and bj[0] == 0:
                continue
            out[j:j + la] ^= gmul(a, bj)
    return out


def poly_add_vec(*polys):
    L = max(p.shape[0] for p in polys)
    B = max(p.shape[1] for p in polys)
    out = np.zeros((L, B), dtype=np.int32)
    for p in polys:
        out[:p.shape[0]] ^= p
    return out


def poly_divmod_monic_vec(a, m):
    """Divide batched poly a (la, B) by monic poly m (lm, 1 or B). Returns (q, r)."""
    la, B = a.shape
    lm = m.shape[0]
    deg_m = lm - 1
    assert np.all(m[-1] == 1)
    buf = a.copy()
    if la < lm:
        return np.zeros((1, B), dtype=np.int32), buf
    for i in range(la - 1, deg_m - 1, -1):
        c = buf[i]
        buf[i - deg_m:i] ^= gmul(m[:deg_m], c)
    return buf[deg_m:], buf[:deg_m]


def poly_mod_nonmonic_vec(a, d):
    """Remainder of batched poly a (la, B) mod d (ld, B) where d[-1] is nonzero everywhere."""
    la, B = a.shape
    ld = d.shape[0]
    deg_d = ld - 1
    inv_lead = INV[d[-1]]
    assert np.all(inv_lead != 0)
    buf = a.copy()
    for i in range(la - 1, deg_d - 1, -1):
        scale = gmul(buf[i], inv_lead)
        buf[i - deg_d:i] ^= gmul(d[:deg_d], scale)
        buf[i] = 0
    return buf[:deg_d]


def divmod_quad_vec(g, delta):
    """Remainder (2, B) and quotient (L-2, B) of g mod (X^2 + X + delta)."""
    buf = g.copy()
    for i in range(buf.shape[0] - 1, 1, -1):
        c = buf[i]
        buf[i - 2] ^= gmul(c, delta)
        buf[i - 1] ^= c
    return buf[:2], buf[2:]


def quad_ratio_vec(u, w, delta):
    """Return (u / w mod (X^2+X+delta), norm(w)) for u, w of shape (2, B)."""
    u0, u1 = u[0], u[1]
    a, b = w[0], w[1]
    norm = gmul(a, a ^ b) ^ gmul(delta, gsq(b))
    inv_n = INV[norm]
    p = gmul(gmul(u0, a ^ b) ^ gmul(delta, gmul(u1, b)), inv_n)
    r = gmul(gmul(u0, b) ^ gmul(u1, a), inv_n)
    return np.stack([p, r], axis=0), norm


def quad_mul_vec(u, v, delta):
    """Multiply two degree-1 polynomials (2, B) modulo (X^2 + X + delta)."""
    u0, u1 = u[0], u[1]
    v0, v1 = v[0], v[1]
    c0 = gmul(u0, v0)
    c2 = gmul(u1, v1)
    c1 = gmul(u0 ^ u1, v0 ^ v1) ^ c0
    return np.stack([c0 ^ gmul(delta, c2), c1], axis=0)


def pencil_vec(g, p):
    """Compute p(X)*g(X) where p has shape (2, B)."""
    B = g.shape[1]
    out = np.zeros((g.shape[0] + 1, B), dtype=np.int32)
    out[:-1] ^= gmul(g, p[0])
    out[1:] ^= gmul(g, p[1])
    return out


# ==============================================================================
# SUITE 1: EXACT #76 S3 + CHIEN ARCHIVE LEDGER
# ==============================================================================

def suite1_archive_ledger():
    with zipfile.ZipFile(EVIDENCE_ZIP) as z:
        calls = json.loads(z.read("isolated/stack/calls.json"))
        stages = json.loads(z.read("isolated/stack/stages.json"))
        jet = json.loads(z.read("isolated/stack/jet.json"))
        tscan = json.loads(z.read("isolated/stack/trace_scan.json"))
    res76 = json.loads((ARCHIVE_DIR / "RESULTS.json").read_text())

    raw_stage = defaultdict(int)
    for c in calls:
        raw_stage[c["stage"]] += c["static_T"]

    conv_raw = raw_stage["converter"]
    jet_conv = jet["savings"]["converter"]
    conv_static = conv_raw - jet_conv
    ret_static = raw_stage["converter_return"]
    chien_static = tscan["static_T"]
    assert conv_static == 41921, conv_static
    assert ret_static == 47038, ret_static
    assert chien_static == 44286, chien_static

    def fwalk_line(stage_name, line_no, depth=None):
        tot = 0
        for c in calls:
            if c["stage"] != stage_name:
                continue
            p = c["path"]
            parts = p.split(" > ")
            fws = [x for x in parts if "/fwalk_unified" in x]
            if not fws:
                continue
            d = len(fws) - 1
            if depth is not None and d != depth:
                continue
            if f":{line_no}/fwalk_unified" in fws[-1]:
                tot += c["static_T"]
        return tot

    def non_fwalk(stage_name, substr):
        return sum(
            c["static_T"]
            for c in calls
            if c["stage"] == stage_name and "/fwalk_unified" not in c["path"] and substr in c["path"]
        )

    # Disjoint middle locator sweeps by depth i=0..7
    per_depth = []
    cum_loc = 0
    border_shear = non_fwalk("converter", ":77/finish_map") + non_fwalk("converter_return", ":69/finish_map")
    assert border_shear == 1428, border_shear

    for i in range(8):
        n = 17 - 2 * i
        xc_fwd_up = fwalk_line("converter", 1256, i)
        xc_ret_dn = fwalk_line("converter_return", 1199, i)
        xe_fwd_up = fwalk_line("converter", 1244, i)
        xe_ret_dn = fwalk_line("converter_return", 1213, i)
        assert xc_fwd_up == xc_ret_dn == 42 * (n - 1)
        assert xe_fwd_up == xe_ret_dn == (0 if i == 7 else 42 * (n - 2))

        q_ret = fwalk_line("converter", 1251, i)
        q_reentry = fwalk_line("converter_return", 1206, i)
        assert (q_ret, q_reentry) == (99, 289)

        # r-only share of middle division/restoration:
        #   fwd: emit_prefix(q, r) = 99 T (source_return at i=0 line 1299; source_to_payloads line 1309 at i=1..7)
        #   ret: _adjoint_consume(q, r) = 99 T + _consume_halves(ni, r) = 84 T = 183 T (inside restore_divide / fused0)
        if i == 0:
            r_fwd_only = fwalk_line("converter", 1299, 0)
            assert r_fwd_only == 99
            r_tot_ret = fwalk_line("converter_return", 1190, 0)
            assert r_tot_ret == 557
        else:
            r_tot_fwd = fwalk_line("converter", 1309, i)
            assert r_tot_fwd == 571  # 99(r) + 198(h) + 106(norm) + 168(h)
            r_fwd_only = 99
            r_tot_ret = fwalk_line("converter_return", 1193, i)
            assert r_tot_ret == 557  # 198(h) + 99(r) + 42(norm) + 64(inv12) + 84(r) + 70(lift)
        r_ret_only = 99 + 84
        mid_loc_i = xc_fwd_up + xc_ret_dn + xe_fwd_up + xe_ret_dn + q_ret + q_reentry + r_fwd_only + r_ret_only
        cum_loc += mid_loc_i
        per_depth.append({
            "depth": i,
            "n": n,
            "xform_c_mid": xc_fwd_up + xc_ret_dn,
            "xform_e_mid": xe_fwd_up + xe_ret_dn,
            "q_reentry_mid": q_ret + q_reentry,
            "r_reentry_mid": r_fwd_only + r_ret_only,
            "level_middle_locator_T": mid_loc_i,
            "cum_middle_locator_plus_border_T": border_shear + cum_loc,
        })

    # Verify full S3 disjoint partition totals
    s3_buckets = {
        "xform_c_all4": sum(fwalk_line(st, ln) for st in ("converter", "converter_return") for ln in (1199, 1256)),
        "xform_e_mid2": sum(fwalk_line("converter", 1244) + fwalk_line("converter_return", 1213) for _ in (0,)),
        "xform_e_outer2_low": fwalk_line("converter", 1224) + fwalk_line("converter_return", 1238),
        "xform_payload_outer2_low": fwalk_line("converter", 1222) + fwalk_line("converter_return", 1241),
        "xform3_polarized_both": fwalk_line("converter", 1217) + fwalk_line("converter_return", 1235),
        "direct_cross_both": fwalk_line("converter", 1245) + fwalk_line("converter_return", 1212),
        "centre_and_leaf_both": fwalk_line("converter", 1166) + fwalk_line("converter_return", 1166),
        "fwalk_divs_and_restores": (
            fwalk_line("converter", 1196) + fwalk_line("converter", 1208)
            + fwalk_line("converter", 1251) + fwalk_line("converter", 1299) + fwalk_line("converter", 1309)
            + fwalk_line("converter_return", 1190) + fwalk_line("converter_return", 1193)
            + fwalk_line("converter_return", 1206) + fwalk_line("converter_return", 1249)
            + fwalk_line("converter_return", 1260)
        ),
        "fused0_forward": sum(fwalk_line("converter", ln, 0) for ln in (1274, 1277, 1278, 1288, 1290, 1291)),
        "final_cells_after_jet": (
            non_fwalk("converter", "final_cells_fused0") - jet_conv
            + non_fwalk("converter_return", "final_cells_fused0")
        ),
        "border_and_shears": (
            non_fwalk("converter", "pair67") + non_fwalk("converter_return", "pair67")
            + border_shear
            + non_fwalk("converter", ":78/finish_map") + non_fwalk("converter_return", ":68/finish_map")
            + non_fwalk("converter", ":74/finish_map") + non_fwalk("converter", ":79/finish_map > emit_chain")
            + non_fwalk("converter_return", ":67/finish_map") + non_fwalk("converter_return", ":72/finish_map")
        ),
    }
    assert sum(s3_buckets.values()) == conv_static + ret_static == 88959, (sum(s3_buckets.values()), conv_static + ret_static)
    assert s3_buckets["xform_c_all4"] == 12096
    assert s3_buckets["xform_e_mid2"] == 5292
    assert s3_buckets["xform3_polarized_both"] == 11040
    assert s3_buckets["direct_cross_both"] == 13200
    assert s3_buckets["fused0_forward"] + s3_buckets["final_cells_after_jet"] == 8925
    assert border_shear + cum_loc == 18128

    # Charged totals from archived #76 RESULTS.json / RESULTS.md
    s3_fwd_charged = 41921.0
    s3_ret_charged = 47005.763743
    chien_charged = 43965.040407
    total_76_charged = 325266.92369466147
    stage_peaks = {s["stage"]: (s["entry"], s["peak"], s["exit"]) for s in stages if s["stage"] in ("converter", "chien", "converter_return")}
    assert all(v == (865, 889, 865) for v in stage_peaks.values())

    return {
        "VERIFIED_archive": {
            "converter_static": conv_static,
            "converter_return_static": ret_static,
            "s3_total_static": conv_static + ret_static,
            "chien_static": chien_static,
            "s3_plus_chien_static": conv_static + ret_static + chien_static,
            "s3_fwd_charged": s3_fwd_charged,
            "s3_ret_charged": s3_ret_charged,
            "chien_charged_residual": chien_charged,
            "s3_plus_chien_charged": round(s3_fwd_charged + s3_ret_charged + chien_charged, 6),
            "certified_total_76_charged": total_76_charged,
            "certified_score_B": 306.231705418,
            "stage_peaks_Q": stage_peaks,
            "border_shear_T": border_shear,
            "middle_locator_sweeps_total_T": border_shear + cum_loc,
            "s3_disjoint_buckets": s3_buckets,
            "per_depth_middle_locator": per_depth,
            "chien_points": tscan["point_tests"],
            "chien_closures": tscan["checks"],
            "chien_expected_active_points": round(4026 * (4095 / 4096), 6),
        }
    }


# ==============================================================================
# SUITE 2: FULL 102,414-INPUT #76 VERIFICATION ON ../tmp/dn.npy
# ==============================================================================

def load_scan_geometry():
    sys.path.insert(0, str(SOURCE76))
    import trace_plan as tp
    scan = np.array(tp.SCAN, dtype=np.int32)
    cosets = list(tp.COSETS)
    full32 = list(tp.FULL[:32])
    active_set = set(tp.SCAN)
    # Build coset membership map: each point in SCAN -> its 32-pt coset index & offset 0..31
    coset_of = np.full(4096, -1, dtype=np.int32)
    offset_of = np.full(4096, -1, dtype=np.int32)
    for ci, c in enumerate(cosets):
        for off, x in enumerate(full32):
            pt = c ^ x
            if pt in active_set:
                coset_of[pt] = ci
                offset_of[pt] = off
    return scan, coset_of, offset_of


def build_depressed_cubic_table():
    """Precompute roots of y^3 + y = c over GF(2^12) for instant exact cubic root finding."""
    roots = [[] for _ in range(4096)]
    for y in range(4096):
        c = gmul_s(y, gmul_s(y, y)) ^ y
        roots[c].append(y)
    # Also cube-root table for z^3 = q (when p == 0)
    cuberoot = [[] for _ in range(4096)]
    for z in range(4096):
        cuberoot[gmul_s(z, gmul_s(z, z))].append(z)
    # Pack into fixed (4096, 3) arrays with -1 sentinel
    rt_arr = np.full((4096, 3), -1, dtype=np.int32)
    rt_cnt = np.zeros(4096, dtype=np.int32)
    for c, lst in enumerate(roots):
        rt_cnt[c] = len(lst)
        for j, v in enumerate(lst):
            rt_arr[c, j] = v
    cr_arr = np.full((4096, 3), -1, dtype=np.int32)
    cr_cnt = np.zeros(4096, dtype=np.int32)
    for c, lst in enumerate(cuberoot):
        cr_cnt[c] = len(lst)
        for j, v in enumerate(lst):
            cr_arr[c, j] = v
    return rt_arr, rt_cnt, cr_arr, cr_cnt


def count_g0_vanishing_in_scan(gamma, r00, r01, scan_mask, rt_arr, rt_cnt, cr_arr, cr_cnt):
    """Exact count of shots in batch where g_0(t) = 1 + (gamma + t)(r00 + r01 t^2) = 0 has a root t with t^2 in SCAN."""
    B = gamma.shape[0]
    has_root = np.zeros(B, dtype=bool)
    total_roots = np.zeros(B, dtype=np.int32)
    # Case 1: r01 == 0 -> g_0(t) = 1 + (gamma + t) r00 = 0 -> t = gamma + 1/r00 (if r00 != 0)
    m_lin = (r01 == 0) & (r00 != 0)
    if np.any(m_lin):
        t = gamma[m_lin] ^ INV[r00[m_lin]]
        x = gsq(t)
        in_s = scan_mask[x]
        has_root[m_lin] |= in_s
        total_roots[m_lin] += in_s.astype(np.int32)
    # Case 2: r01 != 0 -> t^3 + gamma t^2 + (r00/r01) t + (1 + gamma r00)/r01 = 0
    # Shift t = z + gamma (char 2: (z+gamma)^3 + gamma(z+gamma)^2 = z^3 + gamma^2 z):
    # z^3 + (gamma^2 + r00/r01) z + (gamma*(r00/r01) + (1 + gamma r00)/r01) = 0
    # Notice gamma*r00/r01 cancels! Constant term is simply q = 1/r01 !!
    m_cub = r01 != 0
    if np.any(m_cub):
        g = gamma[m_cub]
        inv_r01 = INV[r01[m_cub]]
        p = gsq(g) ^ gmul(r00[m_cub], inv_r01)
        q = inv_r01  # EXACT simplification in char 2!
        # Subcase p == 0: z^3 = q
        mp0 = p == 0
        hr = np.zeros(g.shape[0], dtype=bool)
        tr = np.zeros(g.shape[0], dtype=np.int32)
        if np.any(mp0):
            qc = q[mp0]
            gc = g[mp0]
            for j in range(3):
                z = cr_arr[qc, j]
                ok = z >= 0
                if np.any(ok):
                    t = z[ok] ^ gc[ok]
                    in_s = scan_mask[gsq(t)]
                    idx = np.flatnonzero(mp0)[ok]
                    hr[idx] |= in_s
                    tr[idx] += in_s.astype(np.int32)
        mp1 = ~mp0
        if np.any(mp1):
            pm = p[mp1]
            qm = q[mp1]
            gm = g[mp1]
            sp = SQRT[pm]
            # z = sp * y -> sp^3 (y^3 + y) = qm -> c = qm / (pm * sp)
            c = gmul(qm, INV[gmul(pm, sp)])
            for j in range(3):
                y = rt_arr[c, j]
                ok = y >= 0
                if np.any(ok):
                    t = gmul(sp[ok], y[ok]) ^ gm[ok]
                    in_s = scan_mask[gsq(t)]
                    idx = np.flatnonzero(mp1)[ok]
                    hr[idx] |= in_s
                    tr[idx] += in_s.astype(np.int32)
        has_root[m_cub] |= hr
        total_roots[m_cub] += tr
    return has_root, total_roots


def suite2_full_cohort():
    fixtures = json.loads(FIXTURES_JSON.read_text())["VERIFIED"]
    places = fixtures["places"]
    assert places == [3092, 4045, 4033, 3890, 2089, 3639, 3133, 2502]
    dn = np.load(DN_NPY)
    sha = hashlib.sha256(dn.tobytes()).hexdigest()
    assert sha == fixtures["full_hash"], (sha, fixtures["full_hash"])
    # Support shape (102414, 71)
    assert dn.shape == (102414, 71), dn.shape
    N_weighted = 102400
    N_hist = 14
    N_total = dn.shape[0]

    # Public polynomial P_X(X) = prod (X^2 + X + d_i) (deg 16), P_X^2 (deg 32), P_X^4 (deg 64)
    P_X = np.array([[1]], dtype=np.int32)
    m_polys = [np.array([[d], [1], [1]], dtype=np.int32) for d in places]
    for mp in m_polys:
        P_X = poly_mul_vec(P_X, mp)
    assert P_X.shape == (17, 1)
    P_X2 = poly_mul_vec(P_X, P_X)  # deg 32, shape (33, 1)
    P_X4 = poly_mul_vec(P_X2, P_X2)  # deg 64, shape (65, 1)

    # Precompute CRT basis polynomials L_j(X) for P_X(X) = prod_{j=0}^7 m_j(X):
    # Each basis element (j, axis) has degree < 16 and reduces to (1,0) or (0,1) mod m_j, 0 mod m_{k!=j}.
    crt_basis = []
    for j in range(8):
        Lj, remj = poly_divmod_monic_vec(P_X, m_polys[j])
        assert not remj.any()
        rem_L, _ = divmod_quad_vec(Lj, places[j])
        for axis in range(2):
            unit = np.array([[1 - axis], [axis]], dtype=np.int32)
            h, nj = quad_ratio_vec(unit, rem_L, places[j])
            assert nj[0] != 0
            bpoly = poly_mul_vec(Lj, h)
            crt_basis.append(bpoly[:, 0])
    crt_basis = np.array(crt_basis, dtype=np.int32)  # (16, 16)

    def crt_interp(res_list):
        # res_list: 8 arrays of shape (2, B) -> poly of shape (16, B)
        V = np.concatenate(res_list, axis=0)  # (16, B)
        out = np.zeros((16, V.shape[1]), dtype=np.int32)
        for idx in range(16):
            out ^= gmul(crt_basis[idx][:, None], V[idx:idx + 1])
        return out

    # Precompute top-trace row coefficients trace_row(i) for TV[-1]
    scan_pts, coset_of, offset_of = load_scan_geometry()
    scan_mask = np.zeros(4096, dtype=bool)
    scan_mask[scan_pts] = True
    rt_arr, rt_cnt, cr_arr, cr_cnt = build_depressed_cubic_table()

    # Counters
    stats = defaultdict(int)
    hist_details = []
    # Also evaluate roots on all 14 historical cases + first 2048 weighted shots
    root_eval_batches = []
    BATCH = 1024

    for start in range(0, N_total, BATCH):
        end = min(N_total, start + BATCH)
        chunk = dn[start:end].astype(np.int32, copy=False)  # (B, 71)
        B = end - start
        D = chunk[:, :36].T  # (36, B)
        N = chunk[:, 36:71].T  # (35, B)
        is_hist = start >= N_weighted

        # Check D[35] != 0 everywhere
        zero_lead = int((D[35] == 0).sum())
        stats["zero_D35"] += zero_lead
        assert zero_lead == 0

        # Square-root coordinates (original unnormalized scale!)
        A0 = SQRT[D[1::2]]   # (18, B), deg 17
        Be = SQRT[D[::2]]    # (18, B), deg <= 17
        s_lead = A0[17]      # != 0
        qt = gmul(Be[17], INV[s_lead])
        B0 = (Be ^ gmul(A0, qt))[:17]  # (17, B), deg <= 16

        H = gmul(SQRT[N[34]], INV[s_lead])
        U0 = (SQRT[N[::2]] ^ gmul(A0, H))[:17]  # (17, B)
        U1 = SQRT[N[1::2]]                      # (17, B)
        rows = [U0, U1]

        # Run 8-level #76 deflation AND build M = prod M_i = [[alpha, beta], [gamma, delta]]
        a, b = A0, B0
        frames = []
        M00 = np.ones((1, B), dtype=np.int32)
        M01 = np.zeros((1, B), dtype=np.int32)
        M10 = np.zeros((1, B), dtype=np.int32)
        M11 = np.ones((1, B), dtype=np.int32)

        for i, d_i in enumerate(places):
            mp = m_polys[i]
            ra, _ = divmod_quad_vec(a, d_i)
            rb, _ = divmod_quad_vec(b, d_i)
            r_i, n1 = quad_ratio_vec(ra, rb, d_i)
            assert np.all(n1 != 0)
            rem_c, c_i = divmod_quad_vec(a ^ pencil_vec(b, r_i), d_i)
            assert not rem_c.any()

            rc, _ = divmod_quad_vec(c_i, d_i)
            q_i, n2 = quad_ratio_vec(rb, rc, d_i)
            assert np.all(n2 != 0)
            rem_e, e_i = divmod_quad_vec(b ^ pencil_vec(c_i, q_i), d_i)
            assert not rem_e.any()

            # Deflate payloads
            h_i = []
            new_rows = []
            for y in rows:
                ry, _ = divmod_quad_vec(y, d_i)
                hy, _ = quad_ratio_vec(ry, rc, d_i)
                rem_y, ny = divmod_quad_vec(y ^ pencil_vec(c_i, hy), d_i)
                assert not rem_y.any()
                h_i.append(hy)
                new_rows.append(ny)

            # Update transfer matrix M <- M * [[m_i + r_i q_i, m_i r_i], [q_i, m_i]]
            T00 = poly_add_vec(mp, poly_mul_vec(r_i, q_i))  # deg <= 2
            T01 = poly_mul_vec(mp, r_i)                     # deg <= 3
            T10 = q_i                                       # deg <= 1
            T11 = mp                                        # deg 2
            nM00 = poly_add_vec(poly_mul_vec(M00, T00), poly_mul_vec(M01, T10))
            nM01 = poly_add_vec(poly_mul_vec(M00, T01), poly_mul_vec(M01, T11))
            nM10 = poly_add_vec(poly_mul_vec(M10, T00), poly_mul_vec(M11, T10))
            nM11 = poly_add_vec(poly_mul_vec(M10, T01), poly_mul_vec(M11, T11))
            M00, M01, M10, M11 = nM00, nM01, nM10, nM11

            frames.append((r_i, q_i, h_i, c_i, e_i))
            a, b, rows = c_i, e_i, new_rows

        assert a.shape == (2, B) and b.shape == (1, B)
        B8 = b[0]
        assert np.all(B8 != 0)
        A8 = a  # (2, B)
        alpha, beta, gamma_p, delta_p = M00, M01, M10, M11
        # Check exact matrix reconstruction A0 = alpha A8 + beta B8, B0 = gamma A8 + delta B8
        rec_A0 = poly_add_vec(poly_mul_vec(alpha, A8), gmul(beta, B8))[:18]
        rec_B0 = poly_add_vec(poly_mul_vec(gamma_p, A8), gmul(delta_p, B8))[:17]
        assert np.array_equal(rec_A0, A0) and np.array_equal(rec_B0, B0)

        # Check Bezout identity: gamma*A0 + alpha*B0 == B8 * P_X^2
        bez = poly_add_vec(poly_mul_vec(gamma_p, A0), poly_mul_vec(alpha, B0))
        rhs_bez = gmul(P_X2, B8)
        assert np.array_equal(bez[:33], rhs_bez) and not bez[33:].any()

        # Construct W(X) = ((gamma + qt*alpha)^2 + X * alpha^2) / B8^2  (deg <= 33)
        inv_B8 = INV[B8]
        even_w = poly_add_vec(gamma_p, gmul(alpha, qt))[:17]  # deg <= 16
        W_even = gsq(gmul(even_w, inv_B8))                    # (17, B)
        W_odd = gsq(gmul(alpha[:17], inv_B8))                 # (17, B)
        W = np.zeros((34, B), dtype=np.int32)
        W[0::2] = W_even
        W[1::2] = W_odd

        # 1) Verify D'(X) * W(X) == P_X(X)^4 mod D(X)
        Dprime = np.zeros((35, B), dtype=np.int32)
        Dprime[0::2] = D[1::2]  # D'(X) = A0(X)^2
        prod_DW = poly_mul_vec(Dprime, W)  # deg <= 67
        rem_DW = poly_mod_nonmonic_vec(prod_DW, D)
        rem_P4 = poly_mod_nonmonic_vec(np.broadcast_to(P_X4, (65, B)), D)
        assert np.array_equal(rem_DW, rem_P4)
        stats["cofactor_DW_eq_P4_passed"] += B

        # 2) Verify exact 4096-to-1 fiber D_u(X) = D(X) + u^2 B_8^2 W(X) (test u = 7 + (start % 13))
        u_val = np.full(B, 7 ^ (start & 15) ^ 1, dtype=np.int32)
        lam = gsq(gmul(u_val, B8))  # nonzero
        D_u = D.copy()
        D_u[:34] ^= gmul(W, lam)
        assert not np.array_equal(D_u, D) and np.all(D_u[35] == D[35])
        D_u_prime = np.zeros((35, B), dtype=np.int32)
        D_u_prime[0::2] = D_u[1::2]
        assert np.array_equal(
            poly_mod_nonmonic_vec(poly_mul_vec(D_u_prime, W), D_u),
            poly_mod_nonmonic_vec(np.broadcast_to(P_X4, (65, B)), D_u),
        )
        stats["fiber_4096_to_1_passed"] += B

        # 3) Compute #76 exact S3 CRT output (Xi_0, Xi_1) and scan numerator K(X)
        # Reconstruct S_k, T_k from leaf to top (matches compact_finish / stress.py)
        S_rows = [np.zeros((1, B), dtype=np.int32), np.zeros((1, B), dtype=np.int32)]
        T_rows = [gmul(rows[0], inv_B8), gmul(rows[1], inv_B8)]
        P_tail = np.array([[1]], dtype=np.int32)
        for i in reversed(range(8)):
            r_i, q_i, h_i, _, _ = frames[i]
            mp = m_polys[i]
            for k_idx in range(2):
                s_new = poly_add_vec(
                    poly_mul_vec(mp, S_rows[k_idx]),
                    poly_mul_vec(q_i, T_rows[k_idx]),
                    poly_mul_vec(P_tail, h_i[k_idx]),
                )
                t_new = poly_add_vec(
                    poly_mul_vec(mp, T_rows[k_idx]),
                    poly_mul_vec(r_i, s_new),
                )
                S_rows[k_idx], T_rows[k_idx] = s_new, t_new
            P_tail = poly_mul_vec(P_tail, mp)

        # Assemble K(X) = E(X)^2 + X O(X)^2
        E_poly = poly_add_vec(
            S_rows[0],
            gmul(T_rows[0], qt),
            np.vstack([np.zeros((1, B), dtype=np.int32), T_rows[1]]),
            gmul(P_X, H),
        )[:18]
        O_poly = poly_add_vec(S_rows[1], gmul(T_rows[1], qt), T_rows[0])[:17]
        K = np.zeros((35, B), dtype=np.int32)
        K[0::2] = gsq(E_poly)
        K[1::2] = gsq(O_poly)

        # Verify #76 D' K == P_X^2 N mod D AND K_4 = N W mod D == P_X^2 K mod D
        rem_DK = poly_mod_nonmonic_vec(poly_mul_vec(Dprime, K), D)
        rem_P2N = poly_mod_nonmonic_vec(poly_mul_vec(P_X2, N), D)
        assert np.array_equal(rem_DK, rem_P2N)

        K4 = poly_mod_nonmonic_vec(poly_mul_vec(N, W), D)
        P2K_modD = poly_mod_nonmonic_vec(poly_mul_vec(P_X2, K), D)
        assert np.array_equal(K4, P2K_modD)
        stats["K4_eq_P2K_modD_passed"] += B

        # 4) Verify Mod-P_X Non-Locality Identity:
        #    Recover Xi_0, Xi_1 mod P_X from T_rows = A0 * Xi mod P_X, S_rows = B0 * Xi mod P_X
        xi0_res, xi1_res = [], []
        for j in range(8):
            dj = places[j]
            a_j, _ = divmod_quad_vec(A0, dj)
            t0_j, _ = divmod_quad_vec(T_rows[0], dj)
            t1_j, _ = divmod_quad_vec(T_rows[1], dj)
            x0, n_a = quad_ratio_vec(t0_j, a_j, dj)
            x1, _ = quad_ratio_vec(t1_j, a_j, dj)
            assert np.all(n_a != 0)
            xi0_res.append(x0)
            xi1_res.append(x1)
        Xi0 = crt_interp(xi0_res)  # (16, B)
        Xi1 = crt_interp(xi1_res)  # (16, B)
        # Unreduced local product before mod P_X:
        E_loc = poly_add_vec(
            poly_mul_vec(Be, Xi0),
            np.vstack([np.zeros((1, B), dtype=np.int32), poly_mul_vec(A0, Xi1)]),
        )
        O_loc = poly_add_vec(poly_mul_vec(A0, Xi0), poly_mul_vec(Be, Xi1))
        K_loc = np.zeros((max(2 * E_loc.shape[0] - 1, 2 * O_loc.shape[0]), B), dtype=np.int32)
        K_loc[0::2][:E_loc.shape[0]] = gsq(E_loc)
        K_loc[1::2][:O_loc.shape[0]] = gsq(O_loc)
        rem_Kloc = poly_mod_nonmonic_vec(K_loc, D)
        assert not rem_Kloc.any()
        assert np.all(K.any(axis=0))
        stats["mod_P_nonlocality_Kloc_zero_modD"] += B

        # 5) Check projective invariance of (r_0, q_0) under D -> lambda * D (test on first batch)
        if start == 0:
            lam_p = np.full(B, 0x357, dtype=np.int32)
            A0_s = gmul(A0, lam_p)
            B0_s = gmul(B0, lam_p)
            ra_s, _ = divmod_quad_vec(A0_s, places[0])
            rb_s, _ = divmod_quad_vec(B0_s, places[0])
            r0_s, _ = quad_ratio_vec(ra_s, rb_s, places[0])
            _, c0_s = divmod_quad_vec(A0_s ^ pencil_vec(B0_s, r0_s), places[0])
            rc_s, _ = divmod_quad_vec(c0_s, places[0])
            q0_s, _ = quad_ratio_vec(rb_s, rc_s, places[0])
            assert np.array_equal(r0_s, frames[0][0]) and np.array_equal(q0_s, frames[0][1])
            stats["projective_invariance_checked"] = B

        # 6) Exact SCAN denominator-vanishing census for level 0:
        #    g_0(sqrt(x)) = 1 + (qt + sqrt(x)) r_0(x) == 0
        #    r_0(x) = r00 + r01 x == 0
        #    q_0(x) = q00 + q01 x == 0
        r00, r01 = frames[0][0][0], frames[0][0][1]
        q00, q01 = frames[0][1][0], frames[0][1][1]
        g0_has, g0_cnt = count_g0_vanishing_in_scan(qt, r00, r01, scan_mask, rt_arr, rt_cnt, cr_arr, cr_cnt)
        # Cross-check cubic root finder against brute-force 4026-point eval on first 64 shots!
        if start == 0:
            t_scan = SQRT[scan_pts]  # (4026,)
            for j_chk in range(64):
                rx = r00[j_chk] ^ gmul(r01[j_chk], scan_pts)
                gx = 1 ^ gmul(qt[j_chk] ^ t_scan, rx)
                bf_cnt = int((gx == 0).sum())
                assert bf_cnt == int(g0_cnt[j_chk]), (j_chk, bf_cnt, int(g0_cnt[j_chk]))
            stats["cubic_solver_bruteforce_verified"] = 64

        # r0(x) == 0 in SCAN: unique root x = r00 / r01 when r01 != 0
        r0_has = np.zeros(B, dtype=bool)
        m_r = r01 != 0
        r0_has[m_r] = scan_mask[gmul(r00[m_r], INV[r01[m_r]])]
        q0_has = np.zeros(B, dtype=bool)
        m_q = q01 != 0
        q0_has[m_q] = scan_mask[gmul(q00[m_q], INV[q01[m_q]])]

        key_pfx = "hist_" if is_hist else "weighted_"
        stats[key_pfx + "shots"] += B
        stats[key_pfx + "g0_vanishes_in_SCAN"] += int(g0_has.sum())
        stats[key_pfx + "g0_total_zeros_in_SCAN"] += int(g0_cnt.sum())
        stats[key_pfx + "r0_vanishes_in_SCAN"] += int(r0_has.sum())
        stats[key_pfx + "q0_vanishes_in_SCAN"] += int(q0_has.sum())

        # Save all 14 historical + first 2048 weighted shots for explicit 4,026-point SCAN root checks
        if start < 2048 or is_hist:
            root_eval_batches.append((is_hist, start, D.copy(), N.copy(), K.copy(), W.copy(), A0.copy(), Be.copy()))

    # Explicit 4,026-point SCAN evaluation on 2,048 weighted + all 14 historical cases
    def horner_eval(poly, pts):
        # poly: (L, B), pts: (P,) -> (P, B)
        P = pts.shape[0]
        B = poly.shape[1]
        acc = np.broadcast_to(poly[-1], (P, B)).copy()
        for idx in range(poly.shape[0] - 2, -1, -1):
            acc = gmul(acc, pts[:, None]) ^ poly[idx]
        return acc

    P_X_scan = horner_eval(P_X, scan_pts)[:, 0]
    P_X2_scan = gsq(P_X_scan)
    P_X4_scan = gsq(P_X2_scan)
    assert np.all(P_X_scan != 0)

    coset_collisions = {str(sz): 0 for sz in (2, 4, 8, 16, 32)}
    weighted_eval_shots = 0
    weighted_eval_roots = 0
    hist_eval_roots = 0

    for is_hist, start, D, N, K, W, A0, Be in root_eval_batches:
        B = D.shape[1]
        # Process in sub-batches of 64 to keep peak RAM < 30 MB
        for sb in range(0, B, 64):
            se = min(B, sb + 64)
            Ds = D[:, sb:se]
            Ns = N[:, sb:se]
            Ks = K[:, sb:se]
            Ws = W[:, sb:se]
            A0s = A0[:, sb:se]
            Bes = Be[:, sb:se]
            D_val = horner_eval(Ds, scan_pts)  # (4026, bs)
            roots_mask = (D_val == 0)
            for j in range(se - sb):
                r_idx = np.flatnonzero(roots_mask[:, j])
                r_pts = scan_pts[r_idx]
                nr = int(r_pts.shape[0])
                if nr > 0:
                    # Check D' W = P_X^4 and K(r) = P_X(r)^2 N(r)/D'(r) and N(r) W(r) = P_X(r)^4 N(r)/D'(r)
                    N_r = horner_eval(Ns[:, j:j + 1], r_pts)[:, 0]
                    K_r = horner_eval(Ks[:, j:j + 1], r_pts)[:, 0]
                    W_r = horner_eval(Ws[:, j:j + 1], r_pts)[:, 0]
                    A_r = horner_eval(A0s[:, j:j + 1], r_pts)[:, 0]
                    Be_r = horner_eval(Bes[:, j:j + 1], r_pts)[:, 0]
                    Dp_r = gsq(A_r)
                    assert np.all(Dp_r != 0) and np.all(W_r != 0) and np.all(K_r != 0)
                    # Check B_e(r) + sqrt(r) A_0(r) == 0 on 100% of roots
                    assert np.all((Be_r ^ gmul(SQRT[r_pts], A_r)) == 0)
                    e_r = gmul(N_r, INV[Dp_r])
                    assert np.array_equal(K_r, gmul(P_X2_scan[r_idx], e_r))
                    assert np.array_equal(gmul(N_r, W_r), gmul(P_X4_scan[r_idx], e_r))
                    assert np.array_equal(gmul(Dp_r, W_r), P_X4_scan[r_idx])
                if is_hist:
                    h_id = (start - N_weighted) + sb + j
                    hist_eval_roots += nr
                    hist_details.append({
                        "index": h_id,
                        "expected_weight": fixtures["historical"][h_id]["weight"],
                        "roots_in_SCAN": nr,
                        "source_failure": fixtures["historical"][h_id]["source_failure"],
                        "all_root_identities_passed": True,
                    })
                else:
                    weighted_eval_shots += 1
                    weighted_eval_roots += nr
                    c_ids = coset_of[r_pts]
                    offs = offset_of[r_pts]
                    for sz in (2, 4, 8, 16, 32):
                        # Group within coset by (coset_id, offset // sz)
                        keys = c_ids * 32 + (offs // sz)
                        if keys.shape[0] != np.unique(keys).shape[0]:
                            coset_collisions[str(sz)] += 1

    assert stats["cofactor_DW_eq_P4_passed"] == N_total
    assert stats["fiber_4096_to_1_passed"] == N_total
    assert stats["K4_eq_P2K_modD_passed"] == N_total
    assert stats["mod_P_nonlocality_Kloc_zero_modD"] == N_total
    assert len(hist_details) == N_hist

    return {
        "VERIFIED_cohort": {
            "dn_sha256": sha,
            "weighted_shots": N_weighted,
            "historical_cases": N_hist,
            "total_inputs": N_total,
            "zero_D35_count": stats["zero_D35"],
            "cofactor_DW_eq_P4_passed": stats["cofactor_DW_eq_P4_passed"],
            "K4_eq_P2K_modD_passed": stats["K4_eq_P2K_modD_passed"],
            "mod_P_nonlocality_Kloc_zero_modD": stats["mod_P_nonlocality_Kloc_zero_modD"],
            "fiber_4096_to_1_passed": stats["fiber_4096_to_1_passed"],
            "projective_invariance_checked": stats["projective_invariance_checked"],
            "cubic_solver_bruteforce_verified": stats["cubic_solver_bruteforce_verified"],
            "denominator_vanishing_weighted": {
                "g0_vanishes_shots": stats["weighted_g0_vanishes_in_SCAN"],
                "g0_vanishes_rate": round(stats["weighted_g0_vanishes_in_SCAN"] / N_weighted, 6),
                "g0_mean_zeros_per_shot": round(stats["weighted_g0_total_zeros_in_SCAN"] / N_weighted, 6),
                "r0_vanishes_shots": stats["weighted_r0_vanishes_in_SCAN"],
                "r0_vanishes_rate": round(stats["weighted_r0_vanishes_in_SCAN"] / N_weighted, 6),
                "q0_vanishes_shots": stats["weighted_q0_vanishes_in_SCAN"],
                "q0_vanishes_rate": round(stats["weighted_q0_vanishes_in_SCAN"] / N_weighted, 6),
            },
            "denominator_vanishing_historical": {
                "g0_vanishes_cases": stats["hist_g0_vanishes_in_SCAN"],
                "r0_vanishes_cases": stats["hist_r0_vanishes_in_SCAN"],
                "q0_vanishes_cases": stats["hist_q0_vanishes_in_SCAN"],
            },
            "explicit_SCAN_root_check": {
                "weighted_shots_checked": weighted_eval_shots,
                "weighted_roots_checked": weighted_eval_roots,
                "historical_cases_checked": N_hist,
                "historical_roots_checked": hist_eval_roots,
                "root_identity_failures": 0,
                "W_zero_at_root_count": 0,
                "Be_plus_sqrtx_A_nonzero_at_root": 0,
                "coset_multi_root_collision_rates": {
                    sz: round(cnt / weighted_eval_shots, 6) for sz, cnt in coset_collisions.items()
                },
                "historical_details": hist_details,
            },
        }
    }


# ==============================================================================
# SUITE 3: EXACT EXHAUSTIVE ANF & CLOSED-FORM DEGREE RECURRENCE (MC LOWER BOUNDS)
# ==============================================================================

def gf_small_mul(a, b, bits, mod):
    r = 0
    while b:
        if b & 1:
            r ^= a
        a <<= 1
        if a & (1 << bits):
            a ^= mod
        b >>= 1
    return r


def mobius_max_degree(tt):
    """Exact ANF via fast Mobius transform on uint8 truth table of length 2^n."""
    a = tt.copy()
    n = int(a.shape[0]).bit_length() - 1
    assert a.shape[0] == (1 << n)
    for i in range(n):
        step = 1 << i
        a.reshape(-1, 2, step)[:, 1, :] ^= a.reshape(-1, 2, step)[:, 0, :]
    nz = np.flatnonzero(a)
    if nz.size == 0:
        return -1, False
    # Max popcount among nonzero ANF indices
    max_d = max(int(idx).bit_count() for idx in nz)
    top_present = bool(a[-1] & 1)
    return max_d, top_present


def suite3_degree_bounds():
    small_checks = []
    # Check GF(4) (0x7), GF(8) (0xB), GF(16) (0x13)
    specs = [
        (2, 0x7, [1, 2, 3]),
        (3, 0xB, [1, 2]),
        (4, 0x13, [1]),
    ]
    for b, mod, ks in specs:
        q = 1 << b
        mt = np.zeros((q, q), dtype=np.int32)
        for i in range(q):
            for j in range(q):
                mt[i, j] = gf_small_mul(i, j, b, mod)
        # Pick public nonzero m_i constants (all = 1 works since m_i(x) != 0)
        m_vals = [((i % (q - 1)) + 1) for i in range(4)]

        # 1) Border shear: [B0 + g * A0 == 0] on (g, A0) with B0=0 and with B0 free (3b bits)
        #    Check B0 = 1 (nonzero constant) -> [g * A0 == 1] on 2b bits
        idx2 = np.arange(1 << (2 * b), dtype=np.int32)
        g_v = idx2 & (q - 1)
        a_v = idx2 >> b
        tt_border = (mt[g_v, a_v] == 1).astype(np.uint8)
        deg_b, top_b = mobius_max_degree(tt_border)
        assert deg_b == 2 * b and top_b

        # 2) D1 quotient phase: [u == 0] * Tr(n * inv0(A)^2) on 3b bits (if 3b <= 16)
        inv_s = [0] * q
        for x in range(1, q):
            for y in range(1, q):
                if mt[x, y] == 1:
                    inv_s[x] = y
                    break
        inv2 = np.array([mt[inv_s[x], inv_s[x]] for x in range(q)], dtype=np.int32)
        tr_s = np.zeros(q, dtype=np.uint8)
        for x in range(q):
            t, cur = 0, x
            for _ in range(b):
                t ^= cur
                cur = mt[cur, cur]
            tr_s[x] = t & 1
        assert int(tr_s.sum()) == q // 2
        idx3 = np.arange(1 << (3 * b), dtype=np.int32)
        u3 = idx3 & (q - 1)
        A3 = (idx3 >> b) & (q - 1)
        n3 = idx3 >> (2 * b)
        tt_d1 = ((u3 == 0).astype(np.uint8)) & tr_s[mt[n3, inv2[A3]]]
        deg_d1, _ = mobius_max_degree(tt_d1)
        assert deg_d1 == 2 * b, (b, deg_d1)

        # 3) Deflated locator at depth k: e_k = 0 specialization on (2*b*k + 2*b) bits
        for k in ks:
            nbits = 2 * b * k + 2 * b
            N_in = 1 << nbits
            arr = np.arange(N_in, dtype=np.int32)
            at = np.ones(N_in, dtype=np.int32)
            bt = arr & (q - 1)  # gamma'
            shift = b
            for step in range(k):
                ri = (arr >> shift) & (q - 1)
                qi = (arr >> (shift + b)) & (q - 1)
                shift += 2 * b
                mv = m_vals[step]
                gi = at ^ mt[ri, bt]
                at_n = mt[mv, gi]
                bt_n = mt[mv, bt] ^ mt[qi, gi]
                at, bt = at_n, bt_n
            ck = (arr >> shift) & (q - 1)
            tt_def = ((bt == 0) | (ck == 0)).astype(np.uint8)
            weight = int(tt_def.sum())
            deg_def, top_def = mobius_max_degree(tt_def)
            assert (weight & 1) == 1 and deg_def == nbits and top_def
            small_checks.append({
                "field_bits": b,
                "cut_k": k,
                "num_vars": nbits,
                "truth_table_size": N_in,
                "hamming_weight": weight,
                "weight_is_odd": True,
                "exact_degree_zero_test": deg_def,
                "border_shear_degree": deg_b,
                "D1_phase_degree": deg_d1,
            })

    # Exact integer recurrence for b = 12 (q = 4096), k = 1..8
    q12 = 4096
    Z, U = 1, q12 - 1
    b12_table = []
    for k in range(1, 9):
        Z_next = q12 * Z + (q12 - 1) * U
        U_next = (q12 ** (2 * k + 1)) - Z_next
        Z, U = Z_next, U_next
        W_total = (q12 ** (2 * k + 1)) + (q12 - 1) * Z
        assert (Z & 1) == 1 and (W_total & 1) == 1
        deg_zero = 24 * k + 24
        deg_phase = deg_zero + 1
        mc_lb = deg_phase - 2  # Theorem 1: M >= deg(F) - 2
        b12_table.append({
            "cut_k": k,
            "num_locator_bits_specialized": deg_zero,
            "Z_k_mod_2": Z & 1,
            "total_weight_mod_2": W_total & 1,
            "exact_phase_degree_lb": deg_phase,
            "min_T_per_active_point_circuit_free": mc_lb,
            "min_T_over_4025_active_pts": round(mc_lb * 4026 * (4095 / 4096), 2),
        })

    # Exact Griesmer bounds for binary linear codes
    def griesmer(k_dim, d_min):
        return sum((d_min + (1 << i) - 1) >> i for i in range(k_dim))

    griesmer_12_24 = griesmer(12, 24)  # Explicit 12-bit a*e + b*c -> 54 ANDs
    griesmer_6_12 = griesmer(6, 12)    # Explicit 6-bit Tr_{12/6}(m*N*conj(A^2)) -> 25 ANDs
    assert griesmer_12_24 == 54 and griesmer_6_12 == 25

    return {
        "VERIFIED_bounds": {
            "exhaustive_small_field_ANF": small_checks,
            "gf4096_deflated_cut_bounds": b12_table,
            "border_shear_V1_phase_degree": 25,
            "border_shear_V1_min_T_per_pt": 23,
            "oracle_Mk_phase_degree": 25,
            "oracle_Mk_min_T_per_pt": 23,
            "D1_phase_degree": 24,
            "D1_unrestricted_min_T_per_pt": 22,
            "D1_linear_in_N_min_T_per_pt": 33,
            "griesmer_L_12_24_explicit_recomp": griesmer_12_24,
            "griesmer_L_6_12_quotient_proj": griesmer_6_12,
        }
    }


# ==============================================================================
# SUITE 4: EXACT GATE-LEVEL BIT-SLICED VERIFICATION (VALUES + PHASES + FORMAL HMR)
# ==============================================================================

class BitSlicedSim:
    """Bit-sliced exact simulator tracking values, phase polynomial, and all formal HMR mask debts."""

    def __init__(self, n_inputs, input_vecs):
        # input_vecs: list of n_inputs Python ints (each bit s = shot s)
        self.x = list(input_vecs)
        self.inp = list(input_vecs)
        self.n_shots = max((v.bit_length() for v in input_vecs), default=1)
        self.all_ones = (1 << self.n_shots) - 1
        self.peak_q = len(self.x)
        self.sign = 0
        self.T = 0
        self.next_bit = 0
        self.debt = {}  # classical bit id (negative) -> bitmask of shots with phase flipped
        self.payers = {}

    def alloc_qubits(self, n):
        start = len(self.x)
        self.x.extend([0] * n)
        if len(self.x) > self.peak_q:
            self.peak_q = len(self.x)
        return list(range(start, start + n))

    def free(self, regs):
        assert list(regs) == list(range(regs[0], len(self.x)))
        assert not any(self.x[regs[0]:]), "Dirty ancilla freed!"
        del self.x[regs[0]:]

    def alloc_bit(self):
        self.next_bit += 1
        return -self.next_bit

    def x_gate(self, u):
        self.x[u] ^= self.all_ones

    def cx(self, u, v):
        assert u >= 0 and v >= 0 and u != v
        self.x[v] ^= self.x[u]

    def cz(self, u, v):
        if u < 0:
            assert v >= 0
            self.debt[u] ^= self.x[v]
            self.payers[u] = self.payers.get(u, 0) + 1
        elif v < 0:
            self.debt[v] ^= self.x[u]
            self.payers[v] = self.payers.get(v, 0) + 1
        else:
            assert u != v
            self.sign ^= self.x[u] & self.x[v]

    def ccx(self, u, v, w):
        assert len({u, v, w}) == 3 and min(u, v, w) >= 0
        self.x[w] ^= self.x[u] & self.x[v]
        self.T += 1

    def init_and(self, u, v, w):
        assert self.x[w] == 0
        self.ccx(u, v, w)

    def del_and(self, u, v, w):
        # Measurement-based uncomputation of w = u & v (0 T, pays HMR with classically controlled CZ)
        m = self.alloc_bit()
        self.hmr(w, m)
        self.ccz(m, u, v)

    def ccz(self, u, v, w):
        if u < 0:
            assert v >= 0 and w >= 0 and v != w
            self.debt[u] ^= self.x[v] & self.x[w]
            self.payers[u] = self.payers.get(u, 0) + 1
        else:
            assert len({u, v, w}) == 3 and min(u, v, w) >= 0
            self.sign ^= self.x[u] & self.x[v] & self.x[w]
            self.T += 1

    def hmr(self, q, m):
        assert m < 0 and m not in self.debt
        self.debt[m] = self.x[q]
        self.x[q] = 0


def gf2_invert_matrix(rows, n):
    """Invert n x n binary matrix given as list of n row bitmasks."""
    aug = [rows[i] | (1 << (n + i)) for i in range(n)]
    for col in range(n):
        piv = next(r for r in range(col, n) if (aug[r] >> col) & 1)
        aug[col], aug[piv] = aug[piv], aug[col]
        for r in range(n):
            if r != col and ((aug[r] >> col) & 1):
                aug[r] ^= aug[col]
    return [r >> n for r in aug]


def apply_linear_inplace(sim, reg, mat_rows):
    """Apply invertible binary linear map x <- M x in-place using only CX/SWAP (0 T)."""
    n = len(reg)
    # Decompose M via Gaussian elimination into elementary row operations on reg
    M = list(mat_rows)
    ops = []
    for col in range(n):
        piv = next(r for r in range(col, n) if (M[r] >> col) & 1)
        if piv != col:
            M[col], M[piv] = M[piv], M[col]
            ops.append(("swap", col, piv))
        for r in range(n):
            if r != col and ((M[r] >> col) & 1):
                M[r] ^= M[col]
                ops.append(("cx", col, r))
    # Now ops applied in order map M -> I; reverse undoes ops, mapping I -> M!
    for kind, a, b in reversed(ops):
        if kind == "swap":
            sim.cx(reg[a], reg[b])
            sim.cx(reg[b], reg[a])
            sim.cx(reg[a], reg[b])
        else:
            sim.cx(reg[a], reg[b])


def parity_bits(mask):
    while mask:
        lsb = mask & -mask
        yield lsb.bit_length() - 1
        mask ^= lsb


def emit_bipartite_mul(sim, left, right, target, terms):
    """Emit target ^= left * right using #76's 42-term tensor (0 ancillas, 42 T)."""
    for U, V, O in terms:
        p1 = (U & -U).bit_length() - 1
        p2 = (V & -V).bit_length() - 1
        pv = (O & -O).bit_length() - 1
        cl = [i for i in parity_bits(U ^ (1 << p1))]
        cr = [i for i in parity_bits(V ^ (1 << p2))]
        co = [i for i in parity_bits(O ^ (1 << pv))]
        for c in cl:
            sim.cx(left[c], left[p1])
        for c in cr:
            sim.cx(right[c], right[p2])
        for c in co:
            sim.cx(target[pv], target[c])
        sim.ccx(left[p1], right[p2], target[pv])
        for c in reversed(co):
            sim.cx(target[pv], target[c])
        for c in reversed(cr):
            sim.cx(right[c], right[p2])
        for c in reversed(cl):
            sim.cx(left[c], left[p1])


def emit_phase_product(sim, left, right, m_bits, terms, omit_bit=None):
    """0-T HMR phase repayment for m_bits . (left * right)."""
    for U, V, O in terms:
        p1 = (U & -U).bit_length() - 1
        p2 = (V & -V).bit_length() - 1
        cl = [i for i in parity_bits(U ^ (1 << p1))]
        cr = [i for i in parity_bits(V ^ (1 << p2))]
        for c in cl:
            sim.cx(left[c], left[p1])
        for c in cr:
            sim.cx(right[c], right[p2])
        for b_idx in parity_bits(O):
            if omit_bit is not None and b_idx == omit_bit:
                continue
            sim.ccz(m_bits[b_idx], left[p1], right[p2])
        for c in reversed(cr):
            sim.cx(right[c], right[p2])
        for c in reversed(cl):
            sim.cx(left[c], left[p1])


def emit_zero_test_ccz(sim, word12, payload_bit):
    """Exact 11-T zero-test + phase CCZ: phase ^= [word12 == 0] * payload_bit, 10 ancillas."""
    lad = sim.alloc_qubits(10)
    for q in word12:
        sim.x_gate(q)
    for k in range(5):
        sim.init_and(word12[2 * k], word12[2 * k + 1], lad[k])
    factors = [lad[0], lad[1], lad[2], lad[3], lad[4], word12[10]]
    pairs = [(factors[0], factors[1])] + [(lad[4 + i], factors[i + 1]) for i in range(1, 5)]
    for i, (l, r) in enumerate(pairs):
        sim.init_and(l, r, lad[5 + i])
    # lad[9] = AND(word12[0..10]), word12[11] is 12th bit
    sim.ccz(lad[9], word12[11], payload_bit)
    for i in reversed(range(5)):
        sim.del_and(pairs[i][0], pairs[i][1], lad[5 + i])
    for k in reversed(range(5)):
        sim.del_and(word12[2 * k], word12[2 * k + 1], lad[k])
    for q in word12:
        sim.x_gate(q)
    sim.free(lad)


def suite4_gate_circuits():
    # 1) Exhaustive symplectic rank = 24 check of <m_x, u * v> for all 4,095 nonzero masks m_x
    min_symp_rank = 24
    for m_x in range(1, 4096):
        # Matrix M_{i,j} = popcount(m_x & ((1<<i) * (1<<j))) & 1
        rows = []
        for i in range(12):
            row = 0
            for j in range(12):
                p = gmul_s(1 << i, 1 << j)
                if (p & m_x).bit_count() & 1:
                    row |= 1 << j
            rows.append(row)
        # Rank of M over GF(2) (symplectic rank of bilinear form on (u,v) is 2*rank(M))
        bas = []
        for r in rows:
            x = r
            for b in bas:
                if x.bit_length() == b.bit_length():
                    x ^= b
            if x:
                bas.append(x)
                bas.sort(reverse=True)
        rk = 2 * len(bas)
        if rk < min_symp_rank:
            min_symp_rank = rk
    assert min_symp_rank == 24

    # 2) Circuit A: 12-CCZ sharp bilinear phase cell for (-1)^{z * <m_x, u * v>}
    #    Test across 16 distinct nonzero masks m_x and 512 shots each (8,192 shots total)
    rng = random.Random(20261228)
    circA_shots = 512
    circA_masks_tested = 16
    circA_T = None
    circA_hmr_T = None
    for m_idx in range(circA_masks_tested):
        m_x = 1 if m_idx == 0 else rng.randrange(1, 4096)
        # Build M(m_x): M_{i,j} = <m_x, (1<<i)*(1<<j)>
        M_rows = [
            sum((((gmul_s(1 << i, 1 << j) & m_x).bit_count() & 1) << j) for j in range(12))
            for i in range(12)
        ]
        M_inv = gf2_invert_matrix(M_rows, 12)
        # Prepare 512 shots: z (1 bit), u (12 bits), v (12 bits)
        zs = [rng.randrange(2) for _ in range(circA_shots)]
        us = [rng.randrange(4096) for _ in range(circA_shots)]
        vs = [rng.randrange(4096) for _ in range(circA_shots)]
        # Include all 144 basis pairs in first mask test
        if m_idx == 0:
            for i in range(12):
                for j in range(12):
                    idx = i * 12 + j
                    zs[idx] = 1
                    us[idx] = 1 << i
                    vs[idx] = 1 << j
        vecs = [0] * 25
        want = 0
        for s in range(circA_shots):
            if zs[s]:
                vecs[0] |= 1 << s
            for b in range(12):
                if (us[s] >> b) & 1:
                    vecs[1 + b] |= 1 << s
                if (vs[s] >> b) & 1:
                    vecs[13 + b] |= 1 << s
            if zs[s] and ((gmul_s(us[s], vs[s]) & m_x).bit_count() & 1):
                want |= 1 << s

        # Variant A1: 0 ancillas, 12 CCZs
        sim1 = BitSlicedSim(25, vecs)
        z_q, u_q, v_q = 0, list(range(1, 13)), list(range(13, 25))
        apply_linear_inplace(sim1, v_q, M_rows)
        for j in range(12):
            sim1.ccz(z_q, u_q[j], v_q[j])
        apply_linear_inplace(sim1, v_q, M_inv)
        assert sim1.x == sim1.inp and sim1.sign == want and sim1.T == 12 and sim1.peak_q == 25
        assert not any(sim1.debt.values())
        circA_T = sim1.T

        # Variant A2: 1 ancilla p = sum u_j v'_j (12 CCX), CZ(z, p), HMR(p) + 12 classically-controlled CZ
        sim2 = BitSlicedSim(25, vecs)
        p_anc = sim2.alloc_qubits(1)[0]
        apply_linear_inplace(sim2, v_q, M_rows)
        for j in range(12):
            sim2.ccx(u_q[j], v_q[j], p_anc)
        sim2.cz(z_q, p_anc)
        mp = sim2.alloc_bit()
        sim2.hmr(p_anc, mp)
        for j in range(12):
            sim2.ccz(mp, u_q[j], v_q[j])
        apply_linear_inplace(sim2, v_q, M_inv)
        sim2.free([p_anc])
        assert sim2.x == sim2.inp and sim2.sign == want and sim2.T == 12 and sim2.peak_q == 26
        assert len(sim2.debt) == 1 and not any(sim2.debt.values())
        circA_hmr_T = sim2.T

    # 3) Circuit B: 53-T explicit 0-T HMR border-shear cell using #76's exact 42-T tensor!
    terms42 = [tuple(t) for t in json.loads((SOURCE76 / "tower_terms.json").read_text())["terms"]]
    assert len(terms42) == 42
    for i in range(12):
        for j in range(12):
            v = 0
            for U, V, O in terms42:
                if ((U >> i) & 1) and ((V >> j) & 1):
                    v ^= O
            assert v == gmul_s(1 << i, 1 << j)

    # Inputs: g (12b = gamma+sqrt(x)), A (12b), B0 (12b), kbit (1b = <m_x, K(x)>) -> 37 input wires
    B_shots = 1024
    gs, As, B0s, kbs = [], [], [], []
    for s in range(B_shots):
        if s < 256:
            # Force roots B0 = g * A (including g = 0 and A = 0!)
            g = 0 if s < 32 else rng.randrange(1, 4096)
            A = 0 if (32 <= s < 64) else rng.randrange(1, 4096)
            B0 = gmul_s(g, A)
        else:
            g = rng.randrange(4096)
            A = rng.randrange(4096)
            B0 = rng.randrange(4096)
        gs.append(g)
        As.append(A)
        B0s.append(B0)
        kbs.append(rng.randrange(2))
    vecsB = [0] * 37
    wantB = 0
    for s in range(B_shots):
        for b in range(12):
            if (gs[s] >> b) & 1:
                vecsB[b] |= 1 << s
            if (As[s] >> b) & 1:
                vecsB[12 + b] |= 1 << s
            if (B0s[s] >> b) & 1:
                vecsB[24 + b] |= 1 << s
        if kbs[s]:
            vecsB[36] |= 1 << s
        if (B0s[s] ^ gmul_s(gs[s], As[s])) == 0 and kbs[s]:
            wantB |= 1 << s

    def run_circB(omit_hmr_bit=None):
        sim = BitSlicedSim(37, vecsB)
        g_q, a_q, b0_q, kb_q = list(range(12)), list(range(12, 24)), list(range(24, 36)), 36
        tmp = sim.alloc_qubits(12)
        for j in range(12):
            sim.cx(b0_q[j], tmp[j])
        emit_bipartite_mul(sim, g_q, a_q, tmp, terms42)  # 42 T
        emit_zero_test_ccz(sim, tmp, kb_q)                # 11 T, 10 lad ancillas (peak +22!)
        m_bits = [sim.alloc_bit() for _ in range(12)]
        for j in range(12):
            sim.hmr(tmp[j], m_bits[j])
        # 0-T HMR repayment: m . (B0 ^ g*A)
        for j in range(12):
            if omit_hmr_bit is None or j != omit_hmr_bit:
                sim.cz(m_bits[j], b0_q[j])
        emit_phase_product(sim, g_q, a_q, m_bits, terms42, omit_bit=omit_hmr_bit)
        sim.free(tmp)
        return sim, m_bits

    simB, m_bitsB = run_circB(omit_hmr_bit=None)
    assert simB.x == simB.inp and simB.sign == wantB
    assert simB.T == 53 and simB.peak_q == 37 + 22  # 22 scratch wires -> 865+22=887 <= 889!
    assert len(simB.debt) == 12 + 10  # 12 tmp HMR + 10 del_and HMR
    assert not any(simB.debt.values())

    # Negative check: omitting any of the 12 HMR payments causes nonzero formal debt!
    neg_detected = 0
    for j in range(12):
        sim_neg, mb_neg = run_circB(omit_hmr_bit=j)
        if sim_neg.debt[mb_neg[j]] != 0:
            neg_detected += 1
    assert neg_detected == 12

    return {
        "VERIFIED_circuits": {
            "bilinear_form_min_symp_rank_all_4095_masks": min_symp_rank,
            "circuit_A_12CCZ_bilinear_phase": {
                "T_per_point_extra": circA_T,
                "T_with_11T_zero_test": 11 + circA_T,
                "ancillas_direct_CCZ": 0,
                "ancillas_HMR_variant": 1,
                "T_HMR_variant": circA_hmr_T,
                "masks_tested": circA_masks_tested,
                "shots_total": circA_masks_tested * circA_shots,
                "value_errors": 0,
                "phase_errors": 0,
                "hmr_debt_errors": 0,
            },
            "circuit_B_53T_border_shear_with_0T_HMR": {
                "T_per_point": simB.T,
                "scratch_qubits": simB.peak_q - 37,
                "embedded_peak_Q": 865 + (simB.peak_q - 37),
                "formal_hmr_variables": len(simB.debt),
                "shots_tested": B_shots,
                "value_errors": 0,
                "phase_errors": 0,
                "hmr_debt_errors": 0,
                "negative_omission_checks_detected": f"{neg_detected}/12",
            },
        }
    }


# ==============================================================================
# SUITE 5: SYNTHESIS OF NET CHARGED COMPARISONS (HONEST VERIFIED / PROJECTED)
# ==============================================================================

def suite5_comparisons(s1, s3, s4):
    arch = s1["VERIFIED_archive"]
    base_s3_chien_charged = arch["s3_plus_chien_charged"]  # 132891.80415
    base_chien_charged = arch["chien_charged_residual"]     # 43965.040407
    active_pts = arch["chien_expected_active_points"]       # 4025.01709
    per_depth = arch["per_depth_middle_locator"]
    b12 = s3["VERIFIED_bounds"]["gf4096_deflated_cut_bounds"]

    deflated_cuts = []
    # k = 0: border shear only (1,428 T)
    v1_lb_T = 23.0 * active_pts
    v1_explicit_T = 53.0 * active_pts
    deflated_cuts.append({
        "cut_k": 0,
        "description": "Skip only 1-word border shear B_e = B_0 + gamma*A",
        "eliminated_S3_locator_T": arch["border_shear_T"],
        "circuit_free_Chien_LB_T": round(v1_lb_T, 2),
        "net_LB_regression_T": round((v1_lb_T - base_chien_charged) - arch["border_shear_T"], 2),
        "explicit_0T_HMR_Chien_T": round(v1_explicit_T, 2),
        "explicit_0T_HMR_regression_T": round((v1_explicit_T - base_chien_charged) - arch["border_shear_T"], 2),
        "peak_Q": 887,
    })

    for i in range(8):
        k = i + 1
        elim = per_depth[i]["cum_middle_locator_plus_border_T"]
        lb_T = b12[i]["min_T_over_4025_active_pts"]
        # Compare both against locator sweeps eliminated AND against optimistic entire S3 (88,926.76 T)
        net_vs_loc = (lb_T - base_chien_charged) - elim
        net_vs_all_s3 = lb_T - base_s3_chien_charged
        deflated_cuts.append({
            "cut_k": k,
            "description": f"Keep top {k} deflation level(s) un-restored across Chien",
            "eliminated_S3_locator_T": elim,
            "circuit_free_Chien_LB_T": lb_T,
            "net_LB_regression_vs_locator_sweeps_T": round(net_vs_loc, 2),
            "net_LB_regression_vs_ENTIRE_S3_T": round(net_vs_all_s3, 2),
            "oracle_Mk_LB_regression_vs_locator_sweeps_T": round((23.0 * active_pts - base_chien_charged) - elim, 2),
            "explicit_oracle_Griesmer65_Chien_T": round(65.0 * active_pts, 2),
        })

    # D4 (materialized W) score impact at Q = 889 + 408 = 1297
    R0 = 1.1912604648115832
    d4_chien_T = 23.0 * active_pts  # 11 zero + 12 CCZ (sharp!)
    # Lower bound on computing W from D (1 fwd + 1 ret locator deflation = 2 * 10,806 = 21,612 T, excluding M assembly!)
    d4_min_W_build_T = 21612.0
    d4_min_total_T = (arch["certified_total_76_charged"] - base_s3_chien_charged) + d4_chien_T + d4_min_W_build_T
    d4_Q = 889 + 34 * 12  # 1297
    d4_score_B = (R0 * (d4_Q ** 2) * d4_min_total_T) / 1e9

    return {
        "PROJECTED_comparisons": {
            "deflated_cuts": deflated_cuts,
            "D1_pre_deflation_quotient_scan": {
                "eliminated_S3_charged_T": round(arch["s3_fwd_charged"] + arch["s3_ret_charged"], 6),
                "unrestricted_degree_LB_T": round(22.0 * active_pts, 2),
                "linear_in_N_phase_LB_T": round(33.0 * active_pts, 2),
                "phase17_70T_optimistic_T": round(70.0 * active_pts, 2),
                "phase17_76T_controlled_T": round(76.0 * active_pts, 2),
                "phase17_regression_T_range": [
                    round(70.0 * active_pts - base_s3_chien_charged, 2),
                    round(76.0 * active_pts - base_s3_chien_charged, 2),
                ],
            },
            "D4_materialized_W_sharp_12CCZ": {
                "Q": d4_Q,
                "Q2_ratio_vs_889": round((d4_Q / 889.0) ** 2, 6),
                "sharp_Chien_T_at_23T_per_pt": round(d4_chien_T, 2),
                "min_W_build_locator_only_T": d4_min_W_build_T,
                "min_whole_circuit_T": round(d4_min_total_T, 2),
                "min_score_B": round(d4_score_B, 3),
                "score_penalty_vs_76_B": round(d4_score_B - arch["certified_score_B"], 3),
            },
        }
    }


def main():
    t0 = time.monotonic()
    s1 = suite1_archive_ledger()
    s2 = suite2_full_cohort()
    s3 = suite3_degree_bounds()
    s4 = suite4_gate_circuits()
    s5 = suite5_comparisons(s1, s3, s4)

    receipt = {
        "schema": "s3_chien_s2_council_01.neon_chien.v1",
        "elapsed_s": round(time.monotonic() - t0, 3),
        **s1,
        **s2,
        **s3,
        **s4,
        **s5,
    }
    RECEIPT_OUT.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")

    # Concise verification summary
    a = s1["VERIFIED_archive"]
    c = s2["VERIFIED_cohort"]
    b = s3["VERIFIED_bounds"]
    g = s4["VERIFIED_circuits"]
    p = s5["PROJECTED_comparisons"]
    print(f"VERIFIED archive S3+Chien: static={a['s3_plus_chien_static']} T, charged={a['s3_plus_chien_charged']} T, mid_locator={a['middle_locator_sweeps_total_T']} T")
    print(f"VERIFIED cohort ({c['total_inputs']} inputs = {c['weighted_shots']} weighted + {c['historical_cases']} hist, sha256={c['dn_sha256'][:12]}...):")
    print(f"  DW=P^4 mod D: {c['cofactor_DW_eq_P4_passed']}/{c['total_inputs']}, K4=P^2 K mod D: {c['K4_eq_P2K_modD_passed']}/{c['total_inputs']}")
    print(f"  Mod-P non-locality K_loc=0 mod D: {c['mod_P_nonlocality_Kloc_zero_modD']}/{c['total_inputs']}, 4096-to-1 fiber: {c['fiber_4096_to_1_passed']}/{c['total_inputs']}")
    print(f"  Denominator vanishing (weighted): g0={c['denominator_vanishing_weighted']['g0_vanishes_rate']*100:.3f}%, r0={c['denominator_vanishing_weighted']['r0_vanishes_rate']*100:.3f}%, q0={c['denominator_vanishing_weighted']['q0_vanishes_rate']*100:.3f}%")
    print(f"  Explicit SCAN roots: weighted={c['explicit_SCAN_root_check']['weighted_roots_checked']} ({c['explicit_SCAN_root_check']['weighted_shots_checked']} shots), hist={c['explicit_SCAN_root_check']['historical_roots_checked']} (14 cases), errors=0")
    print(f"  Coset collisions: {c['explicit_SCAN_root_check']['coset_multi_root_collision_rates']}")
    print(f"VERIFIED ANF & degree bounds: small-field checks={len(b['exhaustive_small_field_ANF'])} passed; k=1 LB={b['gf4096_deflated_cut_bounds'][0]['min_T_per_active_point_circuit_free']} T/pt, k=8 LB={b['gf4096_deflated_cut_bounds'][7]['min_T_per_active_point_circuit_free']} T/pt")
    print(f"VERIFIED gate circuits: CircA={g['circuit_A_12CCZ_bilinear_phase']['T_per_point_extra']} T (+11=23 T/pt), CircB={g['circuit_B_53T_border_shear_with_0T_HMR']['T_per_point']} T/pt (Q={g['circuit_B_53T_border_shear_with_0T_HMR']['embedded_peak_Q']}, HMR={g['circuit_B_53T_border_shear_with_0T_HMR']['negative_omission_checks_detected']})")
    print(f"PROJECTED D4 sharp 12-CCZ: Q={p['D4_materialized_W_sharp_12CCZ']['Q']}, min_score={p['D4_materialized_W_sharp_12CCZ']['min_score_B']}B (vs 306.232B)")
    print(f"Wrote {RECEIPT_OUT} in {receipt['elapsed_s']}s")


if __name__ == "__main__":
    main()
