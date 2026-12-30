"""Full-domain integer recurrence test for rational/Pade DIV1 and DIV2 designs.

Tests:
  A) Self-shifted Pade DIV1 (P3c):
     1. Continued 2dw - 3w^2 + tiny cubic term (with fractional depth f=4,5 and denominator frac bits b=0..5)
     2. Two-phase Pade DIV1: L linear steps -> shift residual by +3 w0^2 - 4 w0^3/d -> divide by fixed d1 = d - 6 w0
        (checks L=5,6, b=0..4 fractional bits of d1, f=4,5, and 0/1-bit overlap!).
  B) Shifted-denominator DIV2 (P1 [1/1] Pade and P2a Exact Mobius) with exact integer DIV1 + DIV2.
"""
import os, sys, json, time
for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"

from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
FUSION = ROOT.parent / "chair" / "fusion36"
sys.path.insert(0, str(FUSION))
from numeric import main as bm_main, reference
from router import observable

N = 3133452
SPECIAL = (4194301, 1527887, 1600561)


def inputx(x):
    k = (21 - (np.frexp(x)[1].astype(np.int64) - 1)) >> 1
    n = x << (2 * k)
    for i, smalln in enumerate(SPECIAL):
        m = x == (i + 1)
        if m.any():
            k[m] = 8
            n[m] = smalln
    q = np.sqrt(n.astype(np.float64)).astype(np.int64) >> 3
    while True:
        s8 = 8 * q
        hi = (s8 + 8) * (s8 + 8) <= n
        lo = s8 * s8 > n
        if not (hi.any() or lo.any()):
            break
        q = np.where(hi, q + 1, np.where(lo, q - 1, q))
    d = 2 * q + 1
    g = n - 16 * d * d
    return k, n, q, d, g


def wrap(r, w):
    m = 1 << w
    return ((r + (m >> 1)) & (m - 1)) - (m >> 1)


def div2_plain(D, d):
    """Exact plain 9-bit odd DIV2 (identical to new_linear/fusion36 DIV2, 18 rows)."""
    r = D * 2
    p = -(r < 0).astype(np.int64)
    for i in range(8, -10, -1):
        s = (r < 0).astype(np.int64)
        if i >= 0:
            v = d << (i + 1)
        elif i == -1:
            v = 2 * ((d >> 1) + s)
        elif i == -2:
            v = 2 * ((d >> 2) + ((d >> 1) & 1))
            old = s
        else:
            j = -(i + 1)
            if i == -3:
                r = r + (old ^ ((d >> 1) & 1))
            v = (d >> j) + np.where(s, (d >> (j - 1)) & 1, (d >> (j - 2)) & 1)
        r = wrap(r + (2 * s - 1) * v, i + 11)
        p = 2 * p + (r >= 0)
    return p


def div1_p3c_continued(g, d, q, f=5, b_frac=4, use_cubic=True, cub_wbits=4, cub_qbits=2):
    """Continued P3c DIV1: solves 32 d w - 48 w^2 + 64 w^3/d = -g in exact integer fixed point (scale 2^f).

    Non-restoring steps k = 5 down to -12 (18 steps, 19-bit signed D = round(2^17 * w)):
      w = sum_{k=5}^{-12} sigma_k * 2^(k-5)  in (-2, 2)
      32 d w - 48 w^2 = -64 + sum_{k=5}^{-12} sigma_k * 2^k * (d - 3 W_k)
    where W_k = sum_{j=k+1}^5 sigma_j * 2^(j-5) (frozen after k_freeze so W_k has at most b_frac+2 bits).
    At k = k_cub (after top cub_wbits of w are decided), subtract quantized 64 * w_hi^3 / d from r.
    Residual r is maintained at scale 2^f (unit = 2^-f in units of g).
    """
    # Initial residual: (-g + 64) << f
    r = (-g + 64) << f
    # W is maintained in units of 2^-b_frac (integer W_scaled = round(W * 2^b_frac))
    # For k from 5 down to -12, delta_k = 2^(k-5) = 2^(k-5+b_frac) in units of 2^-b_frac.
    W = np.zeros_like(g)
    D = -(r < 0).astype(np.int64)  # wait: accumulate signed quotient directly
    D_acc = np.zeros_like(g)
    # Wait: track signed digits sigma_k in {+1, -1}: D = sum_{k=5}^{-12} sigma_k * 2^(k+12)
    # Check: at k=5, 2^(5+12) = 2^17 (weight 1.0 in w); at k=-12, 2^0 = 1 (weight 2^-17 in w).
    # Note: sum of odd/even signed digits is always even except +-1, D_int = (sum + 1)/2 or similar;
    # in standard non-restoring, D_out = -1 if r_init<0 else 0, then D_out = 2*D_out + (r>=0) gives
    # D_out = floor((sum)/2) - wait: let's match div2_plain's exact scaling!
    # In new_linear: D_nl = -g * 4096 / d = 2^17 * (-g / (32 d)) = 2^17 * w_lin.
    # Let's check: with D_bits = -1 if r<0 else 0; for k in 5..-12: D_bits = 2*D_bits + (r_after>=0).
    # Wait: if r starts at X and at step k we add/sub d*2^k:
    # sum sigma_k * d * 2^k = X - r_final, where sigma_k = +1 if r_before>=0 else -1.
    # Let b_k = (r_before >= 0) in {0,1}, so sigma_k = 2*b_k - 1.
    # Then sum_{k=5}^{-12} sigma_k * 2^(k+12) = 2 * (sum b_k 2^(k+12) - 2^17) + 1 (if we add final sign)!
    # Wait: sum_{k=-12}^{5} 2^(k+12) = 2^18 - 1.
    # Let's track both standard non-restoring output Q_nr AND exact W!
    Q_nr = -(r < 0).astype(np.int64)
    k_freeze = 5 - b_frac  # freeze W updates once k < 5 - b_frac (so delta_k < 2^-b_frac)
    cub_applied = False
    for k in range(5, -13, -1):
        s = (r < 0).astype(np.int64)  # 1 if r < 0 (sigma = -1), 0 if r >= 0 (sigma = +1)
        sigma = 1 - 2 * s
        # Divisor D_k = (d << b_frac) - 3 * W  (in units of 2^-b_frac)
        D_k = (d << b_frac) - 3 * W
        # Term to subtract: sigma * D_k * 2^(k + f - b_frac), rounded to integer
        sh = k + f - b_frac
        if sh >= 0:
            v = D_k << sh
        else:
            # Round to nearest (tapered rounding)
            v = (D_k + (1 << (-sh - 1))) >> (-sh)
        r = r - sigma * v
        # Update W if delta_k >= 2^-b_frac (i.e. k - 5 + b_frac >= 0)
        if k >= k_freeze:
            W = W + sigma * (1 << (k - 5 + b_frac))
        # Apply tiny cubic correction once top cub_wbits of w are known!
        # After k = 5 - cub_wbits (note: k=5 is weight 1, k=4 is 1/2, k=3 is 1/4, k=2 is 1/8, k=1 is 1/16):
        # At k = 6 - cub_wbits, wait: for w in [-1, 1], k=5 and k=4 together give sign + 1/2;
        # after k = 5 - cub_wbits, W has precision 2^(-cub_wbits).
        if use_cubic and (not cub_applied) and k == 5 - cub_wbits:
            # Current W is in units of 2^-b_frac; top cub_wbits approximation of w:
            # Clamp W_approx to [-1, 1] scale and compute rounded 64 * w^3 / d at scale 2^f!
            wf = W.astype(np.float64) / (1 << b_frac)
            # Quantize d to cub_qbits top variable bits of q:
            if cub_qbits == 0:
                df_q = np.full_like(wf, 360.0)
            else:
                shift_q = 7 - cub_qbits
                df_q = (2 * (((q >> shift_q) << shift_q) + (1 << (shift_q - 1))) + 1 + 256).astype(np.float64)
                # wait: q is in [128, 255], so q - 128 is in [0, 127]:
                q_var = q - 128
                df_q = (256 + 2 * (((q_var >> shift_q) << shift_q) + (1 << (shift_q - 1))) + 1).astype(np.float64)
            cub_int = np.rint((64.0 * (wf**3) / df_q) * (1 << f)).astype(np.int64)
            r = r - cub_int
            cub_applied = True
        Q_nr = 2 * Q_nr + (r >= 0)
    # Q_nr has range ~ [-131072, 131071] or 19-bit signed: check exact relation to 2^17 * w!
    # In tapered(g, d, 5, 12, f): ~tapered = -g*4096/d = 2^17 * w_lin.
    # Here we initialized with -g instead of +g, so Q_nr = +(-g)*4096/d = 2^17 * w!
    return Q_nr, r


def div1_p3c_twophase(g, d, q, L=5, f=5, b_frac=3, cub_qbits=2):
    """Two-phase Pade DIV1:
    Phase 1: L plain linear non-restoring steps on -g (shifts k = 5 down to 6-L),
             getting linear estimate W0 (with |w - W0| <= 2^(1-L) + 0.006).
             Wait: since k=5 has weight 1, L=5 steps are k=5,4,3,2,1 -> W0 is odd multiple of 2^-4!
             Actually let's do L steps k=5..6-L, getting W0 in units of 2^(5-L).
    Transition:
      - Residual after L linear steps is R_L = -g - 32 d W0.
      - Target residual for (2d - 6 W0) w_lo is:
          R_L' = R_L + 48 W0^2 - 64 W0^3 / d + c_shift
      - Shifted fixed denominator: d1 = d - 3 W0 (quantized to b_frac fractional bits!).
    Phase 2: Remaining steps with fixed d1, with 1-bit overlap (starting at k = 6-L again!)
             to handle |w_lo| slightly exceeding 2^(5-L).
    """
    # Exact Phase 1: L linear steps k = 5, 4, ..., 6-L (units of 2^f)
    r = (-g) << f
    W0_num = np.zeros_like(g)  # W0 = W0_num * 2^(5-L) ... wait: step k has weight 2^(k-5)
    # At k=5, weight 1 = 2^(L-1) * 2^(1-L); at k=6-L, weight 2^(1-L).
    for k in range(5, 5 - L, -1):
        s = (r < 0).astype(np.int64)
        sigma = 1 - 2 * s
        v = d << (k + f) if (k + f) >= 0 else ((d + (1 << (-(k + f) - 1))) >> (-(k + f)))
        r = r - sigma * v
        W0_num = W0_num + sigma * (1 << (k - (6 - L)))
    # Now W0 = W0_num * 2^(1-L) (wait: at L=5, k=5..1, min weight is 2^-4 = 2^(1-L)).
    # Actually |W0 - w_lin| <= 2^(1-L), since last step had weight 2^(1-L).
    W0f = W0_num.astype(np.float64) * (2.0 ** (1 - L))
    # Quantize d for cubic
    shift_q = 7 - cub_qbits
    q_var = q - 128
    df_q = (256 + 2 * (((q_var >> shift_q) << shift_q) + (1 << (shift_q - 1))) + 1).astype(np.float64)
    # Correction to residual (in units of 2^f):
    # +48 W0^2 - 64 W0^3/d + centered 48*w_lo^2 (~ 24 * 2^(2-2L))
    corr_f = 48.0 * (W0f**2) - 64.0 * (W0f**3) / df_q + 24.0 * (2.0 ** (2 - 2 * L))
    r = r + np.rint(corr_f * (1 << f)).astype(np.int64)

    # Fixed shifted denominator d1 = d - 3 W0, rounded to b_frac fractional bits
    d1_scaled = (d << b_frac) - np.rint(3.0 * W0f * (1 << b_frac)).astype(np.int64)

    # Phase 2: start at k = 6 - L (1-bit overlap!) down to -12
    Wlo_num = np.zeros_like(g)  # in units of 2^-17
    for k in range(6 - L, -13, -1):
        s = (r < 0).astype(np.int64)
        sigma = 1 - 2 * s
        sh = k + f - b_frac
        if sh >= 0:
            v = d1_scaled << sh
        else:
            v = (d1_scaled + (1 << (-sh - 1))) >> (-sh)
        r = r - sigma * v
        Wlo_num = Wlo_num + sigma * (1 << (k + 12))
    # Total D = 2^17 * (W0 + Wlo) = W0_num * 2^(18-L) + Wlo_num + (r >= 0? wait: sign!)
    # Compare: W0_num * 2^(1-L) * 2^17 = W0_num * 2^(18-L), Wlo_num * 2^-17 * 2^17 = Wlo_num.
    # Final half-LSB rounding from residual sign:
    D = (W0_num << (18 - L)) + Wlo_num - (r < 0).astype(np.int64)
    # Wait: div2_plain expects D ~ 2^17 * w so that P = 2^26 * w/d = 2^9 * D / d.
    # Check: in new_linear, D = -g*4096/d = -g*2^12/d = 2^17 * (-g/(32d)) = 2^17 * w!
    # Wait: in tapered(g, d, 5, 12, f), sum sigma_k 2^k has last weight 2^-12, so 2^12 * (g/d) = sum sigma_k 2^(k+12) +- 1.
    return D, r


def eval_config(name, fn):
    max_dU = 0.0
    max_ratio = 0.0
    bad = 0
    worst_x = 0
    d_min, d_max = 10**9, -10**9
    u_min, u_max = 10**9, -10**9
    ov18 = 0
    for i in range(0, N, 65536):
        x = np.arange(i + 1, min(N, i + 65536) + 1, dtype=np.int64)
        k, n, q, d, g = inputx(x)
        D, _ = fn(g, d, q)
        d_min = min(d_min, int(D.min()))
        d_max = max(d_max, int(D.max()))
        ov18 += int(np.sum((D < -(1 << 17)) | (D >= (1 << 17))))
        P = div2_plain(D, d)
        # U = 2*P + 1 (or 2*P, check U range; shift by -1 if needed to stay < 2^19)
        U = 2 * P + 1
        u_min = min(u_min, int(U.min()))
        u_max = max(u_max, int(U.max()))
        df = d.astype(np.float64)
        nf = n.astype(np.float64)
        u_exact = (2.0**27) * (4.0 * df / np.sqrt(nf) - 1.0)
        tol_y = (2.0**12) / np.sqrt(nf)
        y_exact = (2.0**36) / np.sqrt(nf)
        mask = x >= 4
        dU = np.abs(U - u_exact)
        max_dU = max(max_dU, float(dU[mask].max()))
        # Clamp U for bm_main only if needed? No, check true U without clamping!
        if U.min() >= -(1 << 19) and U.max() < (1 << 19):
            y, _ = bm_main(q, U)
            err = np.abs(y - y_exact)
            ratio = np.where(mask, err / tol_y, -1.0)
            bidx = int(np.argmax(ratio))
            if ratio[bidx] > max_ratio:
                max_ratio = float(ratio[bidx])
                worst_x = int(x[bidx])
            bad += int(np.sum((err > tol_y) & mask))
        else:
            # Count out-of-range + errors on in-range
            oob = (U < -(1 << 19)) | (U >= (1 << 19))
            U_c = np.clip(U, -(1 << 19), (1 << 19) - 1)
            y, _ = bm_main(q, U_c)
            err = np.abs(y - y_exact)
            ratio = np.where(mask & ~oob, err / tol_y, -1.0)
            bidx = int(np.argmax(ratio))
            if ratio[bidx] > max_ratio:
                max_ratio = float(ratio[bidx])
                worst_x = int(x[bidx])
            bad += int(np.sum(((err > tol_y) | oob) & mask))
    res = dict(
        name=name,
        max_dU=round(max_dU, 3),
        max_ratio=round(max_ratio, 4),
        bad=bad,
        worst_x=worst_x,
        D_range=[d_min, d_max],
        ov18=ov18,
        U_range=[u_min, u_max],
    )
    print(
        f"{name:32s} max|dU|={res['max_dU']:6.3f} ratio={res['max_ratio']:6.4f} bad={res['bad']:6d} ov18={res['ov18']:6d} D=[{d_min},{d_max}] U=[{u_min},{u_max}]",
        flush=True,
    )
    return res


if __name__ == "__main__":
    t0 = time.time()
    configs = [
        ("cont_f5_b5_cub4q2", lambda g, d, q: div1_p3c_continued(g, d, q, f=5, b_frac=5, use_cubic=True, cub_wbits=4, cub_qbits=2)),
        ("cont_f5_b4_cub4q2", lambda g, d, q: div1_p3c_continued(g, d, q, f=5, b_frac=4, use_cubic=True, cub_wbits=4, cub_qbits=2)),
        ("cont_f5_b3_cub4q2", lambda g, d, q: div1_p3c_continued(g, d, q, f=5, b_frac=3, use_cubic=True, cub_wbits=4, cub_qbits=2)),
        ("cont_f5_b2_cub4q2", lambda g, d, q: div1_p3c_continued(g, d, q, f=5, b_frac=2, use_cubic=True, cub_wbits=4, cub_qbits=2)),
        ("cont_f4_b4_cub4q2", lambda g, d, q: div1_p3c_continued(g, d, q, f=4, b_frac=4, use_cubic=True, cub_wbits=4, cub_qbits=2)),
        ("cont_f4_b3_cub4q2", lambda g, d, q: div1_p3c_continued(g, d, q, f=4, b_frac=3, use_cubic=True, cub_wbits=4, cub_qbits=2)),
        ("cont_f4_b2_cub4q2", lambda g, d, q: div1_p3c_continued(g, d, q, f=4, b_frac=2, use_cubic=True, cub_wbits=4, cub_qbits=2)),
        ("cont_f5_b4_cub3q1", lambda g, d, q: div1_p3c_continued(g, d, q, f=5, b_frac=4, use_cubic=True, cub_wbits=3, cub_qbits=1)),
        ("cont_f5_b4_cub3q2", lambda g, d, q: div1_p3c_continued(g, d, q, f=5, b_frac=4, use_cubic=True, cub_wbits=3, cub_qbits=2)),
        ("cont_f5_b4_nocub",  lambda g, d, q: div1_p3c_continued(g, d, q, f=5, b_frac=4, use_cubic=False)),
        ("twoph_L5_f5_b3_q2", lambda g, d, q: div1_p3c_twophase(g, d, q, L=5, f=5, b_frac=3, cub_qbits=2)),
        ("twoph_L5_f5_b2_q2", lambda g, d, q: div1_p3c_twophase(g, d, q, L=5, f=5, b_frac=2, cub_qbits=2)),
        ("twoph_L5_f4_b3_q2", lambda g, d, q: div1_p3c_twophase(g, d, q, L=5, f=4, b_frac=3, cub_qbits=2)),
        ("twoph_L6_f5_b3_q2", lambda g, d, q: div1_p3c_twophase(g, d, q, L=6, f=5, b_frac=3, cub_qbits=2)),
        ("twoph_L6_f4_b3_q2", lambda g, d, q: div1_p3c_twophase(g, d, q, L=6, f=4, b_frac=3, cub_qbits=2)),
        ("twoph_L6_f4_b2_q2", lambda g, d, q: div1_p3c_twophase(g, d, q, L=6, f=4, b_frac=2, cub_qbits=2)),
    ]
    out = [eval_config(nm, fn) for nm, fn in configs]
    (ROOT / "div1_pade_screen.json").write_text(json.dumps(dict(elapsed_s=round(time.time() - t0, 2), configs=out), indent=2) + "\n")
    print(f"Total elapsed: {time.time() - t0:.2f}s")
