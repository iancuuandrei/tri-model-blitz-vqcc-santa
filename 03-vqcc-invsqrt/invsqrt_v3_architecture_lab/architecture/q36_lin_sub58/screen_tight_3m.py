# SPDX-License-Identifier: Apache-2.0
"""Ultra-tight zero-cubic-AND Walsh + 2*S+S (L=7 & L=6) 3.13M screen on Q36 m=7 DIV1_lin + DIV2."""
from __future__ import annotations

import os, sys, time, json
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
from pathlib import Path
import numpy as np
from scipy.optimize import linprog

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
SKIP = ARCH / "council58" / "skip"
Q36M8 = ARCH / "q36_m8"
for _p in (HERE, SKIP, SKIP / "vendor", Q36M8):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from screen_front import (
    load_reference, norm_root_m7_full, div2_m7_from_D19,
    main_m, MAX_X, offset, check_skip_dropin_invariants,
)
from screen_p021_3m import div1_tapered_m7
from screen_l6_l7_3m import eval_both_parity


def make_walsh_cubic(B, n_terms=14):
    half = 1 << (B - 1)
    t = np.arange(-half, half, dtype=np.int64)
    def z(i): return (t < 0).astype(np.int64) if i == 1 else (~t >> (B - i)) & 1
    sv = [None] + [1 - 2 * z(i) for i in range(1, 9)]
    a_mid = (t + 0.5) * (1 << (19 - B)) / (2.0**25)
    cp_qu = 5.0 * (a_mid**3) * (2.0**25)
    all_terms = [
        ("s1", sv[1]), ("s2", sv[2]), ("s3", sv[3]), ("s4", sv[4]), ("s5", sv[5]), ("s6", sv[6]), ("s7", sv[7]),
        ("123", sv[1]*sv[2]*sv[3]), ("124", sv[1]*sv[2]*sv[4]),
        ("125", sv[1]*sv[2]*sv[5]), ("134", sv[1]*sv[3]*sv[4]),
        ("126", sv[1]*sv[2]*sv[6]), ("135", sv[1]*sv[3]*sv[5]), ("234", sv[2]*sv[3]*sv[4]),
        ("127", sv[1]*sv[2]*sv[7]), ("136", sv[1]*sv[3]*sv[6]), ("145", sv[1]*sv[4]*sv[5]), ("235", sv[2]*sv[3]*sv[5]),
    ][:n_terms]
    Xp = np.column_stack([f for _, f in all_terms])[half:].astype(float)
    yp = cp_qu[half:]
    m = len(all_terms)
    c = np.zeros(m + 1); c[-1] = 1.0
    A_ub = np.vstack([np.column_stack([Xp, -np.ones(half)]), np.column_stack([-Xp, -np.ones(half)])])
    b_ub = np.concatenate([yp, -yp])
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=(None, None), method="highs")
    w = np.rint(res.x[:m]).astype(np.int64)
    val = Xp @ w
    best_e = np.max(np.abs(val - yp))
    for _ in range(4):
        for j in range(m):
            for dw in (-1, 1):
                e2 = np.max(np.abs(val + dw * Xp[:, j] - yp))
                if e2 < best_e - 1e-9:
                    w[j] += dw; val += dw * Xp[:, j]; best_e = e2
    full = np.zeros(2 * half, dtype=np.int64)
    for j, (_, f) in enumerate(all_terms):
        full += w[j] * f
    return full, float(best_e / 4.0), [(all_terms[j][0], int(w[j])) for j in range(m) if w[j] != 0]


def build_tight_hP(L, s2, s1, n_t):
    B = 19 - L; half = 1 << (B - 1)
    t = np.arange(-half, half, dtype=np.int64)
    def z(i): return (t < 0).astype(np.int64) if i == 1 else (~t >> (B - i)) & 1
    a_mid = (t + 0.5) * (1 << L) / (2.0**25)
    ex_u = 1.0 + 1.5 * (a_mid**2) * (2.0**25) + 1.25 * (a_mid**3) * (2.0**25)
    # 16 eighth-U = 1 P-unit! 2*S: 2^(16-s), 1*S: 2^(15-s), max = 24576
    eu_q = np.full_like(t, 24576)
    for i in range(1, B + 1):
        for j in range(i + 1, B + 1):
            s = i + j; xij = z(i) ^ z(j)
            if s <= s2: eu_q -= xij << (16 - s)
            if s <= s1: eu_q -= xij << (15 - s)
    if n_t == 0:
        eu_c = np.rint(10.0 * (a_mid**3) * (2.0**25)).astype(np.int64)
        spec = []
    else:
        cu, _, spec = make_walsh_cubic(B, n_t)
        eu_c = 2 * cu
    idx_260615 = (260615 >> L) + half
    best_ge0 = None; best_any = None
    for b_eu in range(-140, 81):
        hP = (eu_q + eu_c + 12 + b_eu) >> 4
        if int(hP[idx_260615]) <= 1528:
            err = np.minimum(np.abs(2.0 * hP - ex_u), np.abs(2.0 * hP + 1.0 - ex_u))
            mx = float(err.max()); rms = float(np.sqrt(np.mean(err**2)))
            cand = (mx, rms, b_eu, hP, spec)
            if best_any is None or mx < best_any[0] or (mx == best_any[0] and rms < best_any[1]):
                best_any = cand
            if int(hP.min()) >= 0:
                if best_ge0 is None or mx < best_ge0[0] or (mx == best_ge0[0] and rms < best_ge0[1]):
                    best_ge0 = cand
    return best_ge0 if best_ge0 is not None else best_any


def main():
    t0 = time.time()
    print("=== COMBINED ZERO-CUBIC-AND CURVE ERRORS (U-units) ===", flush=True)
    cands = []
    for L in (7, 6):
        for s2, s1 in [(14, 14), (15, 14), (15, 15), (16, 15)]:
            for nt in (14, 0):
                if nt == 0 and (s2, s1) not in [(14, 14), (15, 14)]:
                    continue
                mx, rms, beu, hP, spec = build_tight_hP(L, s2, s1, nt)
                nm = f"2s{s2}_s{s1}+{'exactC' if nt==0 else f'w0_{nt}t'}"
                print(f"  L={L} {nm:16s} b={beu:+4d}: hP=[{hP.min():4d},{hP.max():4d}] | max|e|={mx:.2f}U rms={rms:.2f}U", flush=True)
                cands.append((L, nm, s2, s1, nt, beu, hP, mx, rms))

    target, tol = load_reference()
    x = np.arange(1, MAX_X + 1, dtype=np.int64)
    off_arr = offset(x).astype(np.uint64) << 61
    k, q, dl = norm_root_m7_full(x)
    code = np.array([0, 1, 2], dtype=np.int64)[np.maximum(0, k - 7)]
    rand_idx = np.random.default_rng(12345).integers(256, MAX_X, 2500)
    D5, _ = div1_tapered_m7(q, dl, f=5)
    D6, _ = div1_tapered_m7(q, dl, f=6)

    results = []
    inv_done = False
    for fnm, D, d2m, fc in [
        ("t5+D2_mux18@C6", D5, 18, 493.0),
        ("t6+D2_dm1@C6",   D6,  0, 493.5),
        ("t6+D2_mux17@C6", D6, 17, 509.0),
        ("t6+D2_mux18@C6", D6, 18, 511.0),
    ]:
        _, P0, _ = div2_m7_from_D19(q, D, F2=1, mux_upto=d2m)
        P = P0 ^ code
        print(f"\n=== {fnm} (DIV1+DIV2 = {fc:.1f} T) ===", flush=True)
        for L, nm, s2, s1, nt, beu, hP, mx, rms in cands:
            B = 19 - L; half = 1 << (B - 1)
            hv = hP[(P >> L) + half]
            u0 = 2 * (P + hv)
            if int((u0 ^ 1).max()) >= 524288 or int(u0.min()) < -524288:
                continue
            C_val = ((P & ((1 << L) - 1)) + hv) >> L
            y0, _, wb0 = main_m(q, u0, 7, 3)
            y1, _, wb1 = main_m(q, u0 ^ 1, 7, 3)
            if wb0 or wb1:
                continue
            m33, c33, wx33 = eval_both_parity(y0, y1, k, off_arr, target, tol, rand_idx, 33)
            m32, c32, wx32 = eval_both_parity(y0, y1, k, off_arr, target, tol, rand_idx, 32) if m33 > 95_000_000 else (-1, 999.0, -1)
            bph = min(c33, c32); rt = "32r" if c32 < c33 else "33r"
            tag = "WIN!" if m33 > 0 else "FAIL"
            print(
                f"  {tag} L={L} {nm:16s} C=[{int(C_val.min()):2d},{int(C_val.max()):2d}] max={mx:.2f}U | "
                f"R33={m33/1e6:+6.1f}M({c33:6.2f}T,wx={wx33:7d}) | T32={m32/1e6:+5.1f}M({c32:6.2f}T) | "
                f"D12+Ph={fc+bph:6.2f}T [{rt}]",
                flush=True,
            )
            results.append(dict(
                front=fnm, f_cost=fc, L=L, nm=nm, s2=s2, s1=s1, nt=nt, beu=beu,
                max_u=round(mx, 3), C=[int(C_val.min()), int(C_val.max())],
                m33=int(m33), ch33=round(c33, 4), wx33=int(wx33),
                m32=int(m32), ch32=round(c32, 4), wx32=int(wx32),
                d12_plus_ph=round(fc + bph, 4), best_rt=rt,
            ))
            if not inv_done and m33 > 40_000_000 and nt > 0:
                bad = check_skip_dropin_invariants(q, u0)
                print(f"    >>> DROP-IN BM_HEAD & END.recode CHECK (ALL 3.13M x 2): bad={bad} <<<", flush=True)
                inv_done = True

    (HERE / "screen_tight_results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nDone in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
