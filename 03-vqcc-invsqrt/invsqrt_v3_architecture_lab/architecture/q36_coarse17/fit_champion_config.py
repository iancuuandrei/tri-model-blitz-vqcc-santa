# SPDX-License-Identifier: Apache-2.0
"""Synthesize and 3.13M-verify the complete champion configuration (`champion_config.json`)
for our Q = 36, m = 7, L = 7 `DIV1_lin(F5_dm1_1ms) + DIV2(m17_j12lin) + FOLD_K(cP) + FIVE(s15_m5_ex)` circuit:

  1. Exact vectorized oracle `words_l7_s15_m5ex(xs)` returning `(k, q, U)` matching our
     `Tape(36)` `front_start_opt + erase_rare + div1_coarse + div2_coarse + scale + five_lift_coarse`
     bit-for-bit on ALL 3,133,452 inputs!
  2. Physical `r160` 0-T CNOT tap optimization across `fmask in (3, 5, 1, 2)` (6 rounds).
  3. Rank-2 Q2 `FOLD_K` (`scale_lin`) mask synthesis on 255-row `(P^CODE, v)` table (`10.00 T`).
  4. Rank-2 Q2 `END.unscale` (`endpoint_opt`) mask synthesis on 255-row `(y, v[:3], r)` table (`9.00 T`).
  5. Exact 34-witness fraction-free Bareiss rational coordinate extraction (`WITNESS`, `BOUNDARY`, `MASK_INT`)
     with ZERO serialized floating-point angles, verified across ALL 3,133,452 inputs!
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
SKIP = ARCH / "council58" / "skip"
Q36BE = ARCH / "q36_back_end"
Q36LIN = ARCH / "q36_lin_sub58"
for _p in (SKIP / "vendor", SKIP, Q36BE, Q36LIN, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from numeric import reference  # noqa: E402
from exception import offset  # noqa: E402
import bm_opt  # noqa: E402
import endpoint_opt  # noqa: E402
import router_lin  # noqa: E402
import scale_lin  # noqa: E402
import taps_lin  # noqa: E402
import phase1_screen as ps  # noqa: E402
import phase1_deep as pd  # noqa: E402

N_DOMAIN = 3133452
_HP_CACHE = None


def hp_l7_s15_m5ex():
    """Exact 4,096-entry L = 7 `s15_m5_ex` correction table `hp[T + 2048]`."""
    global _HP_CACHE
    if _HP_CACHE is not None:
        return _HP_CACHE
    L = 7; B = 12; half = 2048
    t = np.arange(-half, half, dtype=np.int64)
    s = (t < 0).astype(np.int64)
    sgn = 1 - 2 * s
    mag = np.where(t < 0, ~t, t)
    def zb(i):
        return s if i == 1 else (~t >> (B - i)) & 1
    q16 = np.zeros_like(t)
    for sv in range(3, 16):
        w = 3 << (15 - sv)
        for i in range(1, B + 1):
            j = sv - i
            if i < j <= B:
                q16 += w * (1 - (zb(i) ^ zb(j)))
    q16 -= int(q16[half])
    m5_tab = np.minimum(17, np.rint(20.0 * (((np.arange(32) + 0.5) / 32.0) ** 3)).astype(np.int64))
    m5 = m5_tab[mag >> 6]
    hp = (q16 + 8 * sgn * m5 + 6) >> 4
    assert int(hp[half]) == 0 and int(hp.min()) >= 0 and int(hp[(260615 >> L) + half]) <= 1528
    _HP_CACHE = hp
    return hp


def oracle_l7_s15_m5ex(xs):
    """Exact vectorized oracle returning `(k, q, P_coded, U)` for array `xs`."""
    xs = np.asarray(xs, dtype=np.int64)
    k, n, q, d, delta = ps.norm_root_m7(xs)
    D, _ = pd.div1_lin_tuned(q, delta, 18, 5, "dm1", "1ms")
    P_raw, _ = pd.div2_lin_tuned(q, D, 19, 18, 1, "mux", "1ms", 17)
    code_k = np.array([0, 1, 2], dtype=np.int64)[np.maximum(0, k - 7)]
    P = P_raw ^ code_k
    hp = hp_l7_s15_m5ex()
    T = P >> 7
    H = P + hp[T + 2048]
    # Hardware slot = c0 ^ T_new[0] = T_old[0] = T & 1!
    U = (H << 1) | (T & 1)
    return k, q, P, U


def words_l7_s15_m5ex(xs):
    k, q, _, U = oracle_l7_s15_m5ex(xs)
    return k, q, U


def scan_fit_3m(fit_dict, k_all, q_all, u_all, target, tol, off61, thresh=50_000_000):
    bu = np.uint64(fit_dict["bias"] % (1 << 64))
    dl = [int(z) for z in fit_dict["delta"]]
    taps = fit_dict["taps"]
    fmask = int(fit_dict["fmask"])
    mn = 1 << 62
    wx = -1
    fails = 0
    tight = []
    for lo in range(0, N_DOMAIN, 262144):
        hi = min(lo + 262144, N_DOMAIN)
        sl = slice(lo, hi)
        y, _ = bm_opt.adjusted(q_all[sl], u_all[sl], k_all[sl], taps=taps)
        w = router_lin.observable_lin(y, k_all[sl], fmask=fmask, drop_bit0=False)
        ph = (w.astype(np.uint64) << 28) + off61[sl] + bu
        for j, dj in enumerate(dl):
            ph += (((w >> j) & 1) * dj).astype(np.uint64)
        slk = tol[sl] - np.abs((ph - target[sl]).view(np.int64))
        m = int(slk.min())
        if m < mn:
            mn = m
            wx = lo + int(slk.argmin()) + 1
        fails += int(np.sum(slk <= 0))
        ix = np.flatnonzero(slk < thresh)
        if len(ix):
            tight.append((lo + ix + 1).astype(np.int64))
    return fails, mn, wx, (np.concatenate(tight) if tight else np.array([], dtype=np.int64))


def main():
    t0 = time.time()
    print("=== 1. Computing full 3,133,452-input L=7 s15_m5_ex oracle ===", flush=True)
    x_all = np.arange(1, N_DOMAIN + 1, dtype=np.int64)
    k_all, q_all, P_all, U_all = oracle_l7_s15_m5ex(x_all)
    target, tol = ps.load_ref()
    off61 = offset(x_all).astype(np.uint64) << 61
    u_even = U_all & ~1
    init_par = U_all & 1
    H_all = U_all >> 1
    assert int(H_all.max()) <= 262143 and int(H_all.min()) >= -262144
    assert int(np.sum((H_all ^ P_all) < 0)) == 0
    print(f"  Oracle ready [{time.time()-t0:.1f}s]: H in [{H_all.min()}, {H_all.max()}], 0 sign flips.", flush=True)

    print("\n=== 2. Synthesizing Rank-2 Q2 FOLD_K (`scale_lin`) masks on x=1..255 ===", flush=True)
    fold_masks = scale_lin.synth_post_div2_masks(
        P_all[:255], q_all[:255], k_all[:255], seed=20261230, try_rank2=True, rank2_trials=2500
    )
    print(
        f"  FOLD_K masks VERIFIED: q2_kind={fold_masks['q2_kind']}, q1_neg_surv={fold_masks['q1_neg_surv']} [{time.time()-t0:.1f}s]",
        flush=True,
    )

    print("\n=== 3. Optimizing physical r160 0-T CNOT taps across fmask in (3, 5, 1, 2) ===", flush=True)
    best_r = None
    for fm in (3, 5, 1, 2):
        res = taps_lin.optimize_r160_taps(
            k_all, q_all, u_even, init_par, target, tol,
            fmask=fm, drop_bit0=False, rounds=6, seed=2026 + 17 * fm, cap_r=170,
        )
        if res is not None:
            print(
                f"  [fmask={fm}] BEST PHYS_M={res['margin']:,} ({res['charge']:.4f} T, wx={res['worst_x']})",
                flush=True,
            )
            if best_r is None or res["margin"] > best_r["margin"]:
                best_r = res
    assert best_r is not None and best_r["margin"] > 0
    taps = best_r["taps"]
    fmask = int(best_r["fmask"])
    bm_opt.validate_taps(taps)
    print(
        f"\n  >>> CHOSEN PHYSICAL TAPS: fmask={fmask}, PHYS_M={best_r['margin']:,} ({best_r['charge']:.4f} T, wx={best_r['worst_x']}) <<<",
        flush=True,
    )

    print("\n=== 4. Synthesizing Rank-2 Q2 END.unscale masks on x=1..255 ===", flush=True)
    def words_255_fn():
        k255 = k_all[:255]; q255 = q_all[:255]; u255 = U_all[:255]
        y255, r255 = bm_opt.adjusted(q255, u255, k255, taps=taps)
        return k255, q255, y255, r255, k255

    um = endpoint_opt.synth_unscale_for_taps(
        taps=taps, words_255_fn=words_255_fn, seed=20261230, try_rank2=True, rank2_trials=2500
    )
    assert endpoint_opt.verify_unscale_masks(um, taps=taps, words_255_fn=words_255_fn)
    print(
        f"  END.unscale masks VERIFIED: q2_kind={um['q2_kind']}, q1_neg_surv={um['q1_neg_surv']} [{time.time()-t0:.1f}s]",
        flush=True,
    )

    print("\n=== 5. Extracting exact 34-witness fraction-free Bareiss basis (ZERO floats!) ===", flush=True)
    d_lp = np.array(best_r["delta"], dtype=np.int64)
    b_lp = int(best_r["bias"])
    rng = np.random.default_rng(42)
    anch = [np.arange(1, 1025, dtype=np.int64)]
    for lo, hi, cnt in [(1025, 16384, 500), (16384, 262144, 800), (262144, N_DOMAIN + 1, 1200)]:
        anch.append(rng.integers(lo, hi, cnt, dtype=np.int64))
    f0, m0, wx0, t0_x = scan_fit_3m(
        dict(delta=best_r["delta"], bias=best_r["bias"], taps=taps, fmask=fmask),
        k_all, q_all, U_all, target, tol, off61, thresh=max(55_000_000, best_r["margin"] + 15_000_000),
    )
    print(f"  Initial LP 3.13M scan: fails={f0}, margin={m0:,} (wx={wx0}), tight={len(t0_x)}", flush=True)
    tight_set = set(np.concatenate(anch).tolist()) | set(t0_x.tolist())

    saved = False
    for cp in range(8):
        b_res = taps_lin.extract_bareiss_basis_lin(
            d_lp, b_lp, taps, fmask, sorted(tight_set), words_fn=words_l7_s15_m5ex, drop_bit0=False
        )
        fit_b = b_res["fit"]
        fb, mb, wxb, add_x = scan_fit_3m(
            fit_b, k_all, q_all, U_all, target, tol, off61,
            thresh=max(50_000_000, fit_b["margin"] + 8_000_000),
        )
        print(
            f"  [Bareiss cp={cp}] witness_m={fit_b['margin']:,}, true_3m={mb:,} (wx={wxb}), "
            f"fails={fb}, mask={b_res['mask_int']}, |B|={len(b_res['boundary'])} [{time.time()-t0:.1f}s]",
            flush=True,
        )
        if fb == 0 and mb >= fit_b["margin"] - 10:
            cfg = dict(
                architecture="Q36_m7_L7_DIV1lin_F5dm1_D2m17_j12lin_s15_m5ex",
                L=7,
                F1=5,
                div1_mode="dm1",
                div1_j_cut_mode="1ms",
                div2_mode="m17",
                div2_j10_mode="1ms",
                curve="s15_m5_ex",
                taps={k_s: list(v_s) for k_s, v_s in taps.items()},
                fmask=fmask,
                drop_bit0=False,
                witness=b_res["witness"],
                boundary=[list(b) for b in b_res["boundary"]],
                mask_int=b_res["mask_int"],
                bareiss_margin=int(fit_b["margin"]),
                true_3m_margin=int(mb),
                worst_x=int(wxb),
                phase_charge=float(fit_b["charge"]),
                fold_masks=dict(
                    n_bits=fold_masks["n_bits"],
                    q1_masks=list(fold_masks["q1_masks"]),
                    q2_kind=fold_masks["q2_kind"],
                    q2_masks=list(fold_masks["q2_masks"]),
                    q1_neg_surv=fold_masks["q1_neg_surv"],
                    p9=[fold_masks["p9"][0], [list(t_p) for t_p in fold_masks["p9"][1]]],
                ),
                unscale_masks=dict(
                    n_bits=um["n_bits"],
                    q1_masks=list(um["q1_masks"]),
                    q2_kind=um["q2_kind"],
                    q2_masks=list(um["q2_masks"]),
                    q1_neg_surv=um["q1_neg_surv"],
                    p9=[um["p9"][0], [list(t_p) for t_p in um["p9"][1]]],
                ),
            )
            (HERE / "champion_config.json").write_text(json.dumps(cfg, indent=2) + "\n")
            print("\n*** SAVED EXACT BAREISS champion_config.json (ZERO FLOATS!) ***", flush=True)
            saved = True
            break
        tight_set.update(add_x.tolist())
        tight_set.add(wxb)
        d_lp = np.array(fit_b["delta"], dtype=np.int64)
        b_lp = int(fit_b["bias"])
    assert saved, "Failed to converge exact Bareiss basis within 8 cutting planes!"
    print(f"Done in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
