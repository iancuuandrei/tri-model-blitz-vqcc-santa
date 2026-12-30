# SPDX-License-Identifier: Apache-2.0
"""Synthesize exact END.class unscale masks (auto-trying 9.00-T Rank-2 Q2 first, then 9.50-T Stump-CCZ)
and exact 34-witness fraction-free Bareiss rational coordinates `(WITNESS, BOUNDARY, MASK_INT)`
for our DIV1_hyb(K=5, F1=6, cm='s', dc=15) + skip DIV2 + router_opt champion!"""
from __future__ import annotations

import json, os, sys, time
for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
SKIP = ARCH / "council58" / "skip"
Q36BE = ARCH / "q36_back_end"
for _p in (HERE, Q36BE, SKIP, SKIP / "vendor"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from exception import offset
from folded import correction
from numeric import reference
import bm_opt, endpoint_opt, build_q36_back_end as bq
from opt_taps_hyb import adjust_pre_div2_hyb

N = 3133452
H_CORR = correction()


def words_fn_hyb(xs):
    k_r, q_in, P, _, _ = adjust_pre_div2_hyb(xs)
    u = 2 * P + H_CORR[(P >> 7) + 2048]
    return k_r, q_in, u


def make_words_255_fn(taps):
    def _fn():
        x255 = np.arange(1, 256, dtype=np.int64)
        k_r, q_in, P, _, k_orig = adjust_pre_div2_hyb(x255)
        u = 2 * P + H_CORR[(P >> 7) + 2048]
        y, r = bm_opt.adjusted(q_in, u, k_r, taps=taps)
        return k_r, q_in, y, r, k_orig
    return _fn


def build_config(taps_json_path=None):
    t0 = time.time()
    p_in = Path(taps_json_path) if taps_json_path else (HERE / "best_taps_hyb.json")
    champ = json.loads(p_in.read_text())
    foldk = json.loads((HERE / "foldk_masks_hyb.json").read_text())["s_dc15"]
    taps = {k: tuple(v) for k, v in champ["taps"].items()}
    bm_opt.validate_taps(taps)
    fmask = int(champ["fmask"])
    print(f"Loaded taps champion: M={champ['margin']:,}, wx={champ['worst_x']}, fm={fmask}, src={champ['source']}", flush=True)

    # 1. Synthesize & verify exact unscale_masks for champion taps (try 9.00-T Rank-2 first, fallback 9.50-T Stump!)
    w255_fn = make_words_255_fn(taps)
    um = endpoint_opt.synth_unscale_for_taps(taps=taps, words_255_fn=w255_fn, seed=20261230, try_rank2=True)
    assert endpoint_opt.verify_unscale_masks(um, taps=taps, words_255_fn=w255_fn)
    print(f"Synthesized END.class unscale_masks: q2_kind={um['q2_kind']}, q1_neg_surv={um['q1_neg_surv']} [{time.time()-t0:.1f}s]", flush=True)

    # 2. Extract exact 34-witness Bareiss rational basis & verify across ALL 3,133,452 inputs!
    d_lp = np.array(champ["delta"], dtype=np.int64)
    b_lp = int(champ["bias"])

    # Precompute full 3.13M w once for ultra-fast scans!
    x_all = np.arange(1, N + 1, dtype=np.int64)
    k_all, q_all, u_all = words_fn_hyb(x_all)
    y_all, _ = bm_opt.adjusted(q_all, u_all, k_all, taps=taps)
    w_all = endpoint_opt.observable(y_all, k_all, fmask=fmask)
    t_all, tol_all = reference(x_all)
    off_all = offset(x_all).astype(np.uint64) << 61
    lut_bits = ((np.arange(2048, dtype=np.int64)[:, None] >> np.arange(11, dtype=np.int64)[None, :]) & 1)
    c0 = (w_all & 0x7FF).astype(np.int32)
    c1 = ((w_all >> 11) & 0x7FF).astype(np.int32)
    c2 = ((w_all >> 22) & 0x7FF).astype(np.int32)
    e_raw_all = ((w_all.astype(np.uint64) << 28) + off_all - t_all).view(np.int64)

    def scan_fit_3m(fit_dict, thresh=55_000_000):
        dl = np.array(fit_dict["delta"], dtype=np.int64)
        b_i = int(fit_dict["bias"])
        L0 = lut_bits @ dl[0:11]; L1 = lut_bits @ dl[11:22]; L2 = lut_bits @ dl[22:33]
        sl = tol_all - np.abs(e_raw_all + b_i + L0[c0] + L1[c1] + L2[c2])
        mn = int(sl.min())
        wx = int(sl.argmin()) + 1
        fails = int(np.sum(sl <= 0))
        ix = np.flatnonzero(sl < thresh)
        return fails, mn, wx, (ix + 1)

    rng = np.random.default_rng(42)
    anch = [np.arange(1, 1025, dtype=np.int64)]
    for lo, hi, cnt in [(1025, 16384, 500), (16384, 262144, 800), (262144, N + 1, 1200)]:
        anch.append(rng.integers(lo, hi, cnt, dtype=np.int64))
    f0, m0_chk, wx0_chk, t0_x = scan_fit_3m(dict(delta=champ["delta"], bias=champ["bias"]), thresh=65_000_000)
    print(f"Initial LP scan 3.13M: fails={f0}, M={m0_chk:,} (wx={wx0_chk}), tight<65M={len(t0_x)} [{time.time()-t0:.1f}s]", flush=True)
    tight_set = set(np.concatenate(anch).tolist()) | set(t0_x.tolist())

    for cp in range(6):
        b_res = bq.extract_bareiss_basis(d_lp, b_lp, taps, fmask, sorted(tight_set), words_fn=words_fn_hyb)
        fit_b = b_res["fit"]
        fb, mb, wxb, add_x = scan_fit_3m(fit_b, thresh=max(52_000_000, fit_b["margin"] + 5_000_000))
        print(f"[Bareiss cp={cp}] witness_m={fit_b['margin']:,}, true_3m={mb:,} (wx={wxb}), fails={fb}, mask={b_res['mask_int']}, |B|={len(b_res['boundary'])} [{time.time()-t0:.1f}s]", flush=True)
        if fb == 0 and mb >= fit_b["margin"] - 10:
            cfg = dict(
                architecture="Q36_m7_DIV1_hyb_K5_F6_s_dc15 + DIV2_m7_opt + router_opt",
                div1_params=dict(K=5, F1=6, cm="s", dc=15),
                source=champ["source"],
                taps={k: list(v) for k, v in taps.items()},
                fmask=fmask,
                drop_bit0=False,
                witness=b_res["witness"],
                boundary=[list(b) for b in b_res["boundary"]],
                mask_int=b_res["mask_int"],
                bareiss_margin=int(fit_b["margin"]),
                true_3m_margin=int(mb),
                worst_x=int(wxb),
                phase_charge=float(fit_b["charge"]),
                foldk_masks=dict(
                    PRE_FI=foldk["PRE_FI"],
                    PRE_NINE=foldk["PRE_NINE"],
                    PRE_EIGHT=foldk["PRE_EIGHT"],
                ),
                unscale_masks=dict(
                    n_bits=um["n_bits"],
                    q1_masks=list(um["q1_masks"]),
                    q2_kind=um["q2_kind"],
                    q2_masks=list(um["q2_masks"]),
                    q1_neg_surv=um["q1_neg_surv"],
                    p9=[um["p9"][0], [list(t) for t in um["p9"][1]]],
                ),
            )
            (HERE / "champion_config.json").write_text(json.dumps(cfg, indent=2) + "\n")
            print("*** SAVED EXACT BAREISS champion_config.json!! ***", flush=True)
            return cfg
        tight_set.update(add_x.tolist())
        d_lp = np.array(fit_b["delta"], dtype=np.int64)
        b_lp = int(fit_b["bias"])
    raise RuntimeError("Bareiss basis did not converge in 6 cutting planes")


if __name__ == "__main__":
    build_config(sys.argv[1] if len(sys.argv) > 1 else None)
