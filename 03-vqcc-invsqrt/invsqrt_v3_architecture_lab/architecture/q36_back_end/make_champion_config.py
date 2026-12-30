# SPDX-License-Identifier: Apache-2.0
"""Synthesize exact unscale masks (POST_Q1, POST_Q2_STUMP, p9) and exact 34-witness
fraction-free Bareiss rational coordinates `(WITNESS, BOUNDARY, MASK_INT)` from our
verified 3.13M phase champion (`probes/best_fm3_champ.json`), verify across ALL 3,133,452
inputs, and save `champion_config.json`.
"""
import json
import os
import sys
import time
from pathlib import Path

for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

HERE = Path(__file__).resolve().parent
SKIP_ROOT = HERE.parent / "council58" / "skip"
for _p in (str(HERE), str(HERE / "probes"), str(SKIP_ROOT), str(SKIP_ROOT / "vendor")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402
from exception import adjust_pre_div2, offset  # noqa: E402
from folded import correction  # noqa: E402
from numeric import reference  # noqa: E402
import bm_opt  # noqa: E402
import endpoint_opt  # noqa: E402
import build_q36_back_end as bq  # noqa: E402


def main():
    t0 = time.time()
    champ = json.loads((HERE / "probes" / "best_fm3_champ.json").read_text())
    taps = {k: tuple(v) for k, v in champ["taps"].items()}
    bm_opt.validate_taps(taps)
    fmask = int(champ["fmask"])
    print(
        f"Loaded champion: margin={champ['margin']:,}, wx={champ['worst_x']}, "
        f"fmask={fmask}, source={champ['source']}",
        flush=True,
    )

    # 1. Synthesize & verify exact unscale_masks for champion taps
    um = endpoint_opt.synth_unscale_for_taps(taps=taps, seed=20261230, try_rank2=False)
    assert endpoint_opt.verify_unscale_masks(um, taps=taps)
    print(
        f"Synthesized unscale_masks: q2_kind={um['q2_kind']}, q1_neg_surv={um['q1_neg_surv']}, "
        f"q1={um['q1_masks']}, q2={um['q2_masks']} [{time.time()-t0:.1f}s]",
        flush=True,
    )

    # 2. Extract exact 34-witness Bareiss basis & verify across ALL 3,133,452 inputs
    H = correction()
    N = 3133452
    d_lp = np.array(champ["delta"], dtype=np.int64)
    b_lp = int(champ["bias"])

    def scan_fit_3m(fit_dict, thresh=55_000_000):
        bu = np.uint64(fit_dict["bias"] % (1 << 64))
        dl = [int(z) for z in fit_dict["delta"]]
        mn = 1 << 62
        wx = -1
        fails = 0
        tight = []
        for lo in range(1, N + 1, 262144):
            hi = min(lo + 262144, N + 1)
            x = np.arange(lo, hi, dtype=np.int64)
            k, q, P, _, _ = adjust_pre_div2(x)
            u = 2 * P + H[(P >> 7) + 2048]
            y, _ = bm_opt.adjusted(q, u, k, taps=taps)
            w = endpoint_opt.observable(y, k, fmask=fmask)
            t, tol = reference(x)
            of61 = offset(x).astype(np.uint64) << 61
            ph = (w.astype(np.uint64) << 28) + of61 + bu
            for j, dj in enumerate(dl):
                ph += (((w >> j) & 1) * dj).astype(np.uint64)
            sl = tol - np.abs((ph - t).view(np.int64))
            m = int(sl.min())
            if m < mn:
                mn = m
                wx = int(x[int(sl.argmin())])
            fails += int(np.sum(sl <= 0))
            ix = np.flatnonzero(sl < thresh)
            if len(ix):
                tight.append(x[ix])
        return fails, mn, wx, (np.concatenate(tight) if tight else np.array([], dtype=np.int64))

    rng = np.random.default_rng(42)
    anch = [np.arange(1, 1025, dtype=np.int64)]
    for lo, hi, cnt in [(1025, 16384, 500), (16384, 262144, 800), (262144, N + 1, 1200)]:
        anch.append(rng.integers(lo, hi, cnt, dtype=np.int64))
    f0, m0_chk, wx0_chk, t0_x = scan_fit_3m(
        dict(delta=champ["delta"], bias=champ["bias"]), thresh=65_000_000
    )
    print(
        f"Initial LP scan 3.13M: fails={f0}, margin={m0_chk:,} (wx={wx0_chk}), "
        f"tight<65M={len(t0_x)} [{time.time()-t0:.1f}s]",
        flush=True,
    )
    tight_set = set(np.concatenate(anch).tolist()) | set(t0_x.tolist())

    for cp in range(5):
        b_res = bq.extract_bareiss_basis(d_lp, b_lp, taps, fmask, sorted(tight_set))
        fit_b = b_res["fit"]
        fb, mb, wxb, add_x = scan_fit_3m(fit_b, thresh=max(55_000_000, fit_b["margin"] + 5_000_000))
        print(
            f"[Bareiss cp={cp}] witness_m={fit_b['margin']:,}, true_3m={mb:,} (wx={wxb}), "
            f"fails={fb}, mask={b_res['mask_int']}, |B|={len(b_res['boundary'])} [{time.time()-t0:.1f}s]",
            flush=True,
        )
        if fb == 0 and mb >= fit_b["margin"] - 10:
            cfg = dict(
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
            break
        tight_set.update(add_x.tolist())
        d_lp = np.array(fit_b["delta"], dtype=np.int64)
        b_lp = int(fit_b["bias"])


if __name__ == "__main__":
    main()
