"""Astra's e_out / e_in split, completed to an exact THREE-way split with the block term.

Astra:   e2^2 = e_out^2 + e_in^2,   e_out = || M - Pi M Pi ||   (Pi = projector on the span of ALL projectors).
But e_in contains a part that no weight refit can remove: the cross-group core entries that the block-diagonal
DF-THC core is not allowed to use.  With the exact solvers of fx_frame.Frames:

    e2^2 = e_out^2                                  outside the span of all rows            (frames only)
         + (e_psd^2 - e_out^2)   =: e_block^2       inside the span, across groups          (frames only)
         + (e2^2 - e_psd^2)      =: e_wts^2         rank C / actual weights                 (fixable by weights)

e_psd = best PSD block core of any rank for these frames (convex optimum, block coordinate descent).
For quantised tables the vectors are decoded from the stored words on the stored tree.
Tables: public comparator (read-only), #48 certified words, #48 cold continuous, cold (9,127,45) screen.
RAM: about 260 MB for 1,651 rows; run alone.
"""
import importlib
import sys
import time

import _paths
import fx_common as fx
import numpy as np
from fx_frame import Frames

diag = importlib.import_module("03_checkpoint_diagnostics")


def decoded(path):
    z = np.load(path, allow_pickle=False)
    words = np.array(z["angle_words"]).astype(np.int64)
    brot = int(np.array(z["brot"])) if "brot" in z.files else 7
    w = np.array(z["W"], dtype=np.float64)
    u = fx.reconstruct_u_vectors(words[fx.N:] / float(1 << (brot - 1)), np.array(z["tree_edges"]))
    return u.reshape(w.shape[0], w.shape[1], fx.N), w


def three_way(name, u, w, m):
    t0 = time.time()
    R, B, C = w.shape
    u = fx.unit(u)
    e2 = fx.e2_of(m, u, w)
    fr = Frames(m, u)
    h0 = [fr.l[r].T @ (w[r] @ w[r].T) @ fr.l[r] for r in range(R)]
    hc, hist = fr.bcd(rank=C, init=h0, sweeps=60, tol=1e-6)
    hp, histp = fr.bcd(rank=None, init=hc, sweeps=60, tol=1e-6)
    e_out, _ = fr.full_core_error()
    e_c, e_psd = hist[-1], histp[-1]
    out = {"table": name, "shape": [R, B, C], "e2_mHa": 1e3 * e2, "e_out_mHa": 1e3 * e_out,
           "e_psd_mHa": 1e3 * e_psd, "e_rankC_exact_weights_mHa": 1e3 * e_c,
           "e_block_mHa": 1e3 * float(np.sqrt(max(e_psd ** 2 - e_out ** 2, 0.0))),
           "e_weights_and_rank_mHa": 1e3 * float(np.sqrt(max(e2 ** 2 - e_psd ** 2, 0.0))),
           "share_out": e_out ** 2 / e2 ** 2, "share_block": (e_psd ** 2 - e_out ** 2) / e2 ** 2,
           "share_weights_rank": (e2 ** 2 - e_psd ** 2) / e2 ** 2,
           "astra_e_in_mHa": 1e3 * float(np.sqrt(max(e2 ** 2 - e_out ** 2, 0.0))), "seconds": time.time() - t0}
    del fr
    return out


def main():
    m = fx.build_mpack()
    res = []
    jobs = []
    if _paths.PUBLIC_COMPARATOR.exists():
        jobs.append(("public comparator, 7-bit words (9,127,45)", lambda: decoded(_paths.PUBLIC_COMPARATOR)))
    jobs.append(("#48 certified 7-bit words (13,127,32)", lambda: decoded(_paths.W12 / "best" / "submission.npz")))
    for tag, label in (("s9_127_45", "cold screen continuous (9,127,45)"), ("s13_127_33", "#48 cold continuous (13,127,33)"),
                       ("s9_105_45", "cold screen continuous (9,105,45)")):
        e, f = diag.best_screen(tag)
        jobs.append((label, (lambda f=f: diag.load_ckpt(f))))
    only = sys.argv[1:]
    for name, loader in jobs:
        if only and not any(o in name for o in only):
            continue
        u, w = loader()
        r = three_way(name, u, w, m)
        res.append(r)
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
        fx.dump_json(_paths.RESULTS / "a2_three_way.json", res)


main()
