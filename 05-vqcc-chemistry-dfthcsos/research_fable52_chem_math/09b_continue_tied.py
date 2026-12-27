"""Continue polishing a tied (shared-frame) checkpoint; logs the convergence curve.

usage: python 09b_continue_tied.py ckpt/tied_xxx.npz iters rounds [outname]
"""
import sys
import time
from pathlib import Path

import numpy as np

import fx_common as fx
import fx_train

path = Path(sys.argv[1])
iters, rounds = int(sys.argv[2]), int(sys.argv[3])
outname = sys.argv[4] if len(sys.argv) > 4 else path.stem + "_long"
z = np.load(path)
vd, w, tie = np.array(z["Vd"]), np.array(z["W"]), np.array(z["tie"])
R, B, C = w.shape
m = fx.build_mpack()
tgt = fx_train.LowRankTarget(800)
e0 = 1e3 * fx.e2_of(m, vd[tie.ravel()].reshape(R, B, fx.N), w)
print(f"[{outname}] start e2 {e0:.4f} mHa, distinct {vd.shape[0]}, nominal ({R},{B},{C})", flush=True)
curve = [{"evals": 0, "e_mHa": e0}]
t0 = time.time()
total = 0
for rd in range(rounds):
    vd, w, hist = fx_train.train(m, vd, w, iters=iters, rounds=1, tag=f"{outname}-r{rd}", target=tgt, tie=tie,
                                 log=lambda s: print(s, flush=True))
    total += hist[-1]["evals"]
    e = 1e3 * fx.e2_of(m, vd[tie.ravel()].reshape(R, B, fx.N), w)
    curve.append({"evals": total, "e_mHa": e, "seconds": time.time() - t0})
    np.savez(fx.HERE / "ckpt" / f"{outname}.npz", Vd=vd, W=w, tie=tie, err2=e * 1e-3)
    fx.dump_json(fx.HERE / "results" / f"09b_{outname}.json",
                 {"source": str(path), "shape": [R, B, C], "n_distinct": int(vd.shape[0]), "curve": curve})
    print(f"[{outname}] after round {rd}: {e:.4f} mHa ({time.time() - t0:.0f}s)", flush=True)
