# SPDX-License-Identifier: Apache-2.0
"""Continuous (unquantized) error_2 floor of a shape, warm-started from the public basin.

Shape (R, B', C') is obtained from the public (9,127,45) 7-bit solution by dropping the
least important vectors (sum_c |w|) and/or the smallest copies (||w_rc||_1) of every rho;
then Levenberg-Marquardt-CG on (theta, w) minimizes ||V V^T - G||_F with continuous
angles.  Lambda is NOT constrained: this is the error_2 floor of the shape near this basin,
a lower bound for what any 7-bit QAT of that shape could reach from here.
"""
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(2)
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ref as RF  # noqa: E402
from nf.core import Kernels  # noqa: E402
from nf.lm import LMSolver  # noqa: E402


def main():
    sub = sys.argv[1]
    kdrop, mdrop = int(sys.argv[2]), int(sys.argv[3])
    tlimit = float(sys.argv[4])
    out = sys.argv[5]
    init = sys.argv[6] if len(sys.argv) > 6 else None
    w0, W0, edges, words = RF.load_submission(sub)
    R, B, C = w0.shape
    theta = np.pi * words[RF.N:].reshape(R, B, RF.N - 1) / 64.0
    imp = np.abs(w0).sum(axis=2)
    l1c = np.abs(w0).sum(axis=1)
    keepb = np.stack([np.sort(np.argsort(imp[r])[kdrop:]) for r in range(R)])
    keepc = np.stack([np.sort(np.argsort(l1c[r])[mdrop:]) for r in range(R)])
    th = np.stack([theta[r, keepb[r]] for r in range(R)])
    w = np.stack([w0[r][np.ix_(keepb[r], keepc[r])] for r in range(R)])
    if init is not None:
        d = np.load(init)
        th, w = d["theta"], d["w"]
    K = Kernels()
    lm = LMSolver(K, th, w, edges)
    log = open(out + ".log", "a")
    msg = "shape (%d,%d,%d) start e2 %.4f mHa" % (R, B - kdrop, C - mdrop, lm.error2() * 1e3)
    print(msg, flush=True)
    log.write(msg + "\n")
    t0 = time.time()
    hist = []
    while time.time() - t0 < tlimit:
        lm.run(steps=20, cg_iters=30, log_every=0)
        e = lm.error2()
        hist.append((time.time() - t0, e))
        msg = "  t %6.0fs  e2 %.5f mHa  mu %.1e" % (time.time() - t0, e * 1e3, lm.mu)
        print(msg, flush=True)
        log.write(msg + "\n")
        log.flush()
        th_n, w_n = lm.numpy()
        np.savez(out + ".npz", theta=th_n, w=w_n, edges=edges, keepb=keepb, keepc=keepc)
        if len(hist) > 6 and hist[-6][1] - e < 1e-3 * e:
            break
    # exact float64 error_2
    th_n, w_n = lm.numpy()
    from nf.core import decode_np, error2_np
    u = decode_np(th_n, edges)
    e64 = error2_np(u, w_n, RF.load()["G"])
    json.dump(dict(shape=[R, B - kdrop, C - mdrop], e2_cont=e64, hist=hist), open(out + ".json", "w"), indent=1)
    msg = "final exact e2 %.6f mHa" % (e64 * 1e3)
    print(msg, flush=True)
    log.write(msg + "\n")


if __name__ == "__main__":
    main()
