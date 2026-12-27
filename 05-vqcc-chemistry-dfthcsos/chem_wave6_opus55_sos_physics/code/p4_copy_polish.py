# SPDX-License-Identifier: Apache-2.0
"""C-reduction probe: (9,127,45) -> (9,127,C') keeping the public 7-bit words as far as possible.

1. Start from the fixed-word e2-minimal weights of the reduced copy set (p2_prune_e2 output).
2. Alternate exact discrete single-word moves (nf.discrete, weights fixed) with a short
   e2-only weight refit, counting changed two-body words.
3. Stop at a target e2 (default 19.0 mHa, leaving room for the lambda_eff structure).
Then the caller runs the exact constrained lambda_eff refit (fw.FixedWords) on the result.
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
from nf.discrete import DiscretePolisher  # noqa: E402
from nf.lm import LMSolver  # noqa: E402


def main():
    sub, prune_npz, out = sys.argv[1], sys.argv[2], sys.argv[3]
    target = float(sys.argv[4]) if len(sys.argv) > 4 else 0.019
    tlimit = float(sys.argv[5]) if len(sys.argv) > 5 else 3000
    w0, W0, edges, words = RF.load_submission(sub)
    R, B, C = w0.shape
    d = np.load(prune_npz)
    cmask = d["cmask"]
    keepc = np.stack([np.flatnonzero(cmask[r]) for r in range(R)])
    w = np.stack([d["w"][r][:, keepc[r]] for r in range(R)])          # R,B,C'
    wd = words[RF.N:].reshape(R, B, RF.N - 1).copy()
    wd0 = wd.copy()
    K = Kernels()
    pol = DiscretePolisher(K, wd, w, edges, brot=7)
    log = open(out + ".log", "a")

    def say(s):
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    say("start C'=%d e2 %.5f mHa" % (w.shape[2], pol.error2() * 1e3))
    t0 = time.time()
    it = 0
    while time.time() - t0 < tlimit:
        it += 1
        gain, k = pol.sweep(frac=0.2, deltas=(-1, 1))
        # short weight-only refit (LM with frozen angles)
        wds, ws = pol.numpy()
        lm = LMSolver(K, wds * np.pi / 64.0, ws, edges, fix_theta=True)
        lm.run(steps=6, cg_iters=30, log_every=0)
        _, ws = lm.numpy()
        pol.w = torch.tensor(ws, device=K.device, dtype=torch.float32)
        pol.refresh()
        nchg = int((pol.words.cpu().numpy() != wd0).sum())
        say("  it %3d moves %4d  e2 %.5f mHa  changed words %5d  (%.0fs)" % (
            it, k, pol.error2() * 1e3, nchg, time.time() - t0))
        np.savez(out + ".npz", words2b=pol.words.cpu().numpy(), w=pol.w.double().cpu().numpy(),
                 keepc=keepc, edges=edges)
        if pol.error2() <= target or (k == 0 and gain == 0.0):
            break
    json.dump(dict(final_e2=pol.error2(), changed=int((pol.words.cpu().numpy() != wd0).sum())),
              open(out + ".json", "w"))


if __name__ == "__main__":
    main()
