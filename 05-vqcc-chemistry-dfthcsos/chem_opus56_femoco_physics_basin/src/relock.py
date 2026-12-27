# SPDX-License-Identifier: Apache-2.0
"""Second pass over a fully locked table: free everything but the stiffest angles, re-converge, lock again.

Usage: relock.py <locked table in work/ (without .npz)> <angles kept> <out name> [key=value ...]
"""
import femoco as f
import guard
import progressive as pg

import json
import sys
import time

import numpy as np

src, keep, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
opt = dict(first=1000.0, growth=1.4, steps=60.0, itmax=60.0, stop=0.0005, relax=60.0)
opt.update((k, float(v)) for k, v in (a.split("=") for a in sys.argv[4:]))
z = np.load(guard.WORK / f"{src}.npz")
brot = int(z["brot"])
ref = f.Ref()
P = pg.Progressive(ref, np.asarray(z["words"]) * 2 * np.pi / 2**brot, np.asarray(z["w"], float), z["edges"], brot, log=lambda s: print(s, flush=True))
P.ckpt = guard.WORK / f"ckpt-{out}.npz"
start = P.val**0.5
print(f"start e2 {1e3 * start:.4f} mHa, stored {1e3 * float(z['e2']):.4f}", flush=True)
if not P.ckpt.exists():
    order = np.argsort(-P.diag, axis=None, kind="stable")
    P.frozen.ravel()[:] = False
    P.frozen.ravel()[order[:keep]] = True
    P.linearize()
    for _ in range(int(opt["relax"]) // 10):
        k = P.relax(10, int(opt["itmax"]), opt["stop"])
        print(f"  {keep} kept: {1e3 * P.val**0.5:.3f} mHa, damp {P.damp:.0e}, cg {P.cg} [{time.time() - P.t0:.0f}s]", flush=True)
        P.save(opt["first"])
        if k < 10:
            break
P.run_chunks(int(opt["first"]), opt["growth"], int(opt["steps"]), int(opt["itmax"]), opt["stop"])
e2 = P.finish()
row = dict(method="relock", source=src, keep=keep, out=out, brot=brot, **opt, start=start, e2=e2, cg=P.cg, seconds=time.time() - P.t0)
print("RESULT", {k: (round(1e3 * v, 3) if k in ("start", "e2") else v) for k, v in row.items()}, flush=True)
with open(guard.WORK / "relock.jsonl", "a") as o:
    o.write(json.dumps(row) + "\n")
np.savez(guard.WORK / f"p-{out}.npz", words=P.words(), w=P.w, edges=P.edges, brot=brot, e2=e2)
P.ckpt.unlink(missing_ok=True)
