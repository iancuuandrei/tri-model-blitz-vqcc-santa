# SPDX-License-Identifier: Apache-2.0
"""Progressive locking: put a chunk of free angles on the grid, re-converge everything else, repeat.

Usage: progressive.py <solution> <tree> <brot> [key=value ...]
"""
import femoco as f
import gn
import guard
import anneal

import json
import sys
import time

import numpy as np


class Progressive(anneal.Homotopy):
    """Locking order. Candidates are the pool * count stiffest free angles; the chunk is the
    `count` candidates with the smallest

        |offset| / (step / 2) - log(H / H_cut) / log(urgency).

    Well aligned angles go first. An angle `urgency` times stiffer than the softest candidate
    beats every aligned one, so nothing stiff is left for the end. pool = 1 is stiff-first.
    """

    pool, urgency = 1.0, 1e9

    def freeze(self, count):
        d = np.where(self.frozen, -1.0, self.diag).ravel()
        u = gn.kern.frames(self.theta, self.edges, False)[0]
        th = f.angles_of(u, self.edges)
        pick = np.argsort(-d, kind="stable")[: int(count * self.pool)]
        pick = pick[d[pick] >= 0]
        if len(pick) > count:
            late = np.log(np.maximum(d[pick], 1e-30) / max(d[pick[-1]], 1e-30)) / np.log(self.urgency)
            score = 2 * abs(self.offset(th)).ravel()[pick] / self.step - late
            pick = pick[np.argsort(score, kind="stable")[:count]]
        self.rms = float(np.sqrt(np.mean((self.offset(th).ravel()[pick] / self.step) ** 2)))
        mask = np.zeros(d.size, bool)
        mask[pick] = True
        self.frozen |= mask.reshape(self.frozen.shape)
        self.theta = np.where(self.frozen, self.snap(th), th)
        self.linearize()

    def relax(self, steps, itmax, stop):
        none = np.zeros(self.theta.shape)
        n = 0
        for n in range(1, steps + 1):
            before = self.val
            ok = self.stage(none, itmax, tol=0.03)
            if not ok or 1 - self.val / before < stop:
                break
        return n

    ckpt = None

    def save(self, c):
        if self.ckpt:
            tmp = self.ckpt.with_suffix(".tmp.npz")
            np.savez(tmp, theta=self.theta, w=self.w, frozen=self.frozen, damp=self.damp, c=c, cg=self.cg, cuts=self.cuts, spent=time.time() - self.t0)
            tmp.replace(self.ckpt)

    def resume(self, c):
        """State after the last finished chunk of an interrupted run, if there is one."""
        if not (self.ckpt and self.ckpt.exists()):
            return c
        z = np.load(self.ckpt)
        self.theta, self.w, self.frozen = z["theta"], z["w"], z["frozen"]
        self.damp, self.cg, self.cuts, self.t0 = float(z["damp"]), int(z["cg"]), int(z["cuts"]), time.time() - float(z["spent"])
        self.linearize()
        self.log(f"  resumed at {int(self.frozen.sum())} locked angles")
        return float(z["c"])

    def run_chunks(self, first, growth, steps, itmax, stop):
        c = self.resume(float(first))
        while not self.frozen.all():
            left = int((~self.frozen).sum())
            n = min(int(c), left)
            if self.pool > 1 and left > 3000:
                n = min(n, int(left / self.pool))  # keep the pool at its full relative size
            c *= growth
            self.freeze(n)
            raw = self.val**0.5
            k = self.relax(steps, itmax, stop)
            self.log(f"  frozen {int(self.frozen.sum()):6d}  offset rms {self.rms:.3f}  rounded {1e3 * raw:7.2f} -> {1e3 * self.val**0.5:7.3f} mHa in {k:2d} steps, damp {self.damp:.0e}, cg {self.cg}, cut {self.cuts} [{time.time() - self.t0:.0f}s]")
            self.save(c)
        return self


if __name__ == "__main__":
    name, tree, brot = sys.argv[1], sys.argv[2], int(sys.argv[3])
    opt = dict(first=1024.0, growth=1.6, steps=12.0, itmax=60.0, stop=0.004, pool=1.0, urgency=1e9)
    opt.update((k, float(v)) for k, v in (a.split("=") for a in sys.argv[4:]))
    ref = f.Ref()
    th, w, e, _ = anneal.start(name, tree)
    P = Progressive(ref, th, w, e, brot, log=lambda s: print(s, flush=True))
    P.pool, P.urgency = opt["pool"], opt["urgency"]
    cont = P.val**0.5
    tag = "-".join(f"{k}{opt[k]:g}" for k in ("first", "growth", "steps", "pool", "urgency"))
    P.ckpt = guard.WORK / f"ckpt-{name}-{tree}-b{brot}-{tag}.npz"
    P.run_chunks(int(opt["first"]), opt["growth"], int(opt["steps"]), int(opt["itmax"]), opt["stop"])
    e2 = P.finish()
    row = dict(method="progressive", solution=name, tree=tree, brot=brot, **opt, continuous=cont, e2=e2,
               quantization_part=float(np.sqrt(max(0, e2**2 - cont**2))), cg=P.cg, seconds=time.time() - P.t0)
    print("RESULT", {k: (round(1e3 * v, 3) if k in ("continuous", "e2", "quantization_part") else v) for k, v in row.items()}, flush=True)
    with open(guard.WORK / "progressive.jsonl", "a") as o:
        o.write(json.dumps(row) + "\n")
    np.savez(guard.WORK / f"p-{name}-{tree}-b{brot}-{tag}.npz", words=P.words(), w=P.w, edges=P.edges, brot=brot, e2=e2)
    P.ckpt.unlink(missing_ok=True)
