# SPDX-License-Identifier: Apache-2.0
"""V10-TITAN A100-80GB Lane 1 Priority Strike (job_04b):
Untested A <= 1,462 (H_16 <= 92) B=95 / B=111 / B=63 SOTA-Killer Campaign!

Exact official costs_prepare.py discovery:
  - 13/95/33: A=1,311 (H16=82!), Q=405, T_nl=5,711, RC=429 -> 0 followers = 252.3M; #134 7-follower pattern = 234.9M!
  - 14/95/31: A=1,406 (H16=88!), Q=405, T_nl=5,744, RC=434 -> 0 followers = 258.6M; #134 7-follower pattern = 242.0M!
  - 14/95/29: A=1,406 (H16=88!), Q=405, T_nl=5,554, RC=406 -> #134 7-follower pattern = 238.4M!
  - 12/111/35: A=1,408 (H16=88!), Q=405, T_nl=6,100, RC=420 -> B=111 ultra-low extra_quant, 7-9 followers = 239-247M!
  - 12/111/33: A=1,408 (H16=88!), Q=405, T_nl=5,913, RC=396 -> #134 7-follower pattern = 243.5M!
  - 15/95/27: A=1,501 (H16=94),  Q=405, T_nl=5,548, RC=405 -> warm shrink from proven 15/95/29!
  - 15/95/29: A=1,501 (H16=94),  Q=405, T_nl=5,751, RC=435 -> deep warm push <11.8 mHa -> 7-10 non-colliding followers <243M!
  - 22/63/26: A=1,462 (H16=92!), Q=390, T_nl=5,444, RC=572 -> 0 followers = 247.9M; 2 followers = 241.0M!

Each shape runs:
  Phase 1: Full #105 DirectContinuation + Global LM (3x parallel A100 workers)
  Phase 2: Automatic v9_lock (guide * sin^2(64*theta) + StageLM + zero-carrier canonical + solve_one)
  Phase 3: Automatic NON-COLLIDING #134 Follower Ladder (disjoint-even L12 + pure L15, ZERO adjacent L12 collisions!)
  Phase 4: Raw FCIDUMP raw_check + atomic 5-minute Drive sync!
"""
import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOCK = threading.Lock()

TASKS = [
    # (name, mode, cont_budget_s, seed, v9_stages, v9_steps)
    ("13_95_33", "cold",     600, 401, 260, 170),
    ("14_95_31", "cold",     600, 401, 260, 170),
    ("14_95_29", "cold",     600, 401, 260, 170),
    ("15_95_27", "shrink15", 540, 401, 260, 170),
    ("15_95_29", "warm15",   540, 401, 260, 170),
    ("12_111_35", "cold",    600, 401, 260, 170),
    ("12_111_33", "cold",    600, 401, 260, 170),
    ("15_95_25", "shrink15", 540, 401, 260, 170),
    ("22_63_26", "cold",     600, 401, 260, 170),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sync_dir(src: Path, dst: Path | None) -> None:
    if dst is None or not src.exists():
        return
    dst.mkdir(parents=True, exist_ok=True)
    for f in sorted(src.rglob("*")):
        if f.is_symlink() or not f.is_file():
            continue
        if f.suffix not in {".npz", ".npy", ".json", ".jsonl", ".log"} or ".partial." in f.name:
            continue
        rel = f.relative_to(src)
        target = dst / rel
        try:
            if target.is_file() and sha256_file(f) == sha256_file(target):
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_suffix(target.suffix + ".syncing")
            shutil.copyfile(f, tmp)
            tmp.replace(target)
        except OSError:
            pass


def project_pure_l15_col(q, prev, weight, bits):
    """Pure L=15 row-independent P_LSB projection (ZERO 4-row XOR parity!)."""
    import numpy as np
    from shared_residue import parity
    assert bits in (2, 3) and np.array_equal(parity(q), parity(prev))
    size = 1 << (6 - bits)
    mid = 64 * parity(q.astype(int))
    x = (q.astype(int) - mid + 64) % 128 - 64
    stride = 1 << bits
    values = (((np.arange(size) * stride) + 32) % 64 - 32)[None, :] + (prev.astype(int)[:, None] % stride)
    price = (values - x[:, None]) ** 2 * weight[:, None]
    ix = price.argmin(1)
    z = ((values[np.arange(len(q)), ix] + mid) % 128).astype("u1")
    assert not ((z.astype(int) ^ prev.astype(int)) & (stride - 1)).any()
    assert not parity(z.astype(int) ^ prev.astype(int)).any()
    return z


def enforce_noncolliding(q, wgt, layout):
    """Enforce arbitrary non-colliding follower layout: dict[batch_idx -> (m, L)]."""
    from follow100 import project_column
    out = q.astype("u1", copy=True)
    for j in sorted(layout.keys()):
        m, L = layout[j]
        assert m in (16, 20) and L in (12, 15)
        for lane in range(5):
            i = j * 5 + lane
            bits = 3 if (m == 16 and lane < 4) else 2
            if L == 12:
                out[:, i] = project_column(out[:, i], out[:, i - 5], wgt[:, i], bits)
            else:
                out[:, i] = project_pure_l15_col(out[:, i], out[:, i - 5], wgt[:, i], bits)
    return out


def relax_noncolliding(p, path, dest, layout, cycles=3):
    """Relax free columns while keeping all follower-constrained columns and their entering predecessors intact."""
    import numpy as np
    from followers import Grid, costs, cpu
    import recover as re
    import coupled as co
    from fine4 import write_state
    from lambda_floor_polish import read
    from common import save, sha, log

    data, u, w, o, one = read(path)
    e = data["tree_edges"]
    q = data["angle_words"].astype("u1")
    raw = re.rawmodel(e)
    grid = Grid(p, q[76:], w, e)
    _, h = costs(grid, q[:76], o)
    del grid
    q = enforce_noncolliding(q, h, layout)

    # Freeze every follower batch AND its entering predecessor batch so XOR differences stay exact!
    frozen_batches = set()
    for j in layout:
        frozen_batches.add(j)
        frozen_batches.add(j - 1)
    forbid_cols = np.zeros(75, dtype=bool)
    for b in frozen_batches:
        forbid_cols[5 * b : 5 * b + 5] = True
    original_frozen = q[:, forbid_cols].copy()

    grid = Grid(p, q[76:], w, e)
    grid.canonical = True
    grid.mid = (((grid.q.long() >> 5) ^ (grid.q.long() >> 6)) & 1) * 64
    grid.forbid[:, forbid_cols] = True
    if not forbid_cols.all():
        for j in range(cycles):
            grid.refit(6)
            for k in range(8 if j == 0 else 5):
                grid.sweep(k % 2 == 1)
        grid.refit(8)
    q[76:] = (np.rint(cpu(grid.q)) % 128).astype("u1")
    w = cpu(grid.w)
    del grid

    u = co.decode(q[76:], e).reshape(*w.shape[:2], 76)
    p.chem.prev = None
    w, o, _ = p.chem.correct(u, w)
    os.environ["COUPLED_GPU"] = "1"
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    records = []

    def record(label):
        assert np.array_equal(q[:, forbid_cols], original_frozen)
        metrics = re.screen(raw, q, e, w, o)
        if not all(math.isfinite(float(v)) for v in metrics.values()):
            raise ArithmeticError(metrics)
        out = dest / (label + ".npz")
        write_state(out, U=u, W=w, H2_I=o + w.sum(1), tree_edges=e, angle_words=q, brot=7, **p.chem.fixed)
        records.append(dict(path=out.name, sha256=sha(out), layout={str(k): list(v) for k, v in layout.items()}, metrics=metrics))
        log("noncolliding_follow", label=label, layout=str(layout), **metrics)

    record("block")
    for j, eta in enumerate((1.2e-6, 3e-7, 1e-7)):
        y = co.tensor(u, w)
        H = raw.base - co.unpack(o.ravel() @ y)
        q[:76], _, _ = co.polish_one(H, q[:76], e, rounds=10, protected=forbid_cols)
        w, o = co.gap_retract(raw, y, w, o)
        w, o, _ = co.fit(raw, q, w, o, 305, 12.0, eta, 0.01983)
        record(f"joint{j}")

    def order(row):
        m = row["metrics"]
        return (
            max(m["e1_mHa"], m["e2_mHa"]) > 20.0 or m["E_gap"] <= 3.914898 or m["Lambda"] <= 49.0,
            max(m["e1_mHa"], m["e2_mHa"]),
            m["lambda_eff"],
        )

    best = min(records, key=order)
    save(dest / "follower.json", dict(records=records, best=best, source=sha(path)))
    return dest / best["path"], best["metrics"]


def run_worker(name: str, mode: str, budget_s: int, seed: int, stages: int, steps: int, out_dir: Path) -> None:
    os.environ["TITAN_OUTPUT"] = str(out_dir)
    os.environ["TITAN_TF32"] = "1"
    sys.path.insert(0, str(ROOT))
    os.chdir(ROOT)
    (ROOT / "runs").mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    import numpy as np
    import torch as t
    from chemistry import covariance
    from common import save, sha, log
    from continuation import History
    from lm_engine import LM, Problem, clock, cpu, finish, flush, gpu, start, tangent, unit, N, D
    from seeds import initialize
    from topology import select, STEP, validate
    from v9_lock import Lock
    from lambda_floor_polish import context, hprime, polish, factors, decode
    from joint_tree_1body import solve_one
    from shared_residue import plan
    from fine4 import write_state
    from raw_check import run as raw_run

    t.backends.cuda.matmul.allow_tf32 = True

    class DirectContinuation:
        def __init__(self, p, u, w, cone=False, beta=1e-6, eps=1e-4, mem=18):
            self.p = p
            self.cone = cone
            self.beta, self.eps = gpu(0.0 if cone else beta), eps
            self.r, self.b, self.c = r, b, c = w.shape
            self.nu = r * b * N
            self.x = self.join(gpu(u), gpu(np.sqrt(np.maximum(np.abs(w), 1e-12))) if cone else gpu(w))
            self.z = self.x.clone()
            self.g, self.step, self.origin = [t.zeros_like(self.x) for _ in range(3)]
            self.hist = History(len(self.x), mem)
            self.u_metric = t.empty((r * b, r * b) if not cone else (r, b, 1), device="cuda", dtype=t.float32)
            self.w_metric = t.empty((r, b, c), device="cuda", dtype=t.float64)
            self.l = gpu(np.zeros((r, b, b)))
            self.h = gpu(np.zeros((r, c, c)))
            self.e0 = t.empty_like(p.M, dtype=t.float32)
            self.y0 = t.empty((r, c, D), device="cuda", dtype=t.float32)
            self.p0 = t.empty((r, b, D), device="cuda", dtype=t.float32)
            self.target = p.M if cone else p.target
            self.it = self.calls = self.back = self.anchors = 0

        def split(self, v):
            return v[:self.nu].view(self.r, self.b, N), v[self.nu:].view(self.r, self.b, self.c)

        def join(self, a, b):
            return t.cat((a.flatten(), b.flatten()))

        def weights(self, q):
            return q.square() if self.cone else q

        def state(self):
            u, q = self.split(self.x)
            return cpu(u), cpu(self.weights(q))

        def anchor(self):
            u, q = self.split(self.x)
            p = self.p.project(u)
            W = self.weights(q)
            y = W.mT @ p
            flat = y.view(-1, D)
            e = t.addmm(self.target, flat.T, flat, beta=-1.0)
            self.p0.copy_(p)
            self.y0.copy_(y)
            self.e0.copy_(e)
            self.origin.copy_(self.x)
            self.anchors += 1
            return float(t.linalg.norm(e)) * 1000.0

        def metric(self):
            u, q = self.split(self.x)
            w = self.weights(q)
            k = (u @ u.mT).square()
            h = w.mT @ k @ w
            if self.cone:
                a = 2 * ((w @ h) * w).sum(-1, True)
                b = 4 * w * h.diagonal(dim1=-2, dim2=-1)[:, None, :]
                self.u_metric.copy_(1.0 / (a + 0.006 * a.mean().clamp_min(1e-14)))
                self.w_metric.copy_(1.0 / (b + 0.006 * b.mean().clamp_min(1e-14)))
            else:
                y = w.float().mT @ self.p.project(u.float()).float()
                g = (w.float() @ y).flatten(0, 1)
                v = u.float().flatten(0, 1)
                m = 2 * (v @ v.T) * (g @ g.T)
                d = m.diagonal()
                d.add_(0.008 * d + 0.00012 * d.mean().clamp_min(1e-12))
                self.u_metric.copy_(t.linalg.inv_ex(m)[0])
                dk, uk = np.linalg.eigh(cpu(k))
                dh, uh = np.linalg.eigh(cpu(h))
                self.l.copy_(gpu(uk))
                self.h.copy_(gpu(uh))
                lift = 0.002 if self.it < 900 else 0.00065
                self.w_metric.copy_(gpu(1.0 / (np.maximum(dk, 0)[:, :, None] * np.maximum(dh, 0)[:, None, :] + lift)))

        def pre(self, x):
            a, b = self.split(x)
            if self.cone:
                return self.join(a * self.u_metric, b * self.w_metric)
            l, h = self.l, self.h
            ap = (self.u_metric @ a.float().reshape(-1, N)).view_as(a).double()
            bp = l @ ((l.mT @ b @ h) * self.w_metric) @ h.mT
            return self.join(ap, bp)

        def fg(self):
            p = self.p
            u, q = self.split(self.z)
            u0, q0 = self.split(self.origin)
            w, w0 = self.weights(q), self.weights(q0)
            dp = p.k("diff", ((u + u0) * 0.5).float(), (u - u0).float(), p.ij, t.empty_like(self.p0))
            proj = self.p0 + dp
            dy = t.baddbmm((w - w0).float().mT @ proj, w0.float().mT, dp)
            delta = dy.view(-1, D).T @ (self.y0 + 0.5 * dy).view(-1, D)
            e = (delta + delta.T) + self.e0
            err = t.sum(e.square(), dtype=t.float64)
            y = self.y0 + dy
            g = (y.view(-1, D) @ e).view_as(y)
            gw = (proj @ g.mT).double()
            gu = p.k("adj", u.float(), (w.float() @ g).contiguous(), p.sym, t.empty_like(u, dtype=t.float32))
            if self.cone:
                gw *= 2 * q
                tax = t.zeros_like(err)
            else:
                soft = t.sqrt(w * w + self.eps ** 2)
                norm = soft.sum(1)
                mass = w.sum(1)
                tax = 0.5 * ((norm + mass) * (norm - mass)).sum()
                gw += self.beta * (norm[:, None, :] * w / soft - mass[:, None, :])
            return t.stack((0.25 * err + self.beta * tax, 1000 * err.sqrt(), (dy * dy).sum(), tax)), self.join(tangent(u, gu.double()), gw)

        def refresh(self):
            exact = self.anchor()
            self.z.copy_(self.x)
            info, g = self.fg()
            self.g.copy_(g)
            self.info = cpu(info)
            return exact

        def solve(self, seconds, tag, limit=500000):
            zero = nextlog = clock()
            self.metric()
            self.refresh()
            self.ng = t.zeros_like(self.g)
            last = 0
            while self.it < limit and clock() - zero < seconds:
                if self.it and self.it % 140 == 0:
                    self.metric()
                a, b = self.split(self.hist.apply(self.g, self.pre))
                self.step.copy_(self.join(tangent(self.split(self.x)[0], a), b))
                slope = float(self.step @ self.g)
                if not math.isfinite(slope) or slope <= 0:
                    self.hist.clear()
                    a, b = self.split(self.hist.apply(self.g, self.pre))
                    self.step.copy_(self.join(tangent(self.split(self.x)[0], a), b))
                    slope = float(self.step @ self.g)
                    if not (math.isfinite(slope) and slope > 0):
                        break
                step = 1.0
                for _ in range(18):
                    u_tr, w_tr = self.split(self.x - step * self.step)
                    self.z.copy_(self.join(unit(u_tr), w_tr))
                    info, g = self.fg()
                    trial = cpu(info)
                    self.calls += 1
                    if math.isfinite(trial[0]) and trial[0] <= self.info[0] - 1e-4 * step * slope:
                        break
                    step *= 0.5
                    self.back += 1
                else:
                    self.hist.clear()
                    self.refresh()
                    if self.it == last:
                        break
                    last = self.it
                    continue
                self.ng.copy_(g)
                if float(self.hist.insert(self.z - self.x, self.ng - self.g, self.pre)) <= 0:
                    self.hist.clear()
                self.x.copy_(self.z)
                self.g.copy_(self.ng)
                self.it += 1
                self.info = trial
                if self.info[2] > 0.0006 or self.it % 200 == 0:
                    self.refresh()
                if clock() > nextlog:
                    log("bfgs", tag=tag, i=self.it, elapsed=round(clock() - zero, 1), fit=float(self.info[1]))
                    nextlog = clock() + 30
            log("bfgs_end", tag=tag, i=self.it, elapsed=round(clock() - zero, 1), fit=float(self.anchor()))
            return self.state()

    def run_cont(p, u, w, secs, tag, cone=False, beta=1e-6, eps=1e-4, limit=500000):
        job = DirectContinuation(p, u, w, cone=cone, beta=beta, eps=eps)
        u, w = job.solve(secs, tag, limit=limit)
        del job
        flush()
        return u, w

    def run_shrink(p, u, w, c, rounds=10, blend=1.0):
        z = covariance(u, w, c, p.target, rounds)
        if blend < 1.0:
            z = blend * z + (1.0 - blend) * w
        return z

    def run_lm(p, u, w, stage, secs, schedule, mu=1e-3):
        solver = LM(p, u, w, mu=mu)
        zero = clock()
        nextlog = zero
        for end, beta, eps, cg in schedule:
            solver.beta, solver.eps, solver.cg = beta, eps, cg
            solver.ready = False
            while clock() - zero < secs * end:
                try:
                    solver.step()
                except RuntimeError as exc:
                    log("lm_recover", stage=stage, err=str(exc), mu=solver.mu)
                    solver.mu = min(max(solver.mu * 10.0, 1e-2), 10.0)
                    solver.ready = False
                    if solver.mu >= 10.0:
                        break
                    continue
                now = clock()
                if now >= nextlog:
                    log("lm", stage=stage, elapsed=round(now - zero, 1), fit=solver.err, mu=solver.mu)
                    nextlog = now + 25
            p.snap(*solver.state(), stage, elapsed=round(clock() - zero, 1), beta=beta)
        res = solver.state()
        del solver
        flush()
        return res

    r, b, c = map(int, name.split("_"))
    start()
    try:
        p = Problem()
        begin = clock()
        def left(frac):
            return max(5.0, budget_s * frac - (clock() - begin))

        # PHASE 1: Continuous #105 DirectContinuation + Global LM
        cdir = out_dir / "continuous"
        seed_npz = cdir / f"{name}.npz"
        high_npz = cdir / f"{name}_high.npz"
        if not (seed_npz.is_file() or high_npz.is_file()):
            if mode == "cold":
                u, w = initialize(p, r, b, c + 4, seed=seed)
                flush()
                u, w = run_cont(p, u, w, left(0.18), f"{name}_pos", cone=True, limit=9000)
                u, w = run_cont(p, u, w, left(0.32), f"{name}_over", beta=6e-6, eps=1e-4)
                w = run_shrink(p, u, w, c, rounds=10)
                p.snap(u, w, f"{name}_trunc")
                u, w = run_cont(p, u, w, left(0.54), f"{name}_rec", beta=4e-6, eps=1e-4)
                p.snap(u, w, f"{name}_rec")
                u, w = run_lm(p, u, w, f"{name}_lm1", left(0.76), [(0.35, 3e-6, 1.8e-4, 96), (1.0, 1e-6, 1e-4, 152)], mu=1e-3)
                u, w = run_cont(p, u, w, left(0.89), f"{name}_signed", beta=1e-6, eps=7e-5)
                p.snap(u, w, f"{name}_signed")
                u, w = run_lm(p, u, w, f"{name}_polish", left(1.0), [(1.0, 5e-7, 6e-5, 196)], mu=2e-4)
            elif mode == "shrink15":
                with np.load(ROOT / "checkpoints" / "15_95_29.npz", allow_pickle=False) as z:
                    u, w = z["U"].astype(float), z["W"].astype(float)
                w = run_shrink(p, u, w, c, rounds=10)
                p.snap(u, w, f"{name}_trunc")
                u, w = run_cont(p, u, w, left(0.42), f"{name}_rec", beta=3e-6, eps=1e-4)
                p.snap(u, w, f"{name}_rec")
                u, w = run_lm(p, u, w, f"{name}_lm1", left(0.70), [(1.0, 1e-6, 1e-4, 160)], mu=3e-4)
                u, w = run_cont(p, u, w, left(0.86), f"{name}_signed", beta=5e-7, eps=7e-5)
                p.snap(u, w, f"{name}_signed")
                u, w = run_lm(p, u, w, f"{name}_polish", left(1.0), [(1.0, 4e-7, 6e-5, 200)], mu=1e-4)
            elif mode == "warm15":
                with np.load(ROOT / "checkpoints" / "15_95_29.npz", allow_pickle=False) as z:
                    u, w = z["U"].astype(float), z["W"].astype(float)
                u, w = run_cont(p, u, w, left(0.35), f"{name}_long", beta=1e-6, eps=8e-5)
                p.snap(u, w, f"{name}_long")
                u, w = run_lm(p, u, w, f"{name}_lm1", left(0.68), [(1.0, 8e-7, 7e-5, 196)], mu=2e-4)
                u, w = run_cont(p, u, w, left(0.85), f"{name}_margin", beta=4e-7, eps=6e-5)
                p.snap(u, w, f"{name}_margin")
                u, w = run_lm(p, u, w, f"{name}_polish", left(1.0), [(1.0, 4e-7, 5e-5, 200)], mu=1e-4)

        chosen_cont = seed_npz if seed_npz.is_file() else high_npz
        with np.load(chosen_cont, allow_pickle=False) as z:
            u_c, w_c = z["U"].astype(float), z["W"].astype(float)
            o_c = z["H2_I"].astype(float) if "H2_I" in z else None
        e_cont = p.error(gpu(u_c), gpu(w_c))
        print(f"[{name}] Continuous done: e_c={e_cont:.4f} mHa from {chosen_cont.name}", flush=True)

        summary_rec = {"shape": name, "mode": mode, "e_c_mHa": float(e_cont)}
        if e_cont > 15.2:
            print(f"[{name}] Skipping 7-bit lock (e_c={e_cont:.4f} > 15.2 mHa)", flush=True)
            (out_dir / "result.json").write_text(json.dumps(summary_rec, indent=2), encoding="utf-8")
            return

        # PHASE 2: v9_lock (adaptive guide * sin^2(64*theta) + StageLM)
        if o_c is None:
            p.chem.prev = None
            w_c, o_c, _ = p.chem.correct(u_c, w_c)
        t_file = out_dir / "tree.npy"
        if t_file.is_file():
            ed = validate(np.load(t_file))
        else:
            ed = select(u_c, w_c, o_c, p, f"{name}_04b")
            np.save(t_file, ed)

        job = Lock(p, ed, u_c, w_c, beta=1.5e-6)
        counts = np.rint(np.geomspace(15, job.nu, stages)).astype(int)
        for i in range(1, len(counts)):
            counts[i] = max(counts[i - 1] + 1, counts[i])
        counts[-1] = job.nu

        t_lock = time.time()
        for j in range(1, stages + 1):
            target = int(counts[j - 1])
            job.lock(target, j)
            budget = steps if target < job.nu * 0.12 else int(0.85 * steps)
            job.solve(budget if j < stages else 480)
            if j in (1, stages // 6, stages // 3, stages // 2, 2 * stages // 3, 4 * stages // 5, 9 * stages // 10, stages - 1):
                job.polish(4, 72)
            if j % 20 == 0 or j in (1, stages):
                rec = job.measure()
                print(
                    f"[{name}] v9_lock {j:3d}/{stages} locked={target}/{job.nu} "
                    f"e2={rec['e2']:.4f} lam={rec['lambda_eff']:.5f} dt={time.time()-t_lock:.0f}s",
                    flush=True,
                )
                log("v9_lock_04b", shape=name, stage=j, locked=target, total=job.nu, **rec)

        th, w_fin = job.state()
        words_raw = np.rint(th / STEP).astype(int) % 128
        v_raw = decode(words_raw, ed, 7).reshape(-1, 76)
        vv = v_raw.copy()
        w_can = np.empty((len(vv), 75), dtype=int)
        for kk in reversed(range(75)):
            pa, ch = int(ed[kk, 0]), int(ed[kk, 1])
            aa, bb = vv[:, pa], vv[:, ch]
            ln = np.hypot(aa, bb)
            sgn = np.where((aa < 0.0) | ((aa == 0.0) & (bb > 0.0)), -1.0, 1.0)
            ang = np.arctan2(sgn * bb, np.abs(aa))
            q_k = np.rint(ang / STEP).astype(int)
            is_p32 = (q_k == 32)
            if np.any(is_p32):
                q_k = np.where(is_p32, -32, q_k)
                sgn = np.where(is_p32, -sgn, sgn)
            w_can[:, kk] = q_k % 128
            vv[:, pa] = ln * sgn
        words = w_can.astype(int)
        v = decode(words, ed, 7).reshape(w_fin.shape[0], w_fin.shape[1], 76)

        p.chem.prev = None
        g, offset, _ = p.chem.correct(v, w_fin)
        g, offset, _ = polish(v, g, offset, n=120)
        base, g0 = context()
        car = np.zeros((76 + int(np.prod(g.shape[:2])), 5), dtype=int)
        levels = plan(0, levels=[])
        Y = factors(v, g)
        H = hprime(Y, offset, base)
        one, offset, info = solve_one(
            H, ed, car[:76], levels, g, offset, Y, g0,
            bits=7, seed=401, rounds=210, limit=46.99998
        )
        code = np.vstack((one, words)).astype("uint8")
        info["e2_mHa"] = p.error(gpu(v), gpu(g))

        cand = out_dir / "candidate.npz"
        write_state(
            cand, U=v, W=g, H2_I=offset + g.sum(1),
            tree_edges=ed, angle_words=code, brot=7, **p.chem.fixed
        )
        info.update(path=str(cand), sha256=sha(cand), shape=name)
        save(out_dir / "base_metrics.json", info)
        summary_rec["base"] = {k: info[k] for k in ("e1_mHa", "e2_mHa", "E_gap", "Lambda", "lambda_eff") if k in info}
        print(f"[{name}] BASE 7-BIT: e1={info['e1_mHa']:.4f} e2={info['e2_mHa']:.4f} lam={info['lambda_eff']:.5f}", flush=True)

        # PHASE 3: NON-COLLIDING #134 Follower Ladder (only if base passes or is near-pass!)
        raw_targets = [cand]
        summary_rec["followers"] = {}
        if info["e2_mHa"] <= 20.15:
            ladders = [
                ("even2_l12", {12: (16, 12), 14: (16, 12)}),
                ("even3_l12", {10: (16, 12), 12: (16, 12), 14: (16, 12)}),
                ("champ134_7f", {4: (20, 15), 5: (20, 15), 7: (20, 15), 8: (20, 15), 10: (16, 12), 12: (16, 12), 14: (16, 12)}),
                ("champ134_9f", {4: (20, 15), 5: (20, 15), 7: (20, 15), 8: (16, 12), 10: (16, 12), 12: (16, 12), 14: (16, 12), 2: (20, 15), 3: (20, 15)}),
                ("pure8_l15", {4: (20, 15), 5: (20, 15), 7: (20, 15), 8: (20, 15), 10: (20, 15), 11: (20, 15), 13: (20, 15), 14: (20, 15)}),
            ]
            for tag_f, lay in ladders:
                try:
                    best_p, bm = relax_noncolliding(p, cand, out_dir / tag_f, lay, cycles=3)
                    raw_targets.append(best_p)
                    summary_rec["followers"][tag_f] = bm
                    print(f"[{name}] {tag_f}: e1={bm['e1_mHa']:.4f} e2={bm['e2_mHa']:.4f} lam={bm['lambda_eff']:.5f}", flush=True)
                except Exception as exc:
                    print(f"[{name}] {tag_f} failed: {exc!r}", flush=True)

        raw_run(raw_targets)
        (out_dir / "result.json").write_text(json.dumps(summary_rec, indent=2), encoding="utf-8")
        flush()
        print(f"[{name}] ALL DONE!", flush=True)
    finally:
        finish()


def launch_one(task, out_root: Path, backup_root: Path | None, summary: dict):
    name, mode, budget_s, seed, stages, steps = task
    work_dir = out_root / name
    work_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
        TITAN_TF32="1",
        TITAN_OUTPUT=str(work_dir),
    )
    cmd = [
        sys.executable, "-B", "-u", str(Path(__file__).resolve()),
        "--worker", name, "--mode", mode, "--budget", str(budget_s),
        "--seed", str(seed), "--stages", str(stages), "--steps", str(steps), "--out", str(work_dir),
    ]
    print(f"[START] {name} ({mode}, cont={budget_s}s, v9={stages}x{steps})", flush=True)
    t0 = time.time()
    with (work_dir / "worker.log").open("a", encoding="utf-8") as lf:
        rc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=lf, stderr=subprocess.STDOUT).returncode
    dt = round(time.time() - t0, 1)
    rec = {"shape": name, "mode": mode, "rc": rc, "elapsed_s": dt}
    rj = work_dir / "result.json"
    if rj.is_file():
        rec.update(json.loads(rj.read_text(encoding="utf-8")))
    print(f"[DONE]  {name:9s} rc={rc} dt={dt:5.1f}s | e_c={rec.get('e_c_mHa')} | base={rec.get('base')}", flush=True)
    with LOCK:
        summary["tasks"][name] = rec
        summary["updated_utc"] = time.ctime()
        (out_root / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        if backup_root is not None:
            sync_dir(work_dir, backup_root / name)
            shutil.copyfile(out_root / "summary.json", backup_root / "summary.json")
    return rec


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--backup", type=Path, default=None)
    cli.add_argument("--workers", type=int, default=3)
    cli.add_argument("--worker", type=str, default=None)
    cli.add_argument("--mode", type=str, default="cold")
    cli.add_argument("--budget", type=int, default=600)
    cli.add_argument("--seed", type=int, default=401)
    cli.add_argument("--stages", type=int, default=260)
    cli.add_argument("--steps", type=int, default=170)
    cli.add_argument("--out", type=Path, default=None)
    args, _ = cli.parse_known_args()

    if args.worker is not None:
        run_worker(args.worker, args.mode, args.budget, args.seed, args.stages, args.steps, args.out)
        return

    drive_root = Path("/content/drive/MyDrive/vqcc_chem_colab_v9_sub200m")
    backup_base = args.backup if args.backup is not None else (drive_root / "checkpoints" / "7bbe6381f300" if drive_root.exists() else None)
    out_root = ROOT / "runs" / "V10_job04b_b95_b111_sota_killer"
    out_root.mkdir(parents=True, exist_ok=True)
    backup_root = (backup_base / "V10_job04b_b95_b111_sota_killer") if backup_base is not None else None
    if backup_root is not None:
        backup_root.mkdir(parents=True, exist_ok=True)

    stop_sync = threading.Event()
    def sync_loop():
        while not stop_sync.wait(300):
            sync_dir(out_root, backup_root)
    syncer = threading.Thread(target=sync_loop, daemon=True)
    syncer.start()

    summary = {"job": "job_04b_v10_a100_b95_b111_sub1473_sota_killer", "workers": args.workers, "tasks": {}}
    print(f"Launching V10 job_04b B=95/B=111/B=63 A<=1462 SOTA-Killer: {[t[0] for t in TASKS]}, workers={args.workers}", flush=True)
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(launch_one, task, out_root, backup_root, summary) for task in TASKS]
            for fut in concurrent.futures.as_completed(futs):
                fut.result()
    finally:
        stop_sync.set()
        syncer.join(timeout=30)
        sync_dir(out_root, backup_root)
    print("=== V10 job_04b COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
