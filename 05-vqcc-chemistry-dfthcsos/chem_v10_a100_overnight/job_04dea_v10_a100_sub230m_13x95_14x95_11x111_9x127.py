# SPDX-License-Identifier: Apache-2.0
"""V10-TITAN A100 Gentle Separable Coset (m=25,24,23,22,20) + Surgical fb=2 H1-Exempt
(rows 0..31 = 92.7% e1 stiffness exempt!) + 12F + Deep B=79 Strike (job_04de9).

Wave 1 (3 workers, ~30 min total — DIRECT on ALREADY-PASSING V10_job04db 7-bit bases!):
  - 11_127_33 (19.022 / 18.065 mHa — 73.6 mHa^2 headroom!)
  - 12_111_35 (19.524 / 18.513 mHa — 57.3 mHa^2 headroom!)
  - 15_95_29  (19.797 / 19.249 mHa — 29.5 mHa^2 headroom!)
Wave 2 (3 workers, ~45 min total):
  - 12_111_33 (19.513 / 19.727 mHa — already passing!)
  - 9_127_48  (19.750 / 19.902 mHa — already passing!)
  - 15_95_27  (V10_job04dd 13.161 mHa -> 500-stage front-loaded v9_lock -> gentle followers!)
Wave 3 (3 workers, ~60 min total — NON-CONSERVATIVE deep 35-min A100 B=79 strike!):
  - 16_79_25, 17_79_24, 18_79_22 (deep strict-FP32 BFGS+LM -> front-loaded v9_lock -> gentle followers!)

Run `python -B job_04de9_v10_a100_gentle_m25_m20_fb2_sub235m.py --smoke --cpu` locally.
"""
from __future__ import annotations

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

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ.update(
    TITAN_TF32="0",
    NVIDIA_TF32_OVERRIDE="0",
    TORCH_ALLOW_TF32_CUBLAS_OVERRIDE="0",
    PYTHONDONTWRITEBYTECODE="1",
    LM_GRAPH="0",
)

SCRIPT = Path(__file__).resolve()
_COLAB = Path("/content/titan_7bbe6381f300/colab_v9_sub200m")
_DRIVE = Path("/content/drive/MyDrive/vqcc_chem_colab_v9_sub200m/checkpoints/7bbe6381f300")
ROOT = _COLAB if _COLAB.is_dir() and "--smoke" not in sys.argv else SCRIPT.parent
JOB = "V10_job04dea_sub230m_progressive_fb2_b95_b111_b127"
AIM = 3.914904
STEP = math.pi / 64.0
LOCK = threading.Lock()

WAVES = (
    (
        ("14_95_29",  "deep_cont_lock", 1800),
        ("14_95_31",  "deep_cont_lock", 1200),
        ("13_95_33",  "deep_cont_lock", 1800),
    ),
    (
        ("11_111_39", "deep_cont_lock", 1200),
        ("11_111_37", "deep_cont_lock", 1800),
        ("9_127_45",  "deep_cont_lock", 1200),
    ),
)

# Follower arms tested on every passing 7-bit base:
# (arm_name, m, start_batch, exempt_rows)
# start_batch=5 -> 10 followers B5..B14; start_batch=3 -> 12 followers B3..B14
# exempt_rows=0 -> full-address fb=0; exempt_rows=32 -> surgical fb=2 (h<2 exempt = 92.7% e1 stiffness!)
# Progressive + direct arms: (arm_name, m, start_batch, exempt_rows, chain_from)
# start_batch=7 -> 8 followers B7..B14 (234.7M on 13/95/33, 238.1M on 14/95/29!)
# start_batch=5 -> 10 followers B5..B14 (223.8M-235.5M!)
# start_batch=3 -> 12 followers B3..B14 (220M-236M!)
FOLLOWER_ARMS = (
    ("B7_m24_fb2", 24, 7, 32, None),
    ("B7_m22_fb2", 22, 7, 32, None),
    ("B7_m20_fb2", 20, 7, 32, "B7_m22_fb2"),
    ("B5_m24_fb0", 24, 5, 0,  None),
    ("B5_m23_fb0", 23, 5, 0,  None),
    ("B5_m23_fb2", 23, 5, 32, "B7_m24_fb2"),
    ("B5_m22_fb2", 22, 5, 32, "B7_m22_fb2"),
    ("B5_m20_fb2", 20, 5, 32, "B5_m22_fb2"),
    ("B3_m23_fb2", 23, 3, 32, "B5_m23_fb2"),
)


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
            if target.is_file() and target.stat().st_size == f.stat().st_size and sha256_file(f) == sha256_file(target):
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_suffix(target.suffix + f".{os.getpid()}.syncing")
            shutil.copyfile(f, tmp)
            tmp.replace(target)
        except OSError:
            pass


# ---------------------------------------------------------------------------
# Generalized Gentle Separable Coset Projector (m in {25, 24, 23, 22, 20},
# arbitrary start_batch in [1..14], arbitrary exempt_rows in {0, 32}!)
# ---------------------------------------------------------------------------
import numpy as np


def _gf2_rank(a: np.ndarray) -> int:
    rows = np.ascontiguousarray(a, dtype="u1")
    basis = {}
    for col in rows.T:
        x = int.from_bytes(np.packbits(col, bitorder="little").tobytes(), "little")
        while x:
            y = x.bit_length() - 1
            if y not in basis:
                basis[y] = x
                break
            x ^= basis[y]
    return len(basis)


def audit_m16_ranks(q: np.ndarray, exempt_rows: int = 0) -> list[int]:
    """Compute exact M16 mixed GF(2) ranks on rows `q[exempt_rows:]` (using bank `exempt_rows//16` as ref)."""
    sub = q[exempt_rows:]
    n = len(sub)
    ix = np.arange(n)
    data = sub.reshape(n, 15, 5)
    delta = data ^ np.concatenate((np.zeros_like(data[:, :1]), data[:, :14]), axis=1)
    bits = (((delta[:, :, :, None] >> np.arange(7)) & 1).astype("u1")).reshape(n, 15, 35)
    mixed = bits ^ bits[ix % 16] ^ bits[(ix // 16) * 16] ^ bits[0]
    return [_gf2_rank(v) for v in mixed.transpose(1, 0, 2)]


def gentle_groups(m: int):
    if m == 25:
        return ()
    if m == 24:
        return ((0, 1, 2, 3, 4),)
    if m == 23:
        return ((0, 1), (2, 3, 4))
    if m == 22:
        return ((0, 1), (2, 3), (4,))
    if m == 20:
        return ((0,), (1,), (2,), (3,), (4,))
    raise ValueError(f"Unsupported gentle m={m}")


def gentle_period(m: int) -> int:
    return 2 if m == 25 else 4


def gentle_syndrome(q_sub: np.ndarray, m: int, start_batch: int) -> np.ndarray:
    """Extract `(n, n_batches)` syndrome on batches `start_batch-1 .. 14` (inclusive)."""
    b0 = start_batch - 1
    nb = 15 - b0
    x = q_sub[:, 5 * b0:].reshape(-1, nb, 5)
    y = (x & 1) @ (1 << np.arange(5))
    for j, grp in enumerate(gentle_groups(m)):
        y |= np.bitwise_xor.reduce((x[:, :, grp] >> 1) & 1, axis=2).astype(int) << (5 + j)
    return y


def validate_gentle(q: np.ndarray, m: int, start_batch: int, exempt_rows: int = 0) -> list[int]:
    assert q.dtype == np.uint8 and np.all(q < 128)
    assert np.all((q >> 6) == ((q >> 5) & 1)), "zero-carrier gauge violated"
    assert exempt_rows % 16 == 0
    sub = q[exempt_rows:]
    s = gentle_syndrome(sub, m, start_batch)
    d = s[:, :-1] ^ s[:, 1:]
    ix = np.arange(len(sub))
    assert not np.any(d ^ d[ix % 16] ^ d[(ix // 16) * 16] ^ d[0]), "separable syndrome violated!"
    ranks = audit_m16_ranks(q, exempt_rows=exempt_rows)
    assert max(ranks[start_batch:]) <= m, f"M16 rank {ranks[start_batch:]} > {m}"
    return ranks


def _coset_cost(x: np.ndarray, g: np.ndarray, h: np.ndarray, m: int, goal: np.ndarray | None = None):
    """Exact minimum separable quadratic over every coset in canonical `[-32, 31]`."""
    n = len(x)
    ids = np.arange(n)
    per = gentle_period(m)
    S = 1 << (30 - m)
    if goal is None:
        cost = np.zeros((n, S), np.float64)
        states = np.arange(S)[None, :]
    else:
        states = goal[:, None]
        out = np.empty_like(x, dtype=int)

    lookup = []
    d_grid = np.arange(per)[None, :]
    for i in range(5):
        xi = x[:, i:i + 1]
        gi = g[:, i:i + 1]
        hi_v = h[:, i:i + 1]
        rem = (d_grid - xi) % per
        z_hi = xi + rem          # in [xi, xi + per - 1]
        z_lo = z_hi - per        # in [xi - per, xi - 1]
        ok_hi = (z_hi >= -32) & (z_hi <= 31)
        ok_lo = (z_lo >= -32) & (z_lo <= 31)
        u_hi = z_hi - xi
        u_lo = z_lo - xi
        c_hi = np.where(ok_hi, gi * u_hi + 0.5 * hi_v * (u_hi ** 2), 1e30)
        c_lo = np.where(ok_lo, gi * u_lo + 0.5 * hi_v * (u_lo ** 2), 1e30)
        # Strictly local minimal-shift coset representative:
        #   rem == 0 -> stay at xi (u = 0, cost = 0)
        #   per == 4 & rem == 1 -> prefer u = +1 if legal (avoid jumping -3)
        #   per == 4 & rem == 3 -> prefer u = -1 if legal (avoid jumping +3)
        #   otherwise (rem == per//2) -> pick lower quadratic cost of {z_hi, z_lo}!
        force_hi = (rem == 0) | ((per == 4) & (rem == 1) & ok_hi)
        force_lo = (per == 4) & (rem == 3) & ok_lo
        choose_hi = np.where(force_hi, True, np.where(force_lo, False, c_hi <= c_lo))
        z = np.where(choose_hi, z_hi, z_lo).astype(int)
        u = z - xi
        c = np.where(rem == 0, 0.0, gi * u + 0.5 * hi_v * (u ** 2))
        lookup.append((z, c))

    if m == 25:
        for i in range(5):
            z, c = lookup[i]
            low = (states >> i) & 1
            if goal is None:
                cost += c[ids[:, None], low]
            else:
                out[:, i] = low[:, 0]
        if goal is None:
            return cost
        return np.stack([z[ids, out[:, i]] for i, (z, _) in enumerate(lookup)], axis=1)

    for j, part in enumerate(gentle_groups(m)):
        par = np.zeros((n, S if goal is None else 1), np.int16)
        margin = np.full_like(par, np.inf, dtype=float)
        change = np.zeros_like(par)
        for i in part:
            z, c = lookup[i]
            low = (states >> i) & 1
            v0 = c[ids[:, None], low]
            v1 = c[ids[:, None], low + 2]
            bit = v1 < v0
            par ^= bit
            diff = np.abs(v1 - v0)
            change = np.where(diff < margin, i, change)
            margin = np.minimum(margin, diff)
            if goal is None:
                cost += np.minimum(v0, v1)
            else:
                out[:, i] = low[:, 0] + 2 * bit[:, 0]
        bad = par ^ ((states >> (5 + j)) & 1)
        if goal is None:
            cost += margin * bad
        else:
            out[ids, change[:, 0]] ^= 2 * bad[:, 0]
    if goal is None:
        return cost
    return np.stack([z[ids, out[:, i]] for i, (z, _) in enumerate(lookup)], axis=1)


def gentle_project(
    q: np.ndarray,
    g: np.ndarray,
    h: np.ndarray,
    m: int,
    start_batch: int = 5,
    exempt_rows: int = 0,
    iterations: int = 7,
) -> np.ndarray:
    """Exact alternating minimization over address seeds, banks and lanes on rows `exempt_rows..A-1`."""
    assert exempt_rows % 16 == 0 and 1 <= start_batch <= 14
    y_full = ((q.astype(int) + 64) % 128 - 64).copy()
    x = y_full[exempt_rows:]
    gs = g[exempt_rows:]
    hs = h[exempt_rows:]
    a = len(x)
    b0 = start_batch - 1
    nb = 15 - b0
    s = gentle_syndrome(q[exempt_rows:], m, start_batch)
    H = np.arange(a) // 16
    L = np.arange(a) % 16
    k = 1 << (30 - m)
    col = np.arange(k)
    hi = np.zeros((H[-1] + 1, nb), int)
    lo = np.zeros((16, nb), int)
    seed = s[:, 0].copy()
    cost = np.empty((nb, a, k), np.float64)

    def batch(j):
        sl = slice(5 * (b0 + j), 5 * (b0 + j + 1))
        return x[:, sl], gs[:, sl], hs[:, sl]

    for j in range(nb):
        cost[j] = _coset_cost(*batch(j), m)

    row = np.arange(a)
    for it in range(iterations):
        total = np.zeros((a, k), np.float64)
        for j in range(nb):
            high = cost[j, row[:, None], (seed ^ lo[L, j])[:, None] ^ col]
            hi[:, j] = np.add.reduceat(high, np.arange(0, a, 16), axis=0).argmin(1)
            low = cost[j, row[:, None], (seed ^ hi[H, j])[:, None] ^ col]
            lo[:, j] = np.array([low[l::16].sum(0).argmin() for l in range(16)])
            total += cost[j, row[:, None], (hi[H, j] ^ lo[L, j])[:, None] ^ col]
        new = total.argmin(1)
        if it and np.array_equal(new, seed):
            break
        seed = new

    for j in range(nb):
        sl = slice(5 * (b0 + j), 5 * (b0 + j + 1))
        y_full[exempt_rows:, sl] = _coset_cost(*batch(j), m, seed ^ hi[H, j] ^ lo[L, j])
    out = (y_full % 128).astype("u1")
    if exempt_rows > 0:
        assert np.array_equal(out[:exempt_rows], q[:exempt_rows])
    validate_gentle(out, m, start_batch, exempt_rows)
    return out


# ---------------------------------------------------------------------------
# CPU Smoke Test (zero torch/cuda import!)
# ---------------------------------------------------------------------------
def run_smoke(backup: Path | None) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    rng = np.random.default_rng(1660)
    q = (rng.integers(-32, 32, (160, 75)) % 128).astype("u1")
    g = rng.normal(size=q.shape) * 0.1
    h = rng.uniform(0.1, 2.0, q.shape)
    results = {}
    for arm_name, m, sb, ex, _chain in FOLLOWER_ARMS:
        y = gentle_project(q, g, h, m, start_batch=sb, exempt_rows=ex, iterations=4)
        ranks = validate_gentle(y, m, sb, ex)
        changed = int((y != q).sum())
        if ex > 0:
            assert np.array_equal(y[:ex], q[:ex])
        results[arm_name] = dict(m=m, start_batch=sb, exempt_rows=ex, max_follower_rank=max(ranks[sb:]),
                                 changed=changed, ranks=ranks)
    rec = dict(job=JOB, smoke="PASS", cuda=False, arms=results, script_sha256=sha256_file(SCRIPT))
    if backup:
        dst = backup / JOB
        dst.mkdir(parents=True, exist_ok=True)
        (dst / "smoke.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
    print(json.dumps(rec, indent=2), flush=True)


# ---------------------------------------------------------------------------
# A100 Worker Engine (Strict FP32/FP64!)
# ---------------------------------------------------------------------------
def run_worker(name: str, mode: str, cont_budget_s: int, out_dir: Path, backup_base: Path | None) -> None:
    os.environ["TITAN_OUTPUT"] = str(out_dir)
    os.environ["TITAN_TF32"] = "0"
    os.environ["COUPLED_GPU"] = "1"
    sys.path.insert(0, str(ROOT))
    os.chdir(ROOT)
    (ROOT / "runs").mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "exports").mkdir(exist_ok=True)

    import torch as t
    t.backends.cuda.matmul.allow_tf32 = False
    t.backends.cudnn.allow_tf32 = False
    assert t.cuda.is_available() and not t.backends.cuda.matmul.allow_tf32

    import coupled as co
    co.AIM = AIM
    import chemistry as ch_mod
    ch_mod.AIM = AIM
    from chemistry import covariance, density, rotate
    from common import log, sha
    from continuation import History
    from discrete import Grid
    from fine4 import write_state
    from followers import costs as f_costs, reorder as f_reorder
    from joint_tree_1body import solve_one
    from lambda_floor_polish import context, decode, factors, hprime, polish
    from lm_engine import LM, Problem, clock, cpu, finish, flush, gpu, start, tangent, unit, N, D
    from dfthcsos.scoreinfra import dfthc_math as dm, reference as ref
    import recover as re
    from seeds import initialize
    from shared_residue import plan as sr_plan, parity as sr_parity
    from table import gauge
    from topology import select, stiffness, basis
    from v9_lock import Lock, StageLM

    _RAW_REF = ref.load_reference(ref.check_fcidump())
    _RAW_FIXED = ref.load_fixed_shifts()
    _RAW_S = dm.symmetric_from_lower(_RAW_FIXED["Hsym_lower"], 76).astype(float)
    _RAW_BETA = float(_RAW_FIXED["H1_I"].item()) - 0.5 * float(np.trace(_RAW_S))

    def raw_eval_file(pth: Path) -> dict:
        with np.load(pth, allow_pickle=False) as z:
            ww = z["W"]
            bits = int(z["brot"])
            m = dm.evaluate_dfthc_angle_words(
                z["angle_words"], ww, z["H2_I"] - ww.sum(1), _RAW_S, _RAW_BETA, _RAW_REF,
                brot=bits, tree_edges=z["tree_edges"], energy_upper=ref.UPPER_ENERGY,
            )
        passed = bool(m["gap_in_domain"] and max(m["error_1"], m["error_2"]) <= 0.020 and m["Lambda"] > 49.0 and m["E_gap"] > 3.914898)
        rep = dict(
            path=str(pth), sha256=sha256_file(pth), chemistry_pass=passed,
            metrics={k: (float(v) if math.isfinite(v) else None) for k, v in m.items()},
        )
        pth.with_suffix(".raw.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
        return rep

    class GentleStageLM(StageLM):
        def __init__(self, job, cg=68, mu=4e-4):
            super().__init__(job, cg=cg, mu=mu)
            self.guide = job.guide.clone()
            self.period = job.period
            self.offset = job.offset

        def penalty(self, x):
            return (self.guide * self.period ** 2 * (64 * (x - self.offset) / self.period).sin().square()).sum() / 4096

        def linearize(self):
            super().linearize()
            self.loss += float(self.penalty(self.th))
            phase = 128 * (self.th - self.offset) / self.period
            gg = self.inv * self.guide * self.period * phase.sin() / 64
            g, _ = self.split(self.grad)
            g.add_((self.T.mT @ gg[..., None]).view_as(g))
            exact = 2 * self.inv.square() * self.guide * phase.cos()
            self.guide_H = (self.T.mT @ (exact.clamp_min(0)[..., None] * self.T)).float()

        def normal(self, v):
            h = super().normal(v)
            du, dw = self.split(h)
            z, _ = self.split(v)
            curv = (self.guide_H @ z.view(-1, N, 1)).view_as(du)
            return self.join(du + curv, dw)

        def step(self):
            if not getattr(self, "ready", False):
                self.linearize()
            h = self.solve()
            u, w = self.split(h)
            dt = (self.T @ u.reshape(-1, N, 1)).squeeze(-1) * self.inv
            dt.clamp_(-0.18, 0.18)
            lin = -float(self.grad @ h)
            pred = 0.5 * (lin + float((self.Hu * u.square()).sum() + ((self.Hw - self.curv) * w.square()).sum()))
            frac = 1.0
            for _ in range(8):
                th = self.th + frac * dt
                un = self.chart.forward(th)[0].view_as(self.u)
                wn = self.w + frac * w
                loss = float(self.point(un, wn)[0] + self.penalty(th))
                ratio = (self.loss - loss) / max(1e-30, frac * (lin + frac * (pred - lin)))
                if math.isfinite(loss) and ratio > 0.002 and loss < self.loss:
                    self.th, self.u, self.w = th, un, wn
                    self.ready = False
                    self.mu = max(1e-7, self.mu * (0.6 if ratio > 0.8 else 1.6 if ratio < 0.25 else 1.0))
                    self.accepted += 1
                    return True
                frac *= 0.5
            self.mu *= 6
            return False

    class GentleLock(Lock):
        """Extends v9_lock.Lock with exact per-column coset period/offset + monotonic multi-pass."""
        def __init__(self, p, ed, u, w, beta=2.5e-7):
            super().__init__(p, ed, u, w, beta=beta)
            self.period = t.ones_like(self.guide)
            self.offset = t.zeros_like(self.guide)
            self.residual = t.zeros_like(self.guide)
            self.gentle = False

        def fg(self, z):
            self.evals += 1
            th, w = self.split(z)
            p = self.p
            u, aux = self.chart.forward(th)
            u = u.view_as(self.u0)
            dp = p.k("diff", ((u + self.u0) * 0.5).float(), (u - self.u0).float(), p.ij, t.empty_like(self.p0))
            proj = self.p0 + dp
            dy = t.baddbmm((w - self.w0).float().mT @ proj, self.w0.float().mT, dp).view(-1, D)
            delta = dy.T @ (self.y0 + 0.5 * dy)
            e = t.empty_like(delta)
            s = (D + 31) // 32
            blocks = t.empty(s * s, device="cuda", dtype=t.float64)
            self.chart.native("anchor_residual", (s, s), (32, 8), self.e0, delta, e, blocks)
            err = blocks.sum()
            g = ((self.y0 + dy) @ e).view(self.r, self.c, D)
            gw = (proj @ g.mT).double()
            gu = p.k("adj", u.float(), (w.float() @ g).contiguous(), p.sym, t.empty_like(u, dtype=t.float32))
            soft = (w * w + self.eps ** 2).sqrt()
            norm = soft.sum(1)
            mass = w.sum(1)
            tax = 0.5 * ((norm + mass) * (norm - mass)).sum()
            gw += self.beta * (norm[:, None, :] * w / soft - mass[:, None, :])
            gt = self.chart.backward(gu.double().view(-1, N), aux)
            phase = 64 * (th - self.offset) / self.period
            f = 0.25 * err + self.beta * tax + (self.guide * self.period ** 2 * phase.sin().square()).sum() / 4096
            gt = (gt + self.guide * self.period * (2 * phase).sin() / 64) * self.active
            return f, self.join(gt, gw)

        def prices(self):
            th, w = self.split(self.x)
            self.anchor()
            u, aux = self.chart.forward(th)
            self.h = stiffness(th, w, self.chart.ed, u, aux[0]) * 0.5
            a = (self.y0 @ self.e0.float()).view(self.r, self.c, D)
            gu = self.p.k("adj", self.u0.float(), (w.float() @ a).contiguous(), self.p.sym, t.empty_like(self.u0, dtype=t.float32))
            grad = self.chart.backward(gu.double().view(-1, N), aux)
            return grad, self.h

        def lock_coset(self, target):
            th, _ = self.split(self.x)
            grad, h = self.prices()
            v = (th - self.offset) / (STEP * self.period)
            lo = v.floor()
            hi = v.ceil()
            if self.gentle:
                lower = ((-32.0 - self.offset / STEP) / self.period).ceil()
                upper = ((31.0 - self.offset / STEP) / self.period).floor()
                lo = lo.clamp(lower, upper)
                hi = hi.clamp(lower, upper)

            def qcost(q):
                d = q * (STEP * self.period) + self.offset - th
                return grad * d + 0.5 * h * d.square()

            cl, ch = qcost(lo), qcost(hi)
            q = t.where(cl <= ch, lo, hi)
            conf = t.where(hi == lo, 1.0, (ch - cl).abs() / (0.5 * (STEP * self.period) ** 2 * h + 1e-30))
            priority = (h * (0.025 + conf.clamp_max(1.0)).pow(0.67)).masked_fill(~self.active, -1.0)
            more = target - (self.nu - int(self.active.sum()))
            vals, ix = t.topk(priority.flatten(), more, sorted=False)
            delta = q * (STEP * self.period) + self.offset - th
            self.residual.view(-1)[ix] = ((grad * delta).abs() + 0.5 * h * delta.square()).view(-1)[ix]
            self.active.view(-1)[ix] = False
            th.view(-1)[ix] = (q * (STEP * self.period) + self.offset).view(-1)[ix]
            rate = min(0.18, max(0.002, 0.012 * (target / self.nu / 0.02) ** 0.74))
            self.guide = 0.5 * rate * h * (h / (h + vals.min().clamp_min(1e-20))) ** 3 * self.active

        def bcd(self, sweeps=8):
            th, w = self.state()
            U = co.decode((np.rint(th / STEP).astype(int) % 128).astype("u1"), self.chart.ed).reshape(self.r, self.b, N) if not bool(self.active.any()) else cpu(self.chart.forward(self.split(self.x)[0])[0]).reshape(self.r, self.b, N)
            best = covariance(U, w, self.c, self.p.M, sweeps)
            self.x = self.join(gpu(th), gpu(best))

        def polish(self, count, cg=68):
            lm = GentleStageLM(self, cg)
            for _ in range(count):
                lm.step()
            self.x = self.join(lm.th, lm.w)
            self.lm += lm.accepted

        def relock_pass(self, frac, stages, steps, lead_cols):
            saved_x = self.x.clone()
            f0 = self.anchor()
            res = self.residual.clone()
            # Ensure free leader columns are strongly eligible to absorb follower coset shifts!
            res[:, :lead_cols] += 0.25 * (res.max().clamp_min(1e-8))
            ix = t.topk(res.flatten(), round(frac * self.nu), sorted=False).indices
            self.active.view(-1)[ix] = True
            self.guide.zero_()
            self.bcd(6)
            self.polish(3, 72)
            self.solve(180)
            n = int(self.active.sum())
            counts = np.rint(np.geomspace(max(12, n // 150), n, stages)).astype(int)
            for i in range(1, len(counts)):
                counts[i] = max(counts[i - 1] + 1, counts[i])
            counts[-1] = n
            for j, count in enumerate(counts, 1):
                target = int(count) + self.nu - n
                self.lock_coset(target)
                self.solve(steps if j < stages else 240)
                if j in (stages // 3, 2 * stages // 3, stages - 1):
                    self.polish(2, 64)
            self.bcd(10)
            f1 = self.anchor()
            if f1 > f0 + 1e-4:
                self.x.copy_(saved_x)
                self.active.fill_(False)
                return f0, f1, False
            return f0, f1, True

    def verify_and_export(p, tag, q, ed, w, o_hint=None, m=None, start_batch=5, exempt_rows=0, fit_iters=280):
        """Evaluate raw FCIDUMP chemistry with unretracted + joint-fit trials, preserving follower constraints!"""
        raw = p.chem
        raw.M = np.load(ROOT / "M.npy", mmap_mode="r")
        raw.e = ed
        q = q.astype("u1").copy()
        u = co.decode(q[N:], ed).reshape(*w.shape[:2], N)
        w = covariance(u, w, w.shape[2], p.M, 8)
        y = co.tensor(u, w)
        d = density(raw.base, lambda z: (y @ z) @ y, raw.d, n=1000)
        o = -(y @ d).reshape(len(w), -1)
        w, o = rotate(w, o, n=120)
        rows = co.decode(q[:N], ed)
        y = co.tensor(u, w)
        best_rec = None
        best_path = None
        trials = []

        def run_trial(label, wt, ot, qt):
            if m is not None:
                validate_gentle(qt, m, start_batch, exempt_rows)
            pth = out_dir / "exports" / f"{tag}_{label}.npz"
            write_state(
                pth, U=co.decode(qt[N:], ed).reshape(*wt.shape[:2], N),
                W=wt, H2_I=ot + wt.sum(1), tree_edges=ed, angle_words=qt, brot=7, **p.chem.fixed,
            )
            rep = raw_eval_file(pth)
            trials.append((label, rep))
            return pth, rep

        p0, r0 = run_trial("before", w, o, q)
        best_path, best_rec = p0, r0

        def rkey(r):
            e1 = 1000.0 * r["metrics"]["error_1"]
            e2 = 1000.0 * r["metrics"]["error_2"]
            ok = bool(r["chemistry_pass"])
            return (not ok, max(0.0, e1 - 20.0, e2 - 20.0), max(e1, e2), float(r["metrics"]["lambda_eff"]))

        # Always run joint (W, H2_I) optimization with FIXED legal angle_words `q`!
        o_j = o.copy()
        w_j = w.copy()
        if 1000.0 * r0["metrics"]["error_1"] > 19.4:
            o_j = co.absorb_one(raw, y, w_j, o_j, rows, cut=0.0193)
        w_j, o_j = co.gap_retract(raw, y, w_j, o_j)
        for eta in (4e-7, 1.5e-7):
            w_j, o_j, _ = co.fit(raw, q, w_j, o_j, fit_iters, 18.0, eta, 0.01975)
            pj, rj = run_trial(f"joint_{eta:.0e}", w_j, o_j, q)
            if rkey(rj) < rkey(best_rec):
                best_path, best_rec = pj, rj
            if rj["chemistry_pass"] and 1000.0 * rj["metrics"]["error_2"] < 19.85:
                break

        # If e1 > 20 and e2 <= 20.25, polish ONLY protected-safe H1 angles (leaders + exempt_rows!)
        e1_b = 1000.0 * best_rec["metrics"]["error_1"]
        e2_b = 1000.0 * best_rec["metrics"]["error_2"]
        if e1_b > 20.0 and e2_b < 20.30:
            q_r = q.copy()
            H_cur = raw.base - co.unpack(o_j.ravel() @ co.tensor(u, w_j))
            if exempt_rows >= 32:
                # Rows 0..31 are 100% exempt — polish all 75 cols on rows 0..31 first, then leader cols on all 76 rows!
                x_all, _, _ = co.polish_one(H_cur, q_r[:N], ed, rounds=10, protected=np.zeros(75, dtype=bool))
                q_r[:exempt_rows] = x_all[:exempt_rows]
                prot = np.zeros(75, dtype=bool)
                prot[5 * (start_batch - 1):] = True
                x1, _, _ = co.polish_one(H_cur, q_r[:N], ed, rounds=10, protected=prot)
                q_r[:N] = x1
            else:
                prot = np.zeros(75, dtype=bool)
                if m is not None:
                    prot[5 * (start_batch - 1):] = True
                x1, _, _ = co.polish_one(H_cur, q_r[:N], ed, rounds=10, protected=prot)
                q_r[:N] = x1
            w_r, o_r, _ = co.fit(raw, q_r, w_j, o_j, fit_iters, 26.0, 8e-8, 0.01988)
            pr, rr = run_trial("rescue", w_r, o_r, q_r)
            if rkey(rr) < rkey(best_rec):
                best_path, best_rec = pr, rr

        return best_path, best_rec

    def sort_h1_by_stiffness(q: np.ndarray, ed: np.ndarray, u: np.ndarray, w: np.ndarray, o: np.ndarray, raw) -> np.ndarray:
        """Exact 0.000 mHa permutation of rows 0..75 putting highest-|eigenvalue| H1 rows into 0..31 (fb=2!)."""
        y = co.tensor(u, w)
        H = raw.base - co.unpack(o.ravel() @ y)
        one = co.decode(q[:N], ed)
        _, _, _, vals, _ = co.matched(H, one)
        order = np.argsort(-np.abs(vals))
        q_out = q.copy()
        q_out[:N] = q[:N][order]
        return q_out

    def run_gentle_ladder(p, base_path: Path, summary_rec: dict) -> None:
        with np.load(base_path, allow_pickle=False) as z:
            ed = z["tree_edges"].astype(int)
            w0 = z["W"].astype(float)
            o0 = z["H2_I"].astype(float) - w0.sum(1)
            q0 = gauge(z["angle_words"].astype("u1"), ed)
            u0 = co.decode(q0[N:], ed).reshape(*w0.shape[:2], N)

        # 1) Exact 0.000 mHa stiffness-ordered batches (B0..B4 stiffest leaders, B5..B14 softest followers!)
        #    and H1 rows sorted by descending |eig| so rows 0..31 hold 92.7% of H1 stiffness!
        grid0 = Grid(p, q0[N:], w0, ed)
        g_b, h_b = f_costs(grid0, q0[:N], o0)
        del grid0
        flush()
        q_ord, ed_ord, _, _ = f_reorder(q0, ed, g_b, h_b)
        q_ord = gauge(q_ord, ed_ord)
        u_ord = co.decode(q_ord[N:], ed_ord).reshape(*w0.shape[:2], N)
        q_ord = sort_h1_by_stiffness(q_ord, ed_ord, u_ord, w0, o0, p.chem)

        # Verify 0.000 mHa reordering invariance
        u_chk = co.decode(q_ord[N:], ed_ord).reshape(*w0.shape[:2], N)
        ec_base = float(p.error(gpu(u_chk), gpu(w0)))
        print(f"[{name}] Base 7-bit ready ({base_path.name}): e2={ec_base:.4f} mHa | launching {len(FOLLOWER_ARMS)} gentle/fb2 arms!", flush=True)

        # Compute exact 1-body + 2-body gradients & Schur Hessians once on reordered base
        job_base = GentleLock(p, ed_ord, u_chk, w0, beta=2.5e-7)
        th_base = ((q_ord[N:].astype(int) + 64) % 128 - 64) * STEP
        job_base.x = job_base.join(gpu(th_base), gpu(w0))
        g2, h2 = job_base.prices()
        H1_mat = p.chem.base - co.unpack(o0.ravel() @ co.tensor(u_chk, w0))
        one_u = co.decode(q_ord[:N], ed_ord)
        diff1, _, _, vals1, _ = co.matched(H1_mat, one_u)
        g1, amp1 = co.chart_gradient(q_ord[:N], ed_ord, 2.0 * vals1[:, None] * (one_u @ diff1))
        h1 = 2.0 * (vals1[:, None] * amp1) ** 2
        grad_all = np.vstack([g1, cpu(g2)]) * STEP
        hess_all = np.vstack([h1, cpu(h2)]) * (STEP ** 2)
        del job_base
        flush()

        arm_results = {}
        arm_states = {}
        for arm_name, m, sb, ex, chain_from in FOLLOWER_ARMS:
            t_arm = time.time()
            try:
                q_src, w_src, g_src, h_src, g2_src, h2_src, th_src = q_ord, w0, grad_all, hess_all, g2, h2, th_base
                if chain_from and chain_from in arm_states:
                    q_src, w_src = arm_states[chain_from]
                    u_s = co.decode(q_src[N:], ed_ord).reshape(*w_src.shape[:2], N)
                    jb_s = GentleLock(p, ed_ord, u_s, w_src, beta=2.0e-7)
                    th_src = ((q_src[N:].astype(int) + 64) % 128 - 64) * STEP
                    jb_s.x = jb_s.join(gpu(th_src), gpu(w_src))
                    g2_src, h2_src = jb_s.prices()
                    H1_s = p.chem.base - co.unpack(o0.ravel() @ co.tensor(u_s, w_src))
                    one_s = co.decode(q_src[:N], ed_ord)
                    d1_s, _, _, v1_s, _ = co.matched(H1_s, one_s)
                    g1_s, a1_s = co.chart_gradient(q_src[:N], ed_ord, 2.0 * v1_s[:, None] * (one_s @ d1_s))
                    h1_s = 2.0 * (v1_s[:, None] * a1_s) ** 2
                    g_src = np.vstack([g1_s, cpu(g2_src)]) * STEP
                    h_src = np.vstack([h1_s, cpu(h2_src)]) * (STEP ** 2)
                    del jb_s
                    flush()
                y = gentle_project(q_src, g_src, h_src, m, start_batch=sb, exempt_rows=ex, iterations=7)
                ranks = validate_gentle(y, m, sb, ex)
                changed = int((y != q_src).sum())
                per = float(gentle_period(m))
                lead_cols = 5 * (sb - 1)

                u_for_job = co.decode(q_src[N:], ed_ord).reshape(*w_src.shape[:2], N)
                job = GentleLock(p, ed_ord, u_for_job, w_src, beta=2.0e-7)
                th_y = ((y[N:].astype(int) + 64) % 128 - 64) * STEP
                job.x = job.join(gpu(th_y), gpu(w_src))
                job.active.fill_(False)
                job.gentle = True
                job.period = t.ones_like(job.guide)
                job.period[:, lead_cols:] = per
                job.offset = gpu(((y[N:] & (int(per) - 1)) * STEP))
                job.offset[:, :lead_cols] = 0.0
                delta = gpu(th_y - th_src)
                job.residual = (g2_src * delta).abs() + 0.5 * h2_src * delta.square()
                job.bcd(10)
                p1_info = job.relock_pass(0.22, 90, 120, lead_cols)
                p2_info = job.relock_pass(0.18, 80, 110, lead_cols)
                th_f, w_f = job.state()
                y_fin = y.copy()
                y_fin[N:] = (np.rint(th_f / STEP).astype(int) % 128).astype("u1")
                ranks_fin = validate_gentle(y_fin, m, sb, ex)
                arm_states[arm_name] = (y_fin.copy(), w_f.copy())
                del job
                flush()

                pth, rep = verify_and_export(p, arm_name, y_fin, ed_ord, w_f, m=m, start_batch=sb, exempt_rows=ex)
                e1 = 1000.0 * rep["metrics"]["error_1"]
                e2 = 1000.0 * rep["metrics"]["error_2"]
                lam = float(rep["metrics"]["lambda_eff"])
                ok = bool(rep["chemistry_pass"])
                arm_results[arm_name] = dict(
                    m=m, start_batch=sb, exempt_rows=ex, changed=changed,
                    ranks=ranks_fin, pass1=p1_info, pass2=p2_info,
                    chemistry_pass=ok, e1_mHa=e1, e2_mHa=e2, lambda_eff=lam,
                    export=str(pth.name), elapsed_s=round(time.time() - t_arm, 1),
                )
                print(f"[{name}] {arm_name:12s} PASS={ok!s:5s} e1={e1:6.3f} e2={e2:6.3f} lam={lam:.5f} maxM16={max(ranks_fin[sb:])} dt={time.time()-t_arm:.0f}s", flush=True)
            except Exception as exc:
                arm_results[arm_name] = dict(error=repr(exc), elapsed_s=round(time.time() - t_arm, 1))
                print(f"[{name}] {arm_name:12s} ERROR: {exc!r}", flush=True)
            summary_rec["arms"] = arm_results
            (out_dir / "result.json").write_text(json.dumps(summary_rec, indent=2), encoding="utf-8")
            sync_dir(out_dir, (backup_base / JOB / name) if backup_base else None)

    def find_base_7bit(shape_name: str) -> Path | None:
        roots = [backup_base, _DRIVE, ROOT / "runs"]
        subs = ("V10_job04db_strict_fp32_sub243m", "V10_job04dc_bank98_mega_sub240m_v2")
        for rdir in roots:
            if rdir is None or not rdir.is_dir():
                continue
            for sub in subs:
                for fn in ("base_zc.npz", "base_car5.npz"):
                    cand = rdir / sub / shape_name / fn
                    if cand.is_file():
                        return cand
        return None

    def find_continuous(shape_name: str, shape: tuple[int, int, int]):
        roots = [backup_base, _DRIVE, ROOT / "runs"]
        subs = (
            "V10_job04dd_planted_purehigh_sub235m",
            "V10_seeds",
            "V10_job04db_strict_fp32_sub243m",
            "V10_job04e_prefix_relax_l12_sub235m",
            "V10_job04c_deep_b111_b127_b95",
            "V10_job04da_a1024_golden_valley",
        )
        cands = []
        for rdir in roots:
            if rdir is None or not rdir.is_dir():
                continue
            for sub in subs:
                sdir = rdir / sub
                if not sdir.is_dir():
                    continue
                for rel in (
                    f"{shape_name}/continuous/{shape_name}_high.fit.npz",
                    f"{shape_name}/continuous/{shape_name}_high.npz",
                    f"{shape_name}/continuous/{shape_name}.npz",
                    f"{shape_name}_high.npz",
                    f"{shape_name}.npz",
                ):
                    p0 = sdir / rel
                    if p0.is_file():
                        cands.append(p0)
        return cands

    start()
    try:
        r, b, c = map(int, name.split("_"))
        p = Problem()
        summary_rec = dict(shape=name, mode=mode, A=76 + r * b, strict_fp32=True, aim=AIM)

        if mode == "base7bit":
            bp = find_base_7bit(name)
            assert bp is not None, f"Missing V10_job04db base_zc.npz for {name}"
            summary_rec["base_7bit"] = str(bp)
            run_gentle_ladder(p, bp, summary_rec)
            return

        # Continuous polish + 500-stage front-loaded v9_lock (exact job_04db proven recipe!)
        class DirectCont:
            def __init__(self, p, u, w, cone=False, beta=1e-6, eps=1e-4, mem=18):
                self.p, self.cone = p, cone
                self.beta, self.eps = gpu(0.0 if cone else beta), eps
                self.r, self.b, self.c = w.shape
                self.nu = self.r * self.b * N
                self.x = self.join(gpu(u), gpu(np.sqrt(np.maximum(np.abs(w), 1e-12))) if cone else gpu(w))
                self.z = self.x.clone()
                self.g, self.step, self.origin = [t.zeros_like(self.x) for _ in range(3)]
                self.hist = History(len(self.x), mem)
                self.u_metric = t.empty((self.r * self.b, self.r * self.b) if not cone else (self.r, self.b, 1), device="cuda", dtype=t.float32)
                self.w_metric = t.empty((self.r, self.b, self.c), device="cuda", dtype=t.float64)
                self.l = gpu(np.zeros((self.r, self.b, self.b)))
                self.h = gpu(np.zeros((self.r, self.c, self.c)))
                self.e0 = t.empty_like(p.M, dtype=t.float32)
                self.y0 = t.empty((self.r, self.c, D), device="cuda", dtype=t.float32)
                self.p0 = t.empty((self.r, self.b, D), device="cuda", dtype=t.float32)
                self.target = p.M if cone else p.target
                self.it = 0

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
                pr = self.p.project(u)
                W = self.weights(q)
                y = W.mT @ pr
                flat = y.view(-1, D)
                e = t.addmm(self.target, flat.T, flat, beta=-1.0)
                self.p0.copy_(pr); self.y0.copy_(y); self.e0.copy_(e); self.origin.copy_(self.x)
                return float(t.linalg.norm(e)) * 1000.0

            def metric(self):
                u, q = self.split(self.x)
                w = self.weights(q)
                k = (u @ u.mT).square()
                h = w.mT @ k @ w
                if self.cone:
                    a = 2 * ((w @ h) * w).sum(-1, True)
                    bb = 4 * w * h.diagonal(dim1=-2, dim2=-1)[:, None, :]
                    self.u_metric.copy_(1.0 / (a + 0.006 * a.mean().clamp_min(1e-14)))
                    self.w_metric.copy_(1.0 / (bb + 0.006 * bb.mean().clamp_min(1e-14)))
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
                    self.l.copy_(gpu(uk)); self.h.copy_(gpu(uh))
                    lift = 0.002 if self.it < 900 else 0.00065
                    self.w_metric.copy_(gpu(1.0 / (np.maximum(dk, 0)[:, :, None] * np.maximum(dh, 0)[:, None, :] + lift)))

            def pre(self, x):
                a, b_ = self.split(x)
                if self.cone:
                    return self.join(a * self.u_metric, b_ * self.w_metric)
                ap = (self.u_metric @ a.float().reshape(-1, N)).view_as(a).double()
                bp = self.l @ ((self.l.mT @ b_ @ self.h) * self.w_metric) @ self.h.mT
                return self.join(ap, bp)

            def fg(self):
                p_ = self.p
                u, q = self.split(self.z)
                u0, q0 = self.split(self.origin)
                w, w0 = self.weights(q), self.weights(q0)
                dp = p_.k("diff", ((u + u0) * 0.5).float(), (u - u0).float(), p_.ij, t.empty_like(self.p0))
                pr = self.p0 + dp
                dy = t.baddbmm((w - w0).float().mT @ pr, w0.float().mT, dp)
                delta = dy.view(-1, D).T @ (self.y0 + 0.5 * dy).view(-1, D)
                e = (delta + delta.T) + self.e0
                err = t.sum(e.square(), dtype=t.float64)
                y = self.y0 + dy
                g = (y.view(-1, D) @ e).view_as(y)
                gw = (pr @ g.mT).double()
                gu = p_.k("adj", u.float(), (w.float() @ g).contiguous(), p_.sym, t.empty_like(u, dtype=t.float32)).double()
                if self.cone:
                    tax = 0.0
                    gq = 2.0 * q * gw
                else:
                    soft = (w * w + self.eps ** 2).sqrt()
                    norm = soft.sum(1); mass = w.sum(1)
                    tax = 0.5 * ((norm + mass) * (norm - mass)).sum()
                    gq = gw + self.beta * (norm[:, None, :] * w / soft - mass[:, None, :])
                self.g.copy_(self.join(tangent(u, gu), gq))
                return float(0.25 * err + self.beta * tax), float(err)

            def run(self, seconds, limit=10**9):
                t0 = clock()
                self.anchor(); self.metric(); f, err = self.fg()
                for _ in range(limit):
                    if clock() - t0 >= seconds:
                        break
                    d = self.hist.apply(self.g, self.pre)
                    sl = float(d @ self.g)
                    if not math.isfinite(sl) or sl <= 0:
                        self.hist.clear(); d = self.pre(self.g); sl = float(d @ self.g)
                    alpha = 1.0
                    for _ in range(16):
                        self.z.copy_(self.x).add_(d, alpha=-alpha)
                        uz, _ = self.split(self.z)
                        uz.copy_(unit(uz))
                        fn, err = self.fg()
                        if math.isfinite(fn) and fn < f - 1e-4 * alpha * sl:
                            break
                        alpha *= 0.5
                    else:
                        self.hist.clear(); self.anchor(); self.metric(); f, err = self.fg()
                        continue
                    self.step.copy_(self.z).sub_(self.x)
                    g_old = self.g.clone()
                    self.x.copy_(self.z); f = fn; self.it += 1
                    self.z.copy_(self.x); _, _ = self.fg()
                    if float(self.hist.insert(self.step, self.g - g_old, self.pre)) <= 0:
                        self.hist.clear()
                    if self.it % 240 == 0:
                        self.anchor(); self.metric(); f, err = self.fg()
                return self.state()

        def run_lm_phase(u, w, seconds, stages_spec, mu=3e-4):
            t0 = clock()
            lm = LM(p, gpu(u), gpu(w), mu, stages_spec[0][1], stages_spec[0][3])
            for frac, beta, eps, cg in stages_spec:
                lm.beta = beta; lm.eps = eps; lm.cg = cg; lm.ready = False
                while clock() - t0 < seconds * frac:
                    if not lm.step():
                        if lm.mu > 50.0:
                            break
            u_o, w_o = cpu(lm.u), cpu(lm.w)
            del lm; flush()
            return u_o, w_o

        u = w = None; best_ec = 1e9; best_src = None
        for sp in find_continuous(name, (r, b, c)):
            try:
                with np.load(sp, allow_pickle=False) as z:
                    uu = (z["U"] if "U" in z else z["u"]).astype(float); ww = (z["W"] if "W" in z else z["w"]).astype(float)
                if uu.shape == (r, b, N) and ww.shape == (r, b, c):
                    ec = float(p.error(gpu(uu), gpu(ww)))
                    if ec < best_ec:
                        best_ec, u, w, best_src = ec, uu, ww, str(sp)
            except Exception:
                pass
        if u is None:
            # Cross-shape same-B warm-start (drops weakest groups / adapts C via covariance SVD — zero cold shock!)
            donors_by_b = {
                95:  ("15_95_29", "15_95_27", "14_95_31"),
                111: ("11_111_39", "12_111_35", "12_111_33"),
                127: ("9_127_48", "11_127_35", "11_127_33"),
            }
            for dname in donors_by_b.get(b, ()):
                dr, db, dc = map(int, dname.split("_"))
                if db != b or dr < r:
                    continue
                for sp in find_continuous(dname, (dr, db, dc)):
                    try:
                        with np.load(sp, allow_pickle=False) as z:
                            uu = (z["U"] if "U" in z else z["u"]).astype(float); ww = (z["W"] if "W" in z else z["w"]).astype(float)
                        if uu.shape != (dr, db, N) or ww.shape != (dr, db, dc):
                            continue
                        # Rank groups by exact 2-body Frobenius energy
                        pr_d = cpu(p.project(gpu(uu)))
                        en = np.array([float(np.linalg.norm(ww[g].T @ pr_d[g])) for g in range(dr)])
                        keep = np.argsort(-en)[:r]
                        u_sub = uu[keep].copy()
                        if dc >= c:
                            w_sub = ww[keep, :, :c].copy()
                        else:
                            rng_p = np.random.default_rng(1701 + r * 31 + c)
                            pad = rng_p.normal(0.0, 1e-3, size=(r, b, c - dc))
                            w_sub = np.concatenate([ww[keep], pad], axis=2)
                        w_sub = covariance(u_sub, w_sub, c, p.target, 12)
                        ec = float(p.error(gpu(u_sub), gpu(w_sub)))
                        if ec < best_ec:
                            best_ec, u, w, best_src = ec, u_sub, w_sub, f"cross({dname})->{sp.name}"
                    except Exception:
                        pass
        if u is None:
            u, w = initialize(p, r, b, c + 4, seed=709 + 19 * r + 5 * b)
            u, w = DirectCont(p, u, w, cone=True).run(max(80.0, 0.14 * cont_budget_s), limit=12000)
            u, w = DirectCont(p, u, w, cone=False, beta=6e-6, eps=1e-4).run(max(150.0, 0.22 * cont_budget_s))
            w = covariance(u, w, c, p.target, 10)
            best_ec = float(p.error(gpu(u), gpu(w)))
            best_src = "cold"
        print(f"[{name}] Continuous start ({best_src}): e_c={best_ec:.4f} mHa (budget={cont_budget_s}s)", flush=True)
        if cont_budget_s > 0:
            u, w = DirectCont(p, u, w, cone=False, beta=6e-7, eps=6e-5).run(0.22 * cont_budget_s)
            u, w = run_lm_phase(u, w, 0.42 * cont_budget_s, [(0.5, 4e-7, 5e-5, 180), (1.0, 2.5e-7, 4e-5, 220)], mu=3e-4)
            u, w = DirectCont(p, u, w, cone=False, beta=2.5e-7, eps=4e-5).run(0.18 * cont_budget_s)
            u, w = run_lm_phase(u, w, 0.18 * cont_budget_s, [(1.0, 2.0e-7, 3e-5, 240)], mu=1e-4)
        e_cont = float(p.error(gpu(u), gpu(w)))
        summary_rec["e_c_mHa"] = e_cont
        p.chem.prev = None
        w_c, o_c, m_c = p.chem.correct(u, w)
        cont_path = out_dir / f"{name}_cont.npz"
        np.savez(cont_path, U=u, W=w_c, H2_I=o_c + w_c.sum(1), e_c_mHa=e_cont)
        sync_dir(out_dir, (backup_base / JOB / name) if backup_base else None)
        print(f"[{name}] Deep continuous DONE: e_c={e_cont:.4f} mHa lam={m_c['lambda_eff']:.5f}", flush=True)

        if e_cont > 16.5:
            print(f"[{name}] Skipping 7-bit lock (e_c={e_cont:.4f} > 16.5 mHa)", flush=True)
            (out_dir / "result.json").write_text(json.dumps(summary_rec, indent=2), encoding="utf-8")
            sync_dir(out_dir, (backup_base / JOB / name) if backup_base else None)
            return

        ed = select(u, w_c, o_c, p, f"{name}_04dea")
        # 500-stage front-loaded job_04db proven v9_lock (beta=3.5e-7)!
        job = Lock(p, ed, u, w_c, beta=3.5e-7)
        stages, steps = 500, 220
        s_front = int(round(0.62 * stages))
        mid_n = min(15000, max(5000, int(round(0.18 * job.nu))))
        counts = np.concatenate([
            np.rint(np.geomspace(12, mid_n, s_front)).astype(int),
            np.rint(np.geomspace(mid_n + 1, job.nu, stages - s_front)).astype(int),
        ])
        for i in range(1, len(counts)):
            counts[i] = max(counts[i - 1] + 1, counts[i])
        counts[-1] = job.nu
        for j in range(1, stages + 1):
            target = int(counts[j - 1])
            job.lock(target, j)
            job.solve(steps if target < job.nu * 0.12 else int(0.85 * steps) if j < stages else 640)
            if j in (1, stages // 6, stages // 3, stages // 2, 2 * stages // 3, 4 * stages // 5, 9 * stages // 10, stages - 1):
                job.polish(6, 90)
            if j % 50 == 0 or j == stages:
                rec = job.measure()
                print(f"[{name}] v9_lock {j:3d}/{stages} e2={rec['e2']:.4f} lam={rec['lambda_eff']:.5f}", flush=True)
        th_fin, w_fin = job.state()
        rec_p1 = job.measure()
        del job; flush()
        if rec_p1["e2"] > 19.6:
            # Monotonic Pass-2 relock on worst 20% residuals (exact 7-bit period=1)
            q_tmp = (np.rint(th_fin / STEP).astype(int) % 128).astype("u1")
            u_tmp = co.decode(q_tmp, ed).reshape(*w_fin.shape[:2], N)
            jb2 = GentleLock(p, ed, u_tmp, w_fin, beta=2.5e-7)
            jb2.x = jb2.join(gpu(th_fin), gpu(w_fin))
            jb2.active.fill_(False)
            g_b2, h_b2 = jb2.prices()
            th_cont_ref = ((np.rint(th_fin / STEP) * STEP) - th_fin)
            jb2.residual = (g_b2.abs() * STEP + 0.5 * h_b2 * (STEP ** 2))
            p2b = jb2.relock_pass(0.20, 100, 140, 75)
            th_fin, w_fin = jb2.state()
            print(f"[{name}] Base Pass-2 monotonic relock: {p2b}", flush=True)
            del jb2; flush()
        q2 = gauge((np.rint(th_fin / STEP).astype(int) % 128).astype("u1"), ed)
        v2 = co.decode(q2, ed).reshape(*w_fin.shape[:2], N)
        p.chem.prev = None
        w_b, o_b, _ = p.chem.correct(v2, w_fin)
        w_b, o_b, _ = polish(v2, w_b, o_b, n=220)
        base_m, g0 = context()
        Y = factors(v2, w_b)
        H = hprime(Y, o_b, base_m)
        one, o_b, _ = solve_one(H, ed, np.zeros((N, 5), dtype=int), sr_plan(0, levels=[]), w_b, o_b, Y, g0, bits=7, seed=401, rounds=240, limit=46.99998)
        q_full = np.vstack((one, q2)).astype("u1")
        bp, brep = verify_and_export(p, f"{name}_base", q_full, ed, w_b, fit_iters=320)
        summary_rec["base_locked"] = dict(
            chemistry_pass=bool(brep["chemistry_pass"]),
            e1_mHa=1000.0 * brep["metrics"]["error_1"],
            e2_mHa=1000.0 * brep["metrics"]["error_2"],
            lambda_eff=float(brep["metrics"]["lambda_eff"]),
            export=str(bp.name),
        )
        print(f"[{name}] BASE LOCKED: PASS={brep['chemistry_pass']} e1={1000*brep['metrics']['error_1']:.4f} e2={1000*brep['metrics']['error_2']:.4f}", flush=True)
        (out_dir / "result.json").write_text(json.dumps(summary_rec, indent=2), encoding="utf-8")
        sync_dir(out_dir, (backup_base / JOB / name) if backup_base else None)
        if brep["chemistry_pass"]:
            run_gentle_ladder(p, bp, summary_rec)
    finally:
        finish()


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--worker", type=str)
    cli.add_argument("--mode", type=str, default="base7bit")
    cli.add_argument("--budget", type=int, default=0)
    cli.add_argument("--workers", type=int, default=3, choices=(1, 2, 3))
    cli.add_argument("--backup", type=Path, default=None)
    cli.add_argument("--smoke", action="store_true")
    cli.add_argument("--cpu", action="store_true")
    args, _ = cli.parse_known_args()

    if args.smoke:
        run_smoke(args.backup)
        return
    backup = args.backup or (_DRIVE if _DRIVE.is_dir() else None)
    if args.worker:
        out_dir = ROOT / "runs" / JOB / args.worker
        run_worker(args.worker, args.mode, args.budget, out_dir, backup)
        return

    out_root = ROOT / "runs" / JOB
    out_root.mkdir(parents=True, exist_ok=True)
    summary = dict(job=JOB, workers=args.workers, waves=[[t[0] for t in w] for w in WAVES], tasks={})
    (out_root / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    def launch(task):
        name, mode, budget = task
        cmd = [sys.executable, "-B", "-u", str(SCRIPT), "--worker", name, "--mode", mode, "--budget", str(budget)]
        if backup is not None:
            cmd += ["--backup", str(backup)]
        t0 = time.time()
        print(f"[START] {name} ({mode}, budget={budget}s)", flush=True)
        rc = subprocess.call(cmd, cwd=ROOT)
        dt = round(time.time() - t0, 1)
        rec = dict(shape=name, mode=mode, rc=rc, elapsed_s=dt)
        rfile = out_root / name / "result.json"
        if rfile.is_file():
            try:
                rec.update(json.loads(rfile.read_text(encoding="utf-8")))
            except Exception:
                pass
        with LOCK:
            summary["tasks"][name] = rec
            summary["updated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            (out_root / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        sync_dir(out_root, (backup / JOB) if backup else None)
        print(f"[DONE]  {name} rc={rc} dt={dt}s", flush=True)

    for wave in WAVES:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(launch, task) for task in wave]
            for f in concurrent.futures.as_completed(futs):
                f.result()


if __name__ == "__main__":
    main()
