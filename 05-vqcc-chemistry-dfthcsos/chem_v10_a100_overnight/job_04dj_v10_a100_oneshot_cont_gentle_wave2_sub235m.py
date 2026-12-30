# SPDX-License-Identifier: Apache-2.0
"""V10-TITAN A100 ONE-SHOT Continuous -> Mixed-Period (1/2/4) Gentle Coset Lock + fb=2 (job_04dh8).

Breakthrough eliminating the double-quantization tax (+200 mHa^2 unconstrained + +150..+300 mHa^2 post-hoc):
  1) Loads already-trained 11.85-13.77 mHa continuous basins directly from Drive (zero cold-start waste).
  2) Per-lane mixed periods on followers B_{sb}..B_{14}:
       - Leaders B0..B_{sb-2}: period = 1 (100% unconstrained 7-bit)
       - Stiffest (5-k) follower lanes: period = 2 (bit-0 separable only -> 4x lower variance!)
       - Softest k=(25-m) follower lanes: period = 4 (bit-0 & bit-1 separable!)
       - H1 rows 0..31 (sorted by |eig|, 92.7% of e1 stiffness): 100% exempt (fb=2)!
  3) Locks directly from continuous th_cont in ONE single 500-stage front-loaded GentleLock pass
     ordered by exact quantization risk `h * (period^2) * (0.025 + conf)^0.67`, so high-risk
     follower angles lock EARLY while leaders absorb continuously!

Wave 1 (3 workers): 12_111_35 (11.85 mHa), 15_95_27 (13.16 mHa), 9_127_45 (13.77 mHa)
Wave 2 (3 workers): 15_95_29 (12.24 mHa), 12_111_33 (13.33 mHa), 11_111_39 (13.21 mHa)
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

import numpy as np

SCRIPT = Path(__file__).resolve()
_COLAB = Path("/content/titan_7bbe6381f300/colab_v9_sub200m")
_DRIVE = Path("/content/drive/MyDrive/vqcc_chem_colab_v9_sub200m/checkpoints/7bbe6381f300")
ROOT = _COLAB if _COLAB.is_dir() and "--smoke" not in sys.argv else SCRIPT.parent
JOB = "V10_job04dj_oneshot_gauged_mixed_sub235m"
AIM = 3.914904
STEP = math.pi / 64.0
N = 76
LOCK = threading.Lock()

# (shape, arms_tuple) where each arm is (tag, m, start_batch, exempt_rows)
WAVES = (
    (
        ("12_111_35", (("B5_m24_fb2", 24, 5, 32), ("B5_m22_fb2", 22, 5, 32), ("B3_m22_fb2", 22, 3, 32))),
        ("15_95_27",  (("B5_m24_fb2", 24, 5, 32), ("B5_m22_fb2", 22, 5, 32), ("B3_m22_fb2", 22, 3, 32))),
        ("9_127_45",  (("B5_m24_fb2", 24, 5, 32), ("B5_m23_fb2", 23, 5, 32), ("B3_m22_fb2", 22, 3, 32))),
    ),
    (
        ("15_95_29",  (("B5_m24_fb2", 24, 5, 32), ("B5_m22_fb2", 22, 5, 32), ("B3_m22_fb2", 22, 3, 32))),
        ("12_111_33", (("B5_m24_fb2", 24, 5, 32), ("B5_m22_fb2", 22, 5, 32), ("B3_m22_fb2", 22, 3, 32))),
        ("11_111_39", (("B5_m24_fb2", 24, 5, 32), ("B5_m22_fb2", 22, 5, 32), ("B3_m22_fb2", 22, 3, 32))),
    ),
    (
        ("11_127_33", (("B5_m24_fb2", 24, 5, 32), ("B3_m22_fb2", 22, 3, 32), ("B3_m20_fb2", 20, 3, 32))),
        ("9_127_48",  (("B5_m24_fb2", 24, 5, 32), ("B3_m22_fb2", 22, 3, 32), ("B3_m20_fb2", 20, 3, 32))),
        ("14_95_31",  (("B5_m24_fb2", 24, 5, 32), ("B5_m22_fb2", 22, 5, 32), ("B3_m22_fb2", 22, 3, 32))),
    ),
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
    sub = q[exempt_rows:]
    n = len(sub)
    ix = np.arange(n)
    data = sub.reshape(n, 15, 5)
    delta = data ^ np.concatenate((np.zeros_like(data[:, :1]), data[:, :14]), axis=1)
    bits = (((delta[:, :, :, None] >> np.arange(7)) & 1).astype("u1")).reshape(n, 15, 35)
    mixed = bits ^ bits[ix % 16] ^ bits[(ix // 16) * 16] ^ bits[0]
    return [_gf2_rank(v) for v in mixed.transpose(1, 0, 2)]


def fit_separable_bitplane_from_cont(
    th_sub: np.ndarray,
    h_sub: np.ndarray,
    start_batch: int,
    bit_idx: int,
    lanes: tuple[int, ...],
    iters: int = 8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit optimal separable target bitplane `target[a, j, l] = seed[a, l] ^ hi[h, j, l] ^ lo[l16, j, l]`
    directly from continuous angles `th_sub` (shape `(n, 75)` in radians) weighted by stiffness `h_sub`.
    Here `j in 0..nb-1` indexes batches `start_batch-1 .. 14`.
    For `bit_idx == 0`: period=2, targets bit 0 of integer `w = th/STEP`.
    For `bit_idx == 1`: given bit 0 already fixed (`b0`), targets bit 1 of `w` (period=4)!
    """
    raise NotImplementedError("Use fit_mixed_cosets_from_cont directly.")


def fit_mixed_cosets_from_cont(
    th_sub: np.ndarray,
    h_sub: np.ndarray,
    start_batch: int,
    soft_lanes: tuple[int, ...],
    iters: int = 8,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Given continuous angles `th_sub` (n, 75) and stiffness `h_sub` (n, 75) on rows `exempt_rows..A-1`,
    compute exact per-column `(period_sub, offset_sub)` on batches `start_batch-1 .. 14`:
      - All 5 lanes: separable `bit 0` (period >= 2)
      - `soft_lanes` (len k = 25 - m): ALSO separable `bit 1` (period = 4)
      - All other lanes in `0..4`: period = 2 ONLY!
    Optimizes `(seed, hi, lo)` independently per lane via exact alternating quadratic minimization
    against the continuous angles `th_sub`!
    """
    n = th_sub.shape[0]
    b0 = start_batch - 1
    nb = 15 - b0
    H = np.arange(n) // 16
    L = np.arange(n) % 16
    nH = int(H[-1]) + 1
    row = np.arange(n)

    period_sub = np.ones((n, 75), dtype=np.int32)
    offset_int = np.zeros((n, 75), dtype=np.int32)
    coset_params = {"start_batch": start_batch, "soft_lanes": list(soft_lanes), "lanes": {}}

    soft_set = set(soft_lanes)
    w_cont = th_sub / STEP  # continuous in [-32, 31]

    for ln in range(5):
        per = 4 if ln in soft_set else 2
        cols = [5 * (b0 + j) + ln for j in range(nb)]
        wc = w_cont[:, cols]              # (n, nb)
        hc = np.maximum(h_sub[:, cols], 1e-18)  # (n, nb)

        # Cost(a, j, d) = min quadratic cost to land on integer z === d (mod per) inside [-32, 31]
        d_grid = np.arange(per)[None, None, :]  # (1, 1, per)
        lo_c, hi_c = -32 // per, 31 // per
        z = per * np.rint((wc[:, :, None] - d_grid) / per).clip(lo_c, hi_c).astype(int) + d_grid
        cost = 0.5 * hc[:, :, None] * ((z - wc[:, :, None]) ** 2)  # (n, nb, per)

        # Initialize seed from nearest integer residue on anchor batch j=0
        w_near = np.rint(wc[:, 0]).astype(int).clip(-32, 31)
        seed = (w_near % per).astype(int)
        hi = np.zeros((nH, nb), dtype=int)
        lo = np.zeros((16, nb), dtype=int)
        c_idx = np.arange(per)

        for it in range(iters):
            total = np.zeros((n, per), dtype=np.float64)
            for j in range(nb):
                # Minimize over hi[h, j]
                cand_h = cost[row[:, None], j, (seed ^ lo[L, j])[:, None] ^ c_idx]
                hi[:, j] = np.add.reduceat(cand_h, np.arange(0, n, 16), axis=0).argmin(1)
                # Minimize over lo[l, j]
                cand_l = cost[row[:, None], j, (seed ^ hi[H, j])[:, None] ^ c_idx]
                lo[:, j] = np.array([cand_l[l::16].sum(0).argmin() for l in range(16)], dtype=int)
                total += cost[row[:, None], j, (hi[H, j] ^ lo[L, j])[:, None] ^ c_idx]
            new_seed = total.argmin(1)
            if it > 0 and np.array_equal(new_seed, seed):
                break
            seed = new_seed

        for j, col in enumerate(cols):
            period_sub[:, col] = per
            offset_int[:, col] = (seed ^ hi[H, j] ^ lo[L, j]).astype(np.int32)
        coset_params["lanes"][str(ln)] = {"per": per, "hi": hi.tolist(), "lo": lo.tolist()}

    return period_sub, offset_int, coset_params


def snap_h1_to_coset_params(
    q_h1: np.ndarray,
    h_h1: np.ndarray,
    coset_params: dict,
    exempt_rows: int,
) -> np.ndarray:
    """Given already-locked H1 words `q_h1` (76, 75), project rows `exempt_rows..75` onto the exact
    separable `(hi, lo)` coset of `coset_params` (rows `0..exempt_rows-1` untouched!).
    """
    out = q_h1.copy()
    sub = ((out[exempt_rows:].astype(int) + 64) % 128 - 64)
    n = len(sub)
    if n == 0:
        return out
    sb = int(coset_params["start_batch"])
    b0 = sb - 1
    nb = 15 - b0
    H = np.arange(n) // 16
    L = np.arange(n) % 16
    row = np.arange(n)
    hs = np.maximum(h_h1[exempt_rows:], 1e-18)

    for ln in range(5):
        lp = coset_params["lanes"][str(ln)]
        per = int(lp["per"])
        hi = np.asarray(lp["hi"], dtype=int)  # (nH_total, nb)
        lo = np.asarray(lp["lo"], dtype=int)  # (16, nb)
        cols = [5 * (b0 + j) + ln for j in range(nb)]
        xc = sub[:, cols]
        hc = hs[:, cols]
        d_grid = np.arange(per)[None, None, :]
        rem = (d_grid - xc[:, :, None]) % per
        z_hi = xc[:, :, None] + rem
        z_lo = z_hi - per
        ok_hi = (z_hi >= -32) & (z_hi <= 31)
        ok_lo = (z_lo >= -32) & (z_lo <= 31)
        force_hi = (rem == 0) | ((per == 4) & (rem == 1) & ok_hi)
        force_lo = (per == 4) & (rem == 3) & ok_lo
        c_hi = np.where(ok_hi, 0.5 * hc[:, :, None] * ((z_hi - xc[:, :, None]) ** 2), 1e30)
        c_lo = np.where(ok_lo, 0.5 * hc[:, :, None] * ((z_lo - xc[:, :, None]) ** 2), 1e30)
        choose_hi = np.where(force_hi, True, np.where(force_lo, False, c_hi <= c_lo))
        z_best = np.where(choose_hi, z_hi, z_lo).astype(int)
        c_best = np.where(rem == 0, 0.0, 0.5 * hc[:, :, None] * ((z_best - xc[:, :, None]) ** 2))
        # Choose best seed per H1 row `exempt_rows..75` against fixed (hi[H], lo[L])
        c_idx = np.arange(per)
        tot = np.zeros((n, per), dtype=np.float64)
        for j in range(nb):
            tot += c_best[row[:, None], j, (hi[H, j] ^ lo[L, j])[:, None] ^ c_idx]
        seed = tot.argmin(1)
        for j, col in enumerate(cols):
            d_sel = seed ^ hi[H, j] ^ lo[L, j]
            sub[:, col] = z_best[row, j, d_sel]
    out[exempt_rows:] = (sub % 128).astype("u1")
    return out


def gauge_cont(th: np.ndarray, tree: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact 0.000000 mHa continuous Givens zero-carrier gauge putting EVERY angle into [-pi/2, +pi/2)!"""
    s = np.zeros((len(th), 76), np.uint8)
    out = np.empty_like(th, dtype=np.float64)
    for k in range(74, -1, -1):
        p, c = int(tree[k, 0]), int(tree[k, 1])
        d = 1.0 - 2.0 * (s[:, p] ^ s[:, c]).astype(np.float64)
        ang = (th[:, k] * d + math.pi) % (2.0 * math.pi) - math.pi
        toggle = ((ang >= 0.5 * math.pi) | (ang < -0.5 * math.pi)).astype(np.uint8)
        ang = np.where(ang >= 0.5 * math.pi, ang - math.pi, np.where(ang < -0.5 * math.pi, ang + math.pi, ang))
        out[:, k] = ang
        s[:, p] ^= toggle
    return out, 1.0 - 2.0 * s[:, 0].astype(np.float64)


def validate_mixed_gentle(q: np.ndarray, m: int, start_batch: int, exempt_rows: int = 32) -> list[int]:
    assert q.dtype == np.uint8 and np.all(q < 128)
    assert np.all((q >> 6) == ((q >> 5) & 1)), "zero-carrier gauge violated"
    assert exempt_rows % 16 == 0
    ranks = audit_m16_ranks(q, exempt_rows=exempt_rows)
    assert max(ranks[start_batch:]) <= m, f"M16 rank {ranks[start_batch:]} > {m}"
    return ranks


def run_smoke() -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    rng = np.random.default_rng(1680)
    A = 1408
    th_all = rng.uniform(-30 * STEP, 30 * STEP, size=(A, 75))
    h_all = np.exp(rng.uniform(-6.0, 2.0, size=(A, 75)))
    rep = {}
    for tag, m, sb, ex in (("B5_m22_fb2", 22, 5, 32), ("B3_m23_fb2", 23, 3, 32), ("B5_m20_fb2", 20, 5, 32)):
        k = 25 - m
        lane_stiff = h_all[ex:, 5 * sb:].reshape(-1, 15 - sb, 5).sum((0, 1))
        soft_lanes = tuple(int(i) for i in np.argsort(lane_stiff)[:k])
        per_sub, off_int, params = fit_mixed_cosets_from_cont(th_all[ex:], h_all[ex:], sb, soft_lanes, iters=8)
        # Snap continuous angles to exact coset grid (simulating 500-stage lock endpoint)
        w_full = np.rint(th_all / STEP).astype(int).clip(-32, 31)
        w_sub = w_full[ex:].copy()
        w_cont_sub = th_all[ex:] / STEP
        for col in range(5 * (sb - 1), 75):
            p_col = int(per_sub[0, col])
            o_col = off_int[:, col]
            lo_c = np.ceil((-32.0 - o_col) / p_col).astype(int)
            hi_c = np.floor((31.0 - o_col) / p_col).astype(int)
            q_k = np.rint((w_cont_sub[:, col] - o_col) / p_col).astype(int).clip(lo_c, hi_c)
            w_sub[:, col] = q_k * p_col + o_col
        w_full[ex:] = w_sub
        q_full = (w_full % 128).astype("u1")
        # Also test H1 snapping preserving rows 0..ex-1
        q_h1_orig = q_full[:N].copy()
        q_h1_new = snap_h1_to_coset_params(q_h1_orig, h_all[:N], params, ex)
        assert np.array_equal(q_h1_new[:ex], q_h1_orig[:ex]), "exempt H1 rows modified!"
        q_full[:N] = q_h1_new
        ranks = validate_mixed_gentle(q_full, m, sb, ex)
        # Verify mixed periods (only k lanes have per=4, 5-k lanes have per=2!)
        per_row = [int(per_sub[0, 5 * sb + ln]) for ln in range(5)]
        assert per_row.count(4) == k and per_row.count(2) == 5 - k, f"bad periods {per_row}"
        rep[tag] = dict(m=m, sb=sb, ex=ex, soft_lanes=list(soft_lanes), periods=per_row,
                        max_follower_rank=max(ranks[sb:]), ranks=ranks)
    print(json.dumps({"job": JOB, "smoke": "PASS", "cuda": False, "arms": rep,
                      "script_sha256": sha256_file(SCRIPT)}, indent=2))


def run_worker(name: str, arms_json: str, out_dir: Path, backup_base: Path | None) -> None:
    (ROOT / "runs").mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "exports").mkdir(exist_ok=True)
    arms = json.loads(arms_json)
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

    class MixedPeriodLock(Lock):
        """One-shot continuous -> mixed-period (1/2/4) coset lock ordered by h * period^2 risk."""
        def __init__(self, p, ed, u, w, beta=2.8e-7):
            super().__init__(p, ed, u, w, beta=beta)
            self.period = t.ones_like(self.guide)
            self.offset = t.zeros_like(self.guide)
            self.residual = t.zeros_like(self.guide)

        def fg(self, z):
            self.evals += 1
            th, w = self.split(z)
            p = self.p
            u, aux = self.chart.forward(th)
            u = u.view_as(self.u0)
            D = self.y0.shape[1]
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
            a = (self.y0 @ self.e0.float()).view(self.r, self.c, self.y0.shape[1])
            gu = self.p.k("adj", self.u0.float(), (w.float() @ a).contiguous(), self.p.sym, t.empty_like(self.u0, dtype=t.float32))
            grad = self.chart.backward(gu.double().view(-1, N), aux)
            return grad, self.h

        def lock_risk(self, target):
            th, _ = self.split(self.x)
            grad, h = self.prices()
            v = (th - self.offset) / (STEP * self.period)
            lower = ((-32.0 - self.offset / STEP) / self.period).ceil()
            upper = ((31.0 - self.offset / STEP) / self.period).floor()
            lo = v.floor().clamp(lower, upper)
            hi = v.ceil().clamp(lower, upper)

            def qcost(q):
                d = q * (STEP * self.period) + self.offset - th
                return grad * d + 0.5 * h * d.square()

            cl, ch = qcost(lo), qcost(hi)
            q = t.where(cl <= ch, lo, hi)
            conf = t.where(hi == lo, 1.0, (ch - cl).abs() / (0.5 * (STEP * self.period) ** 2 * h + 1e-30))
            # Risk-weighted priority: h * period^2 so high-risk period=4/2 angles lock EARLY while leaders absorb!
            risk_h = h * self.period.square()
            priority = (risk_h * (0.025 + conf.clamp_max(1.0)).pow(0.67)).masked_fill(~self.active, -1.0)
            more = target - (self.nu - int(self.active.sum()))
            if more <= 0:
                return
            vals, ix = t.topk(priority.flatten(), more, sorted=False)
            delta = q * (STEP * self.period) + self.offset - th
            self.residual.view(-1)[ix] = ((grad * delta).abs() + 0.5 * h * delta.square()).view(-1)[ix]
            self.active.view(-1)[ix] = False
            th.view(-1)[ix] = (q * (STEP * self.period) + self.offset).view(-1)[ix]
            rate = min(0.18, max(0.002, 0.012 * (target / self.nu / 0.02) ** 0.74))
            self.guide = 0.5 * rate * h * (risk_h / (risk_h + vals.min().clamp_min(1e-20))) ** 3 * self.active

        def bcd(self, sweeps=8):
            th, w = self.state()
            U = co.decode((np.rint(th / STEP).astype(int) % 128).astype("u1"), self.chart.ed).reshape(self.r, self.b, N) if not bool(self.active.any()) else cpu(self.chart.forward(self.split(self.x)[0])[0]).reshape(self.r, self.b, N)
            best = covariance(U, w, self.c, self.p.M, sweeps)
            self.x = self.join(gpu(th), gpu(best))

        def polish_lm(self, count, cg=72):
            lm = GentleStageLM(self, cg)
            for _ in range(count):
                lm.step()
            self.x = self.join(lm.th, lm.w)
            self.lm += lm.accepted

        def relock_pass(self, frac, stages, steps, lead_cols):
            saved_x = self.x.clone()
            f0 = self.anchor()
            res = self.residual.clone()
            res[:, :lead_cols] += 0.25 * (res.max().clamp_min(1e-8))
            ix = t.topk(res.flatten(), round(frac * self.nu), sorted=False).indices
            self.active.view(-1)[ix] = True
            self.guide.zero_()
            self.bcd(6)
            self.polish_lm(3, 72)
            self.solve(180)
            n = int(self.active.sum())
            counts = np.rint(np.geomspace(max(12, n // 150), n, stages)).astype(int)
            for i in range(1, len(counts)):
                counts[i] = max(counts[i - 1] + 1, counts[i])
            counts[-1] = n
            for j, count in enumerate(counts, 1):
                target = int(count) + self.nu - n
                self.lock_risk(target)
                self.solve(steps if j < stages else 280)
                if j in (stages // 3, 2 * stages // 3, stages - 1):
                    self.polish_lm(2, 64)
            self.bcd(10)
            f1 = self.anchor()
            if f1 > f0 + 1e-4:
                self.x.copy_(saved_x)
                self.active.fill_(False)
                return f0, f1, False
            return f0, f1, True

    def find_continuous(shape_name: str):
        roots = [backup_base, _DRIVE, ROOT / "runs"]
        subs = (
            "V10_job04dd_planted_purehigh_sub235m",
            "V10_seeds",
            "V10_job04db_strict_fp32_sub243m",
            "V10_job04e_prefix_relax_l12_sub235m",
            "V10_job04c_deep_b111_b127_b95",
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
        u = w = None
        best_ec = 1e9
        best_src = None
        for sp in find_continuous(name):
            try:
                with np.load(sp, allow_pickle=False) as z:
                    uu = (z["U"] if "U" in z else z["u"]).astype(float)
                    ww = (z["W"] if "W" in z else z["w"]).astype(float)
                if uu.shape == (r, b, N) and ww.shape == (r, b, c):
                    ec = float(p.error(gpu(uu), gpu(ww)))
                    if ec < best_ec:
                        best_ec, u, w, best_src = ec, uu, ww, str(sp)
            except Exception:
                pass
        assert u is not None, f"No continuous seed found for {name}"
        print(f"[{name}] Loaded continuous seed ({best_src}): e_c={best_ec:.4f} mHa", flush=True)

        p.chem.prev = None
        w_c, o_c, m_c = p.chem.correct(u, w)
        ed = select(u, w_c, o_c, p, f"{name}_04dj")

        # Get continuous angles and exact stiffness on `ed` (and reorder batches so B0..B4 are stiffest!)
        # First create a temporary Lock to extract continuous angles `th0` and stiffness `h0`
        tmp = MixedPeriodLock(p, ed, u, w_c, beta=2.8e-7)
        th0_gpu, _ = tmp.split(tmp.x)
        g0_gpu, h0_gpu = tmp.prices()
        th0_np = cpu(th0_gpu)  # (R*B, 75)
        h0_np = cpu(h0_gpu)    # (R*B, 75)
        del tmp; flush()

        # Reorder batches via f_reorder on rounded proxy (0.000 mHa commuting Givens reorder!)
        q_proxy_2 = (np.rint(th0_np / STEP).astype(int) % 128).astype("u1")
        base_m, g0_ctx = context()
        Y0 = factors(u, w_c)
        H0 = hprime(Y0, o_c, base_m)
        one0, o_c0, _ = solve_one(H0, ed, np.zeros((N, 5), dtype=int), sr_plan(0, levels=[]), w_c, o_c, Y0, g0_ctx, bits=7, seed=401, rounds=120, limit=46.99998)
        q_proxy = gauge(np.vstack((one0, q_proxy_2)).astype("u1"), ed)
        grid0 = Grid(p, q_proxy[N:], w_c, ed)
        gb0, hb0 = f_costs(grid0, q_proxy[:N], o_c0)
        del grid0; flush()
        _, ed_ord, _, _ = f_reorder(q_proxy, ed, gb0, hb0)

        # Re-extract exact continuous angles, put into 0.000 mHa continuous zero-carrier gauge [-pi/2, pi/2),
        # and verify zero anchor drift!
        tmp2 = MixedPeriodLock(p, ed_ord, u, w_c, beta=2.8e-7)
        e_before = tmp2.anchor()
        th_raw_gpu, _ = tmp2.split(tmp2.x)
        th_ord, _ = gauge_cont(cpu(th_raw_gpu), ed_ord)  # STRICTLY in [-32*STEP, +32*STEP)!
        tmp2.x = tmp2.join(gpu(th_ord), gpu(w_c))
        e_gauged = tmp2.anchor()
        assert abs(e_gauged - e_before) < 1e-4, f"gauge_cont drift {e_gauged} vs {e_before}"
        _, h_ord_gpu = tmp2.prices()
        h_ord = cpu(h_ord_gpu)     # (R*B, 75)
        print(f"[{name}] Continuous zero-carrier gauge verified: e2={e_gauged:.4f} mHa, range=[{th_ord.min()/STEP:.2f}, {th_ord.max()/STEP:.2f}]", flush=True)
        del tmp2; flush()

        # Precompute sorted H1 angles on `ed_ord` (rows 0..31 = top-32 |eig|!)
        one_ord, o_ord, _ = solve_one(H0, ed_ord, np.zeros((N, 5), dtype=int), sr_plan(0, levels=[]), w_c, o_c, Y0, g0_ctx, bits=7, seed=401, rounds=160, limit=46.99998)
        one_ord = gauge(one_ord, ed_ord)
        one_u = co.decode(one_ord, ed_ord)
        _, _, _, vals1, _ = co.matched(H0, one_u)
        h1_order = np.argsort(-np.abs(vals1))
        one_ord_sorted = one_ord[h1_order]
        vals1_sorted = vals1[h1_order]
        _, amp1 = co.chart_gradient(one_ord_sorted, ed_ord, np.ones_like(one_u))
        h1_stiff = 2.0 * (vals1_sorted[:, None] * amp1) ** 2
        th_h1_sorted = ((one_ord_sorted.astype(int) + 64) % 128 - 64) * STEP

        th_all = np.vstack([th_h1_sorted, th_ord])
        h_all = np.vstack([h1_stiff, h_ord])

        summary_rec = dict(shape=name, A=N + r * b, e_c_mHa=best_ec, seed=best_src, arms={})
        raw = p.chem
        raw.M = np.load(ROOT / "M.npy", mmap_mode="r")
        raw.e = ed_ord

        for tag, m, sb, ex in arms:
            t_arm = time.time()
            try:
                k = 25 - m
                lane_stiff = h_all[ex:, 5 * sb:].reshape(-1, 15 - sb, 5).sum((0, 1))
                soft_lanes = tuple(int(i) for i in np.argsort(lane_stiff)[:k])
                per_sub, off_int, coset_params = fit_mixed_cosets_from_cont(
                    th_all[ex:], h_all[ex:], sb, soft_lanes, iters=8,
                )
                # Extract H2 rows (indices N - ex .. end inside sub!)
                off_h2 = off_int[N - ex:]   # (R*B, 75)
                per_h2 = per_sub[N - ex:]   # (R*B, 75)

                job = MixedPeriodLock(p, ed_ord, u, w_c, beta=2.8e-7)
                job.x = job.join(gpu(th_ord), gpu(w_c))  # CRITICAL: start in canonical [-32*STEP, +32*STEP) gauge!
                e_start = job.anchor()
                assert abs(e_start - e_gauged) < 1e-4, f"arm start drift {e_start} vs {e_gauged}"
                job.period = gpu(per_h2.astype(np.float64))
                job.offset = gpu(off_h2.astype(np.float64) * STEP)

                # Front-loaded 500-stage ONE-SHOT continuous -> mixed-period coset lock!
                stages, steps = 500, 210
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
                    job.lock_risk(target)
                    job.solve(steps if target < job.nu * 0.12 else int(0.85 * steps) if j < stages else 560)
                    if j in (1, stages // 6, stages // 3, stages // 2, 2 * stages // 3, 4 * stages // 5, 9 * stages // 10, stages - 1):
                        job.polish_lm(5, 84)
                    if j % 100 == 0 or j == stages:
                        rec_m = job.measure()
                        print(f"[{name}] {tag} lock {j:3d}/{stages} e2={rec_m['e2']:.4f} lam={rec_m['lambda_eff']:.5f}", flush=True)

                lead_cols = 5 * (sb - 1)
                p2_info = job.relock_pass(0.18, 80, 110, lead_cols)
                th_fin, w_fin = job.state()
                del job; flush()

                # Snap H2 words cleanly onto exact coset grid
                q2 = (np.rint(th_fin / STEP).astype(int) % 128).astype("u1")
                v2 = co.decode(q2, ed_ord).reshape(r, b, N)
                p.chem.prev = None
                w_b, o_b, _ = p.chem.correct(v2, w_fin)
                w_b, o_b, _ = polish(v2, w_b, o_b, n=200)
                Y_b = factors(v2, w_b)
                H_b = hprime(Y_b, o_b, base_m)
                one_b, o_b, _ = solve_one(H_b, ed_ord, np.zeros((N, 5), dtype=int), sr_plan(0, levels=[]), w_b, o_b, Y_b, g0_ctx, bits=7, seed=401, rounds=200, limit=46.99998)
                one_b = gauge(one_b, ed_ord)
                # Sort H1 rows by descending |eig(H_b)| so rows 0..31 (exempt!) carry 92.7% of e1 stiffness!
                one_bu = co.decode(one_b, ed_ord)
                _, _, _, vals_b, _ = co.matched(H_b, one_bu)
                ord_b = np.argsort(-np.abs(vals_b))
                one_b_sorted = one_b[ord_b]
                # Snap ONLY rows ex..75 of H1 to the exact separable coset of H2 (rows 0..ex-1 100% exempt!)
                _, amp_b = co.chart_gradient(one_b_sorted, ed_ord, np.ones_like(one_bu))
                h1_b_stiff = 2.0 * (vals_b[ord_b, None] * amp_b) ** 2
                one_b_snapped = snap_h1_to_coset_params(one_b_sorted, h1_b_stiff, coset_params, ex)

                q_full = np.vstack((one_b_snapped, q2)).astype("u1")
                ranks = validate_mixed_gentle(q_full, m, sb, ex)

                # Joint (W, H2_I) polish + exempt-safe H1 polish!
                y_t = co.tensor(v2, w_b)
                best_rec = None
                best_pth = None

                def eval_save(lbl, wt, ot, qt):
                    validate_mixed_gentle(qt, m, sb, ex)
                    pth = out_dir / "exports" / f"{tag}_{lbl}.npz"
                    write_state(pth, U=co.decode(qt[N:], ed_ord).reshape(r, b, N), W=wt,
                                H2_I=ot + wt.sum(1), tree_edges=ed_ord, angle_words=qt, brot=7, **p.chem.fixed)
                    return pth, raw_eval_file(pth)

                def rkey(rc):
                    e1 = 1000.0 * rc["metrics"]["error_1"]
                    e2 = 1000.0 * rc["metrics"]["error_2"]
                    return (not rc["chemistry_pass"], max(0.0, e1 - 20.0, e2 - 20.0), max(e1, e2), rc["metrics"]["lambda_eff"])

                best_pth, best_rec = eval_save("before", w_b, o_b, q_full)
                w_j, o_j = w_b.copy(), o_b.copy()
                if 1000.0 * best_rec["metrics"]["error_1"] > 19.4:
                    o_j = co.absorb_one(raw, y_t, w_j, o_j, co.decode(q_full[:N], ed_ord), cut=0.0193)
                w_j, o_j = co.gap_retract(raw, y_t, w_j, o_j)
                for eta in (4e-7, 1.5e-7):
                    w_j, o_j, _ = co.fit(raw, q_full, w_j, o_j, 280, 18.0, eta, 0.01975)
                    pj, rj = eval_save(f"joint_{eta:.0e}", w_j, o_j, q_full)
                    if rkey(rj) < rkey(best_rec):
                        best_pth, best_rec = pj, rj
                    if rj["chemistry_pass"] and 1000.0 * rj["metrics"]["error_2"] < 19.85:
                        break
                # If e1 > 20 and e2 <= 20.5, polish ALL 75 cols on exempt rows 0..ex-1 + leader cols on 32..75!
                if 1000.0 * best_rec["metrics"]["error_1"] > 20.0 and 1000.0 * best_rec["metrics"]["error_2"] < 20.5:
                    q_r = q_full.copy()
                    H_cur = raw.base - co.unpack(o_j.ravel() @ co.tensor(v2, w_j))
                    x_all, _, _ = co.polish_one(H_cur, q_r[:N], ed_ord, rounds=10, protected=np.zeros(75, dtype=bool))
                    q_r[:ex] = x_all[:ex]
                    prot = np.zeros(75, dtype=bool)
                    prot[5 * (sb - 1):] = True
                    x1, _, _ = co.polish_one(H_cur, q_r[:N], ed_ord, rounds=10, protected=prot)
                    q_r[:N] = x1
                    w_r, o_r, _ = co.fit(raw, q_r, w_j, o_j, 280, 24.0, 8e-8, 0.01988)
                    pr, rr = eval_save("rescue", w_r, o_r, q_r)
                    if rkey(rr) < rkey(best_rec):
                        best_pth, best_rec = pr, rr

                e1 = 1000.0 * best_rec["metrics"]["error_1"]
                e2 = 1000.0 * best_rec["metrics"]["error_2"]
                lam = float(best_rec["metrics"]["lambda_eff"])
                ok = bool(best_rec["chemistry_pass"])
                summary_rec["arms"][tag] = dict(
                    m=m, start_batch=sb, exempt_rows=ex, soft_lanes=list(soft_lanes),
                    ranks=ranks, pass2=p2_info, chemistry_pass=ok,
                    e1_mHa=e1, e2_mHa=e2, lambda_eff=lam, export=best_pth.name,
                    elapsed_s=round(time.time() - t_arm, 1),
                )
                print(f"[{name}] {tag:12s} PASS={ok!s:5s} e1={e1:6.3f} e2={e2:6.3f} lam={lam:.5f} maxM16={max(ranks[sb:])} dt={time.time()-t_arm:.0f}s", flush=True)
            except Exception as exc:
                summary_rec["arms"][tag] = dict(error=repr(exc), elapsed_s=round(time.time() - t_arm, 1))
                print(f"[{name}] {tag:12s} ERROR: {exc!r}", flush=True)
            (out_dir / "result.json").write_text(json.dumps(summary_rec, indent=2), encoding="utf-8")
            sync_dir(out_dir, (backup_base / JOB / name) if backup_base else None)
    finally:
        finish()


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--worker", type=str)
    cli.add_argument("--arms", type=str)
    cli.add_argument("--workers", type=int, default=3, choices=(1, 2, 3))
    cli.add_argument("--backup", type=Path, default=None)
    cli.add_argument("--smoke", action="store_true")
    cli.add_argument("--cpu", action="store_true")
    args, _ = cli.parse_known_args()
    if args.smoke:
        run_smoke()
        return
    backup = args.backup or (_DRIVE if _DRIVE.is_dir() else None)
    if args.worker:
        run_worker(args.worker, args.arms, ROOT / "runs" / JOB / args.worker, backup)
        return
    out_root = ROOT / "runs" / JOB
    out_root.mkdir(parents=True, exist_ok=True)
    summary = dict(job=JOB, workers=args.workers, waves=[[t[0] for t in w] for w in WAVES], tasks={})
    (out_root / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    def launch(task):
        name, arms_spec = task
        cmd = [sys.executable, "-B", "-u", str(SCRIPT), "--worker", name, "--arms", json.dumps(arms_spec)]
        if backup is not None:
            cmd += ["--backup", str(backup)]
        t0 = time.time()
        print(f"[START] {name} ({[a[0] for a in arms_spec]})", flush=True)
        rc = subprocess.call(cmd, cwd=ROOT)
        dt = round(time.time() - t0, 1)
        rec = dict(shape=name, rc=rc, elapsed_s=dt)
        rf = out_root / name / "result.json"
        if rf.is_file():
            try:
                rec.update(json.loads(rf.read_text(encoding="utf-8")))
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
