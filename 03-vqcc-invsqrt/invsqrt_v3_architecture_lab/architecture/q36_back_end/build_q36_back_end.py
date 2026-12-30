# SPDX-License-Identifier: Apache-2.0
# Modified for the December 2026 VQCC Q36 m=7 backend architecture.
"""Build, certify, and audit the Q36 (m = 7) inverse square root circuit using our
drop-in backend modules (`front_start_opt`, `bm_opt`, `endpoint_opt`) stitched with
read-only `architecture/council58/skip` middle stages (or any custom `q36_front_mid` hook).

Strict engineering guarantees:
  - Read-only imports from architecture/council58/skip (ZERO upstream edits).
  - Zero serialized floating-point angles (exact fraction-free Bareiss rational solver).
  - Every `affine_erase` rewrite is 100% certified across ALL 3,133,452 inputs via
    `affine_erase.certify` before emission (or can be disabled via `--no-affine-erase`).
  - Independent `audit_cost.count` + KMB binary round-trip + full 3,133,452-input
    QHDL `BitSim` + ALL `BIT_INVERT` branches via `branches.proof_batch` + multi-seed `K.Sim`.
"""

import argparse
import hashlib
import json
import math
import os
import sys
import time
from fractions import Fraction
from pathlib import Path

for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

HERE = Path(__file__).resolve().parent
SKIP_ROOT = HERE.parent / "council58" / "skip"
QHDL_SCRIPTS = Path(
    os.environ.get(
        "QHDL_SCRIPTS",
        r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\manwithacat-tools\scripts",
    )
)
os.environ["QHDL_SCRIPTS"] = str(QHDL_SCRIPTS)
os.environ["QHDL_INVSQRT_REF_CACHE"] = str(SKIP_ROOT / "tmp" / "reference.npz")

for _p in (str(HERE), str(SKIP_ROOT), str(SKIP_ROOT / "vendor"), str(QHDL_SCRIPTS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402
from scipy.optimize import linprog  # noqa: E402
from scipy.sparse import csc_matrix  # noqa: E402

from core import Tape, K  # noqa: E402
from front import div1, div2  # noqa: E402
from scale import saturate, CODE  # noqa: E402
from folded import h1, correction  # noqa: E402
from build import simplify  # noqa: E402
from binary import encode as kmb_encode  # noqa: E402
import affine_erase  # noqa: E402
import clifford  # noqa: E402
import audit_cost  # noqa: E402
import branches  # noqa: E402
import qhdl_bitsim as B  # noqa: E402
from numeric import reference  # noqa: E402
from exception import adjust_pre_div2, offset  # noqa: E402

import front_start_opt  # noqa: E402
import bm_opt  # noqa: E402
import endpoint_opt  # noqa: E402

N_DOMAIN = 3133452
CONFIG_PATH = HERE / "champion_config.json"


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha256_file(p):
    return sha256_bytes(Path(p).read_bytes())


def phase_charge(margin, rotations=33):
    eps = math.pi * margin / (2**64) / rotations
    return rotations * (0.56 * math.log2(1.0 / eps) + 5.3) / 4.0


def extract_bareiss_basis(d_lp, b_lp, taps, fmask, tight_xs, words_fn=None):
    """Convert any converged 3.13M LP solution (d_lp, b_lp) into exact fraction-free Bareiss
    rational coordinates `(WITNESS, BOUNDARY, MASK_INT)` with ZERO serialized floats!"""
    xs = np.array(sorted(set(int(x) for x in tight_xs)), dtype=np.int64)
    if words_fn is not None:
        ks, qs, us = words_fn(xs)
    else:
        ks, qs, Ps, _, _ = adjust_pre_div2(xs)
        us = 2 * Ps + correction()[(Ps >> 7) + 2048]
    ys, _ = bm_opt.adjusted(qs, us, ks, taps=taps)
    ws = endpoint_opt.observable(ys, ks, fmask=fmask)
    ts, tols = reference(xs)
    ofs = offset(xs).astype(np.uint64) << 61
    e_raw = ((ws.astype(np.uint64) << 28) + ofs - ts).view(np.int64)
    A_raw = ((ws[:, None] >> np.arange(33)) & 1).astype(np.int64)

    # Pick candidate even mask_int values around the fixed point of b_lp + sum(d_lp[j] for j in mask)
    mask_guess = 8589934562  # (1<<33) - 30
    for _ in range(8):
        s_d = sum(int(d_lp[j]) for j in range(1, 33) if (mask_guess >> j) & 1)
        q_est = round((int(b_lp) + s_d) / (1 << 29))
        # Ensure ((1<<33) - mask) << 28 = 2*q_est << 28 matches b_lp + s_d
        mask_guess = ((1 << 33) - 2 * q_est) & ((1 << 33) - 1)
        if mask_guess == 0:
            mask_guess = (1 << 33) - 2

    q_base = ((1 << 33) - mask_guess) // 2
    best = None
    SC = 1e-8
    M = len(xs)
    r_p = np.arange(M)
    r_m = np.arange(M, 2 * M)

    for dq in range(-4, 5):
        q_try = q_base + dq
        if q_try <= 0 or q_try >= (1 << 32):
            continue
        mask_int = (1 << 33) - 2 * q_try
        assert (mask_int & 1) == 0 and 0 < mask_int < (1 << 33)
        inverted = np.array([(mask_int >> j) & 1 for j in range(33)], dtype=np.int64)
        A = (A_raw - inverted).astype(np.float64)
        constant = ((1 << 33) - mask_int) << 28
        e = (e_raw + constant).astype(np.float64)
        # Solve exact 33-variable minimax LP: max m s.t. |e + A@d| <= tol - m
        nz_r, nz_c = np.nonzero(A)
        rows = np.concatenate([nz_r, r_p, nz_r + M, r_m])
        cols = np.concatenate([nz_c, np.full(M, 33), nz_c, np.full(M, 33)])
        vals = np.concatenate([A[nz_r, nz_c], np.ones(M), -A[nz_r, nz_c], np.ones(M)])
        A_ub = csc_matrix((vals, (rows, cols)), shape=(2 * M, 34))
        b_ub = np.concatenate([(tols - e) * SC, (tols + e) * SC])
        c_obj = np.zeros(34)
        c_obj[33] = -1.0
        res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, bounds=[(None, None)] * 34, method="highs")
        if not res.success:
            continue
        m_val = float(res.x[33] / SC)
        if best is None or m_val > best[0]:
            best = (m_val, mask_int, res, A, e)

    assert best is not None, "Failed to solve 33-variable signed minimax LP"
    m_val, mask_int, res, A_f, e_f = best
    # Extract exact 34 linearly independent tight basis rows from HiGHS dual marginals + tight slacks!
    d_sol = res.x[:33] / SC
    sl_p = tols - (e_f + A_f @ d_sol) - m_val
    sl_m = tols + (e_f + A_f @ d_sol) - m_val
    duals = np.abs(res.ineqlin.marginals)
    d_p = duals[:M]
    d_m = duals[M:]

    # Build candidate (row_idx, side (+1 or -1), dual_weight, slack_err)
    tight = []
    for i in range(M):
        if sl_p[i] < 5e3:
            tight.append((d_p[i], -sl_p[i], i, +1))
        if sl_m[i] < 5e3:
            tight.append((d_m[i], -sl_m[i], i, -1))
    # Sort strictly positive duals first, then smallest slack error
    tight.sort(key=lambda r: (r[0] > 1e-12, r[0], r[1]), reverse=True)

    # Select 34 rows with full rank of [A, s] (and full rank of A[:-1].T for Bareiss!)
    A_int = A_f.astype(np.int64)
    chosen = []
    chosen_x = set()
    for dw, _, i, side in tight:
        if int(xs[i]) in chosen_x:
            continue
        cand = chosen + [(i, side)]
        mat = np.column_stack([A_int[[r[0] for r in cand]], np.array([r[1] for r in cand], dtype=np.int64)])
        if np.linalg.matrix_rank(mat.astype(np.float64)) == len(cand):
            chosen = cand
            chosen_x.add(int(xs[i]))
            if len(chosen) == 34:
                break
    assert len(chosen) == 34, f"Only found {len(chosen)} linearly independent tight rows"

    # Put a row with nonzero dual weight LAST so A[:-1].T is nonsingular!
    # Reorder so A[:-1] has rank 33!
    rows_A = A_int[[r[0] for r in chosen]]
    for last_idx in range(33, -1, -1):
        sub = np.delete(rows_A, last_idx, axis=0)
        if np.linalg.matrix_rank(sub.astype(np.float64)) == 33:
            chosen = [chosen[k] for k in range(34) if k != last_idx] + [chosen[last_idx]]
            break

    witness = [int(xs[r[0]]) for r in chosen]
    sides = [int(r[1]) for r in chosen]
    rows_A = A_int[[r[0] for r in chosen]]
    from angles import solve as bareiss_solve
    weights = bareiss_solve(rows_A[:-1].T, -rows_A[-1]) + [Fraction(1)]
    boundary = [(j, sides[j]) for j, w in enumerate(weights) if w == 0]
    fit = endpoint_opt.fit_bareiss(witness, boundary, mask_int, taps=taps, fmask=fmask, words_fn=words_fn)
    return dict(witness=witness, boundary=boundary, mask_int=int(mask_int), fit=fit)


def load_config(config_path=CONFIG_PATH):
    """Load saved champion configuration (or fall back to baseline skip config)."""
    p = Path(config_path)
    if not p.exists():
        from angles import WITNESS, BOUNDARY
        from idle import TAPS
        from scale import POST_Q1, POST_Q2_STUMP, specs
        _, _, p2 = specs("root")
        return dict(
            taps={k: list(v) for k, v in TAPS.items()},
            fmask=3,
            witness=list(WITNESS),
            boundary=[list(b) for b in BOUNDARY],
            mask_int=8589934562,
            unscale_masks=dict(
                n_bits=30,
                q1_masks=list(POST_Q1),
                q2_kind="stump",
                q2_masks=list(POST_Q2_STUMP),
                p9=p2[0],
            ),
        )
    cfg = json.loads(p.read_text())
    # Convert p9 tuples back from JSON lists
    um = cfg["unscale_masks"]
    um["p9"] = (um["p9"][0], [tuple(t) for t in um["p9"][1]])
    return cfg


def build_circuit(cfg, mid_builder=None, words_fn=None):
    """Build closed Q = 36 circuit from `cfg` using drop-in `front_start_opt`, `bm_opt`, `endpoint_opt`.

    `mid_builder(c, F, d, v)` (optional hook for `q36_front_mid`):
      Takes `(c, F, d, v)` after `front_start_opt` and returns `(U, F_sat)`.
      Defaults to read-only `council58/skip` `div1 + saturate + div2 + h1`.
    """
    taps = {k: tuple(v) for k, v in cfg["taps"].items()}
    fmask = int(cfg["fmask"])
    drop_bit0 = bool(cfg.get("drop_bit0", False))
    boundary = [(int(j), int(s)) for j, s in cfg["boundary"]]
    coeff = endpoint_opt.fit_bareiss(
        cfg["witness"],
        boundary,
        int(cfg["mask_int"]),
        taps=taps,
        fmask=fmask,
        words_fn=words_fn,
        drop_bit0=drop_bit0,
    )
    coeff["unscale_masks"] = cfg["unscale_masks"]
    assert coeff["codes"] == list(CODE)

    c = Tape(36)
    c.variant = "root"
    F, d, v = front_start_opt.front_start(c, m=7)
    if mid_builder is not None:
        U, F = mid_builder(c, F, d, v)
    else:
        D = div1(c, d, v)
        F = saturate(c, F, D, v)
        P = div2(c, D, v)
        U = h1(c, P)
    reg, finish = bm_opt.mainstage(c, U, v, F, coeff, taps=taps, fmask=fmask, drop_bit0=drop_bit0)
    undo = c.rev(c.ops)
    ledger = endpoint_opt.endpoint(c, F, v, reg, coeff, unscale_masks=cfg["unscale_masks"])
    finish()
    stages = c.summary()
    c.ops.extend(undo)
    return c, coeff, dict(
        variant="root",
        stages=stages,
        endpoint=ledger,
        estimate=c.toffolis_exp(),
        peak=c.peak,
        fmask=fmask,
        margin_witness=coeff["margin"],
        charge_witness=coeff["charge"],
    )


def sample_ksim_multiseed(c, coeff, seeds=(42, 101, 202, 303, 404, 505), n_rand=4096):
    """Multi-seed randomized-HMR K.Sim verification covering ALL x=1..2048 + WITNESS + random samples."""
    taps = coeff["taps"]
    fmask = int(coeff["fmask"])
    for sd in seeds:
        rng = np.random.default_rng(sd)
        x = np.unique(
            np.concatenate(
                [
                    np.arange(1, 2049, dtype=np.int64),
                    np.array(coeff.get("witness", []), dtype=np.int64) if coeff.get("witness") else np.array([], dtype=np.int64),
                    rng.integers(2049, N_DOMAIN + 1, n_rand, dtype=np.int64),
                ]
            )
        )
        k, q, p, _, _ = adjust_pre_div2(x)
        u = 2 * p + correction()[(p >> 7) + 2048]
        y, _ = bm_opt.adjusted(q, u, k, taps=taps)
        w = endpoint_opt.observable(y, k, fmask=fmask)
        s = K.Sim(len(x), 36, seed=sd)
        s.set_word(range(22), x)
        start = s.q.copy()
        s.run(c.ops)
        assert np.array_equal(start, s.q), f"K.Sim seed={sd} state mismatch"
        assert int(np.sum(s.q[22:])) == 0, f"K.Sim seed={sd} dirty scratch"
        expected = np.zeros(len(x), np.uint64)
        for i in range(36):
            delta = coeff["delta"][i] if i < 33 else 0
            expected += np.uint64(1 << (28 + i)) * ((w >> i) & 1).astype(np.uint64)
            if i < 33:
                expected += np.asarray(((w >> i) & 1) * delta, dtype=np.uint64)
        expected += np.uint64(coeff["bias"] % (1 << 64))
        expected += offset(x).astype(np.uint64) << 61
        diff = (s.ang + (s.sign.astype(np.uint64) << 63) - expected).view(np.int64)
        assert not np.any(diff), f"K.Sim seed={sd} phase mismatch count={int(np.count_nonzero(diff))}"
    return dict(seeds=list(seeds), n_per_seed=int(len(x)), passed=True)


def verify_full_domain_bitsim(kmx_path, batch_size=393216):
    """Exhaustive 3,133,452-input QHDL BitSim verification (exact phase margin + state + scratch)
    plus multi-seed randomized-HMR BitSim check."""
    ops, _, xq = B.parse_kmx(kmx_path)
    target_all, tol_all = B.invsqrt_reference()
    min_margin = 1 << 62
    worst_x = -1
    max_ratio = 0.0
    failures = 0
    coverage = 0
    t0 = time.time()
    for lo in range(1, N_DOMAIN + 1, batch_size):
        hi = min(lo + batch_size, N_DOMAIN + 1)
        rows = np.arange(lo, hi, dtype=np.int64)
        s = B.BitSim(ops, rows=rows, num_qubits=36, x_qubits=xq, outcome="zero")
        s.run()
        assert s.x_restored(), f"x_restored failed on [{lo}, {hi})"
        assert s.scratch_clean(), f"scratch_clean failed on [{lo}, {hi})"
        ph = s.phase_units()
        t_ref = target_all[lo - 1 : hi - 1]
        tol_ref = tol_all[lo - 1 : hi - 1].astype(np.int64)
        diff = (ph - t_ref).view(np.int64)
        err = np.abs(diff)
        sl = tol_ref - err
        m_b = int(sl.min())
        if m_b < min_margin:
            min_margin = m_b
            worst_x = int(rows[int(sl.argmin())])
        r_b = float((err / tol_ref).max())
        if r_b > max_ratio:
            max_ratio = r_b
        failures += int(np.sum(sl <= 0))
        coverage += len(rows)
        del s
    assert coverage == N_DOMAIN and failures == 0

    # Multi-seed randomized-HMR QHDL BitSim check (6 seeds x 8,192 rows incl. 1..2048!)
    rand_seeds = [42, 101, 202, 303, 404, 505]
    for sd in rand_seeds:
        rng = np.random.default_rng(sd)
        rows = np.unique(
            np.concatenate(
                [
                    np.arange(1, 2049, dtype=np.int64),
                    rng.integers(2049, N_DOMAIN + 1, 6144, dtype=np.int64),
                ]
            )
        )
        s = B.BitSim(ops, rows=rows, num_qubits=36, x_qubits=xq, outcome=sd)
        s.run()
        assert s.x_restored() and s.scratch_clean(), f"BitSim random seed={sd} state/scratch fail"
        ph = s.phase_units()
        t_ref = target_all[rows - 1]
        tol_ref = tol_all[rows - 1].astype(np.int64)
        sl = tol_ref - np.abs((ph - t_ref).view(np.int64))
        assert int(sl.min()) >= min_margin, f"BitSim random seed={sd} margin drop: {int(sl.min())}"
        del s

    return dict(
        domain=coverage,
        qubits=36,
        failures=failures,
        margin=min_margin,
        worst_x=worst_x,
        max_ratio=max_ratio,
        x_restored=True,
        scratch_clean=True,
        random_hmr_bitsim_seeds=rand_seeds,
        random_hmr_bitsim_passed=True,
        kmx_sha256=sha256_file(kmx_path),
        seconds=round(time.time() - t0, 2),
    )


def verify_all_branches_3m(kmx_path, batch_size=393216):
    """Exhaustive 3,133,452-input symbolic measurement proof over ALL 2^3 = 8 BIT_INVERT branches."""
    t0 = time.time()
    ops, _, _ = B.parse_kmx(kmx_path)
    keys = sorted({o.bit for o in ops if o.code == B.C_BINV})
    assert len(keys) == 3, f"Expected 3 BIT_INVERT keys, got {keys}"
    scenarios = []
    for a in range(1 << len(keys)):
        forced = {b: (a >> i) & 1 for i, b in enumerate(keys)}
        rep = None
        for lo in range(1, N_DOMAIN + 1, batch_size):
            hi = min(lo + batch_size, N_DOMAIN + 1)
            part = branches.proof_batch(kmx_path, np.arange(lo, hi, dtype=np.int64), forced)
            if rep is None:
                rep = part
            else:
                assert all(part[k] == v for k, v in rep.items() if k not in ("domain", "seconds"))
                rep["domain"] += part["domain"]
        assert rep["domain"] == N_DOMAIN and rep["residual_signs"] == 0
        rep.pop("seconds", None)
        scenarios.append(dict(forced=forced, proof=rep))
        print(
            f"  [branches] branch {a+1}/{1<<len(keys)} forced={forced}: "
            f"residual_signs=0, intervals={rep['conditional_intervals']}, "
            f"assignments={rep['assignments_checked']} [{time.time()-t0:.1f}s]",
            flush=True,
        )
    return dict(
        kmx_sha256=sha256_file(kmx_path),
        domain=N_DOMAIN,
        bit_invert_keys=keys,
        branches_checked=len(scenarios),
        residual_signs=0,
        input_restored=True,
        scratch_clean=True,
        seconds=round(time.time() - t0, 2),
        scenarios=scenarios,
    )


def build_and_verify(
    out_dir=HERE / "output",
    config_path=CONFIG_PATH,
    use_certified_affine=True,
    run_full_verify=True,
    run_branches=True,
):
    t0 = time.time()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg = load_config(config_path)

    print("=== 1. Building Q36 m=7 circuit with drop-in backend modules ===", flush=True)
    c, coeff, meta = build_circuit(cfg)
    coeff["witness"] = cfg["witness"]
    print(f"  Stages: {meta['stages']}", flush=True)
    print(f"  Endpoint: {meta['endpoint']}, raw estimate: {meta['estimate']:.2f} T, peak Q={meta['peak']}", flush=True)
    print(f"  Bareiss witness margin: {coeff['margin']:,} (worst_x={coeff['worst_x']}), phase={coeff['charge']:.6f} T", flush=True)

    print("=== 2. Multi-seed randomized-HMR K.Sim verification (6 seeds) ===", flush=True)
    ksim_res = sample_ksim_multiseed(c, coeff)
    print(f"  K.Sim PASS: {ksim_res}", flush=True)

    raw_kmx_text = K.kmx_text(c, list(range(22)))
    raw_path = out / "parent.kmx"
    raw_path.write_text(raw_kmx_text, encoding="ascii", newline="\n")

    lines = raw_kmx_text.splitlines()
    while True:
        nxt = simplify(lines)
        if len(nxt) == len(lines):
            break
        lines = nxt
    simp_path = out / "simplified.kmx"
    simp_path.write_text("\n".join(lines) + "\n", encoding="ascii", newline="\n")
    audit_no_aff = audit_cost.count(simp_path)
    print(f"  After exact simplify (NO affine_erase): expected={audit_no_aff['expected']:.2f} T", flush=True)

    certified_hits = {}
    if use_certified_affine:
        print("=== 3. Finding and 3.13M-certifying affine_erase rewrites ===", flush=True)
        hits = affine_erase.find(lines)
        if hits:
            certified_hits = affine_erase.certify(simp_path, hits)
            assert len(certified_hits) == len(hits)
            lines = affine_erase.rewrite(lines, certified_hits)
            print(f"  Certified {len(certified_hits)} affine rewrites across ALL 3,133,452 inputs!", flush=True)
        else:
            print("  0 affine rewrites found.", flush=True)

    lines, quad_info = clifford.reduce_circuit(lines)
    print(f"  Exact Clifford quadratic reduction: {quad_info}", flush=True)

    kmx_text = "\n".join(lines) + "\n"
    kmx_path = out / "invsqrt.kmx"
    kmx_path.write_text(kmx_text, encoding="ascii", newline="\n")

    kmb_bytes = kmb_encode(kmx_text)
    kmb_path = out / "invsqrt.kmb"
    kmb_path.write_bytes(kmb_bytes)

    cost_data = audit_cost.count(kmx_path)
    kmx_sha = sha256_file(kmx_path)
    kmb_sha = sha256_bytes(kmb_bytes)
    print(
        f"  Emitted invsqrt.kmx ({kmx_sha[:16]}...) & invsqrt.kmb ({len(kmb_bytes)} B, {kmb_sha[:16]}...)",
        flush=True,
    )
    print(
        f"  audit_cost.count: expected={cost_data['expected']:.2f} T, "
        f"direct_t={cost_data['phases'].get('direct_t', 0)}, "
        f"arbitrary={cost_data['phases'].get('arbitrary', 0)} on {cost_data['arbitrary_wires']}",
        flush=True,
    )

    domain_res = None
    if run_full_verify:
        print("=== 4. Exhaustive 3,133,452-input QHDL BitSim verification ===", flush=True)
        domain_res = verify_full_domain_bitsim(kmx_path)
        (out / "domain.json").write_text(json.dumps(domain_res, indent=2) + "\n")
        print(
            f"  BitSim 3.13M PASS: failures=0, margin={domain_res['margin']:,} "
            f"(worst_x={domain_res['worst_x']}), max_ratio={domain_res['max_ratio']:.10f} "
            f"[{domain_res['seconds']}s]",
            flush=True,
        )
        margin_final = domain_res["margin"]
    else:
        margin_final = coeff["margin"]

    rot_eq = phase_charge(margin_final, cost_data["phases"]["arbitrary"])
    direct_t_eq = cost_data["phases"].get("direct_t", 0) / 4.0
    total_t = cost_data["expected"] + rot_eq + direct_t_eq
    expected_score = 36.0 * total_t
    print(
        f"\n  >>> AUDITED Q=36 SCORE = {expected_score:.2f} "
        f"(arith={cost_data['expected']:.2f} T + phase={rot_eq:.6f} T + direct_t={direct_t_eq:.2f} T = {total_t:.6f} T) <<<",
        flush=True,
    )
    print(
        f"  >>> DELTA vs council58/skip (59,755.84): {expected_score - 59755.839933:+.2f} pts ({total_t - 1659.884443:+.6f} T) <<<\n",
        flush=True,
    )

    branch_res = None
    if run_branches:
        print("=== 5. Exhaustive 3,133,452-input ALL BIT_INVERT branch proof ===", flush=True)
        branch_res = verify_all_branches_3m(kmx_path)
        (out / "measurement_proof.json").write_text(json.dumps(branch_res, indent=2) + "\n")
        print(f"  ALL {branch_res['branches_checked']} BIT_INVERT branches PASS (residual_signs=0) [{branch_res['seconds']}s]", flush=True)

    # Save stages.json and results.json
    stages_out = dict(
        Q=36,
        m=7,
        fmask=int(cfg["fmask"]),
        stages=meta["stages"],
        endpoint=meta["endpoint"],
        raw_estimate_toffolis=meta["estimate"],
        simplified_no_affine_toffolis=audit_no_aff["expected"],
        certified_affine_rewrites=len(certified_hits),
        quadratic_rewrites=quad_info,
        expected_toffolis=cost_data["expected"],
        rotation_equivalents=rot_eq,
        direct_t_equivalents=direct_t_eq,
        total_toffolis=total_t,
        expected_score=expected_score,
        baseline_skip_score=59755.839933,
        delta_toffolis_vs_skip=total_t - 1659.884443,
        delta_score_vs_skip=expected_score - 59755.839933,
        margin=margin_final,
        worst_x=domain_res["worst_x"] if domain_res else coeff["worst_x"],
        arbitrary_phase_wires=cost_data["arbitrary_wires"],
        audit_cost=cost_data,
        kmx_sha256=kmx_sha,
        kmb_sha256=kmb_sha,
        kmb_bytes=len(kmb_bytes),
        ksim_multiseed=ksim_res,
        bitsim_3m=domain_res,
        branches_3m=(
            {k: v for k, v in branch_res.items() if k != "scenarios"} if branch_res else None
        ),
        elapsed_seconds=round(time.time() - t0, 2),
    )
    (out / "stages.json").write_text(json.dumps(stages_out, indent=2) + "\n")
    (HERE / "results.json").write_text(json.dumps(stages_out, indent=2) + "\n")
    print(f"Saved {out / 'stages.json'} and {HERE / 'results.json'}", flush=True)
    return stages_out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(CONFIG_PATH))
    ap.add_argument("--out", default=str(HERE / "output"))
    ap.add_argument("--no-affine-erase", action="store_true")
    ap.add_argument("--skip-3m", action="store_true")
    ap.add_argument("--skip-branches", action="store_true")
    args = ap.parse_args()
    build_and_verify(
        out_dir=Path(args.out),
        config_path=Path(args.config),
        use_certified_affine=not args.no_affine_erase,
        run_full_verify=not args.skip_3m,
        run_branches=not args.skip_branches,
    )
