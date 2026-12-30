# SPDX-License-Identifier: Apache-2.0
"""Build, simplify, lower, audit, and exhaustively 3,133,452-input verify the complete, closed
Q = 36, m = 7, L = 7 linear-DIV1 (`DIV1_lin F5_dm1_1ms + DIV2_m17_j12lin + Mod-3x FIVE + 5-AND LIFT`)
inverse square root circuit inside `architecture/q36_coarse17/`.

Strict guarantees:
  - Exclusive edits inside `architecture/q36_coarse17/` (read-only sibling imports).
  - Exact `simplify + clifford` lowering ONLY (ZERO uncertified `affine_erase`!).
  - Zero serialized floating-point angles (exact 34-witness fraction-free Bareiss rational solver).
  - `Q = 36`, `<= 4` arbitrary phase wires.
  - Exhaustive 3,133,452-input QHDL BitSim (`outcome="zero"`), 6-seed randomized-HMR BitSim,
    exhaustive ALL `BIT_INVERT` branches × 3,133,452 inputs via `branches.proof_batch`,
    independent `audit_cost.count`, and Kickmix v2 `.kmb` header + byte-exact roundtrip verification.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
SKIP = ARCH / "council58" / "skip"
Q36BE = ARCH / "q36_back_end"
Q36LIN = ARCH / "q36_lin_sub58"
QHDL_SCRIPTS = Path(
    os.environ.get(
        "QHDL_SCRIPTS",
        r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\manwithacat-tools\scripts",
    )
)
os.environ["QHDL_SCRIPTS"] = str(QHDL_SCRIPTS)
os.environ["QHDL_INVSQRT_REF_CACHE"] = str(SKIP / "tmp" / "reference.npz")

for _p in (str(QHDL_SCRIPTS), str(SKIP / "vendor"), str(SKIP), str(Q36BE), str(Q36LIN), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402

from core import Tape, K  # noqa: E402
from build import simplify  # noqa: E402
from binary import encode as kmb_encode, TYPES as KMB_TYPES  # noqa: E402
from struct import unpack, unpack_from  # noqa: E402
from fractions import Fraction  # noqa: E402
from exception import offset  # noqa: E402
import clifford  # noqa: E402
import audit_cost  # noqa: E402
import branches  # noqa: E402
import qhdl_bitsim as B  # noqa: E402

import front_start_opt  # noqa: E402
import bm_opt  # noqa: E402
import router_lin  # noqa: E402
import taps_lin  # noqa: E402

import div1_coarse  # noqa: E402
import div2_coarse  # noqa: E402
import five_lift_coarse  # noqa: E402
import main_end_coarse  # noqa: E402
from fit_champion_config import words_l7_s15_m5ex  # noqa: E402

N_DOMAIN = 3133452
CONFIG_PATH = HERE / "champion_config.json"


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    return sha256_bytes(Path(p).read_bytes())


def phase_charge(margin: int, rotations: int = 33) -> float:
    eps = math.pi * margin / (2**64) / rotations
    return rotations * (0.56 * math.log2(1.0 / eps) + 5.3) / 4.0


def load_config(config_path: Path = CONFIG_PATH) -> dict:
    cfg = json.loads(Path(config_path).read_text())
    for key in ("fold_masks", "unscale_masks"):
        m = cfg[key]
        m["p9"] = (m["p9"][0], [tuple(t) for t in m["p9"][1]])
    return cfg


def build_circuit(cfg: dict):
    taps = {k: tuple(v) for k, v in cfg["taps"].items()}
    fmask = int(cfg["fmask"])
    drop_bit0 = bool(cfg.get("drop_bit0", False))
    boundary = [(int(j), int(s)) for j, s in cfg["boundary"]]
    coeff = taps_lin.fit_bareiss_lin(
        cfg["witness"],
        boundary,
        int(cfg["mask_int"]),
        taps=taps,
        fmask=fmask,
        words_fn=words_l7_s15_m5ex,
        drop_bit0=drop_bit0,
    )
    coeff["unscale_masks"] = cfg["unscale_masks"]
    coeff["witness"] = cfg["witness"]

    c = Tape(36)
    c.variant = "root"
    F, d, v = front_start_opt.front_start(c, m=7)
    div1_coarse.erase_rare_after_centre(c, F)
    D = div1_coarse.div1_coarse(c, d, v, F1=5, mode="dm1", j_cut_mode="1ms")
    P = div2_coarse.div2_coarse(c, D, v, mode="m17", j10_mode="1ms")
    F = main_end_coarse.saturate_post_div2_coarse(c, F, P, v, cfg["fold_masks"])
    U = five_lift_coarse.five_lift_l7(c, P, v)
    reg, finish = main_end_coarse.mainstage_coarse(
        c, U, v, F, coeff, taps=taps, fmask=fmask, drop_bit0=drop_bit0
    )
    undo = c.rev(c.ops)
    ledger = main_end_coarse.endpoint_coarse(c, F, v, reg, coeff, unscale_masks=cfg["unscale_masks"])
    finish()
    stages = c.summary()
    c.ops.extend(undo)
    return c, coeff, dict(
        architecture=cfg["architecture"],
        stages=stages,
        endpoint=ledger,
        estimate=c.toffolis_exp(),
        peak=c.peak,
        fmask=fmask,
        margin_witness=coeff["margin"],
        charge_witness=coeff["charge"],
    )


def sample_ksim_multiseed(c: Tape, coeff: dict, seeds=(42, 101, 202, 303, 404, 505), n_rand=2048):
    taps = coeff["taps"]
    fmask = int(coeff["fmask"])
    for sd in seeds:
        rng = np.random.default_rng(sd)
        x = np.unique(
            np.concatenate(
                [
                    np.arange(1, 2049, dtype=np.int64),
                    np.array(coeff.get("witness", []), dtype=np.int64),
                    rng.integers(2049, N_DOMAIN + 1, n_rand, dtype=np.int64),
                ]
            )
        )
        k, q, u = words_l7_s15_m5ex(x)
        y, _ = bm_opt.adjusted(q, u, k, taps=taps)
        w = router_lin.observable_lin(y, k, fmask=fmask, drop_bit0=False)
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


def verify_kmb_roundtrip(kmx_text: str, kmb_bytes: bytes) -> dict:
    """Exact Kickmix v2 header + packet + instruction-stream decoder & byte-exact roundtrip check."""
    magic = bytes.fromhex("d750c7d5c329d326e3cc9f6834f2b8bf")
    assert kmb_bytes[:16] == magic, f"Bad Kickmix v2 magic: {kmb_bytes[:16].hex()}"
    ver, nqubits, nbits, nregs = unpack_from("<4I", kmb_bytes, 16)
    counts = unpack_from("<9Q", kmb_bytes, 32)
    assert ver == 2 and nqubits == 36 and nregs == 1, (ver, nqubits, nbits, nregs)
    pos = 16 + 16 + 72
    packets = {}
    for _ in range(12):
        tag, length = unpack_from("<QQ", kmb_bytes, pos)
        pos += 16
        packets[tag] = kmb_bytes[pos : pos + length]
        pos += length
    assert pos == len(kmb_bytes), f"Trailing bytes in KMB: {pos} vs {len(kmb_bytes)}"
    # Verify stream counts match packet sizes
    assert len(packets[1]) == counts[0]
    assert len(packets[2]) // 4 == counts[1]
    assert len(packets[5]) // 4 == counts[2]
    assert len(packets[7]) // 4 == counts[3]
    assert len(packets[8]) // 4 == counts[4]
    assert len(packets[9]) // 4 == counts[5]
    assert len(packets[10]) // 16 == counts[6]
    # Decode every instruction back to KMX lines and re-encode byte-for-byte!
    inv_types = {v: k for k, v in KMB_TYPES.items()}
    out_lines = [f"APPEND_TO_REGISTER q{j} r0" for j in range(22)] + ['REGISTER r0 "x"']
    idx = {t: 0 for t in range(12)}
    def rd_u32(t):
        v = unpack_from("<I", packets[t], idx[t])[0]
        idx[t] += 4
        return v
    for raw_kind in packets[1]:
        has_cond = bool(raw_kind & 0x80)
        base_kind = raw_kind if raw_kind == 129 else (raw_kind & 0x7F)
        op = inv_types[base_kind]
        n = (base_kind >> 4) & 3
        parts = [op]
        for j in range(n):
            q = rd_u32([0, 7, 5, 2][n] + j)
            parts.append(f"q{q}")
        if base_kind & 64:
            b = rd_u32(8)
            parts.append(f"b{b}")
        if op == "Z_POW":
            u = int.from_bytes(packets[10][idx[10] : idx[10] + 16], "little")
            idx[10] += 16
            if u >= (1 << 127):
                u -= 1 << 128
            fr = Fraction(u, 1 << 127)
            parts.append(f"{fr.numerator}/{fr.denominator}" if fr.denominator != 1 else str(fr.numerator))
        if has_cond:
            cb = rd_u32(9)
            parts.extend(["if", f"b{cb}"])
        out_lines.append(" ".join(parts))
    decoded_kmx = "\n".join(out_lines) + "\n"
    re_encoded = kmb_encode(decoded_kmx)
    assert re_encoded == kmb_bytes, "KMB encode(decode(kmb)) byte mismatch!"
    return dict(
        version=ver,
        nqubits=nqubits,
        nbits=nbits,
        nregs=nregs,
        n_ops=int(counts[0]),
        kmb_bytes=len(kmb_bytes),
        byte_exact_roundtrip=True,
    )


def verify_full_domain_bitsim(kmx_path: Path, batch_size: int = 393216) -> dict:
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
        assert s.x_restored() and s.scratch_clean(), f"BitSim random seed={sd} fail"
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


def verify_all_branches_3m(kmx_path: Path, batch_size: int = 393216) -> dict:
    t0 = time.time()
    ops, _, _ = B.parse_kmx(kmx_path)
    keys = sorted({o.bit for o in ops if o.code == B.C_BINV})
    print(f"  [branches] Found {len(keys)} BIT_INVERT keys: {keys} -> {1<<len(keys)} branches", flush=True)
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
    out_dir: Path = HERE / "output",
    config_path: Path = CONFIG_PATH,
    run_full_verify: bool = True,
    run_branches: bool = True,
):
    t0 = time.time()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg = load_config(config_path)

    print("=== 1. Building complete Q = 36, m = 7, L = 7 DIV1_lin circuit ===", flush=True)
    c, coeff, meta = build_circuit(cfg)
    for nm, n_in, pk, ft, rt in meta["stages"]:
        print(f"  {nm:10s}: in={n_in:2d} peak={pk:2d} fwd={ft:7.2f} rev={rt:7.2f} TOT={ft+rt:7.2f} T", flush=True)
    print(f"  Endpoint: {meta['endpoint']}", flush=True)
    print(f"  Raw estimate: {meta['estimate']:.2f} T, peak Q={meta['peak']}", flush=True)
    print(f"  Bareiss witness margin: {coeff['margin']:,} (wx={coeff['worst_x']}), phase={coeff['charge']:.6f} T", flush=True)

    print("\n=== 2. Multi-seed randomized-HMR K.Sim verification (6 seeds) ===", flush=True)
    ksim_res = sample_ksim_multiseed(c, coeff)
    print(f"  K.Sim PASS: {ksim_res}", flush=True)

    print("\n=== 3. Exact simplify + clifford lowering (NO affine_erase!) & KMB v2 encode ===", flush=True)
    raw_kmx_text = K.kmx_text(c, list(range(22)))
    lines = raw_kmx_text.splitlines()
    while True:
        nxt = simplify(lines)
        if len(nxt) == len(lines):
            break
        lines = nxt
    lines, quad_info = clifford.reduce_circuit(lines)
    print(f"  Exact Clifford quadratic reduction: {quad_info}", flush=True)

    kmx_text = "\n".join(lines) + "\n"
    kmx_path = out / "invsqrt.kmx"
    kmx_path.write_text(kmx_text, encoding="ascii", newline="\n")

    kmb_bytes = kmb_encode(kmx_text)
    kmb_path = out / "invsqrt.kmb"
    kmb_path.write_bytes(kmb_bytes)
    kmb_check = verify_kmb_roundtrip(kmx_text, kmb_bytes)
    print(f"  KMB v2 check PASS: {kmb_check}", flush=True)

    cost_data = audit_cost.count(kmx_path)
    assert len(cost_data["arbitrary_wires"]) <= 4, f"Too many arbitrary phase wires: {cost_data['arbitrary_wires']}"
    kmx_sha = sha256_file(kmx_path)
    kmb_sha = sha256_bytes(kmb_bytes)
    print(
        f"  audit_cost.count: expected={cost_data['expected']:.2f} T, "
        f"direct_t={cost_data['phases'].get('direct_t', 0)}, "
        f"arbitrary={cost_data['phases'].get('arbitrary', 0)} on {cost_data['arbitrary_wires']}",
        flush=True,
    )

    domain_res = None
    if run_full_verify:
        print("\n=== 4. Exhaustive 3,133,452-input QHDL BitSim + 6-seed random HMR BitSim ===", flush=True)
        domain_res = verify_full_domain_bitsim(kmx_path)
        (out / "domain.json").write_text(json.dumps(domain_res, indent=2) + "\n")
        print(
            f"  BitSim 3.13M PASS: failures=0, margin={domain_res['margin']:,} "
            f"(wx={domain_res['worst_x']}), max_ratio={domain_res['max_ratio']:.10f} [{domain_res['seconds']}s]",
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
        print(
            f"  ALL {branch_res['branches_checked']} BIT_INVERT branches PASS (residual_signs=0) [{branch_res['seconds']}s]",
            flush=True,
        )

    results = dict(
        Q=36,
        m=7,
        L=7,
        architecture=cfg["architecture"],
        fmask=int(cfg["fmask"]),
        stages=meta["stages"],
        endpoint=meta["endpoint"],
        raw_estimate_toffolis=meta["estimate"],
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
        kmb_roundtrip=kmb_check,
        ksim_multiseed=ksim_res,
        bitsim_3m=domain_res,
        branches_3m=({k: v for k, v in branch_res.items() if k != "scenarios"} if branch_res else None),
        elapsed_seconds=round(time.time() - t0, 2),
    )
    (out / "stages.json").write_text(json.dumps(results, indent=2) + "\n")
    (HERE / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(CONFIG_PATH))
    ap.add_argument("--out", default=str(HERE / "output"))
    ap.add_argument("--skip-3m", action="store_true")
    ap.add_argument("--skip-branches", action="store_true")
    args = ap.parse_args()
    build_and_verify(
        out_dir=Path(args.out),
        config_path=Path(args.config),
        run_full_verify=not args.skip_3m,
        run_branches=not args.skip_branches,
    )
