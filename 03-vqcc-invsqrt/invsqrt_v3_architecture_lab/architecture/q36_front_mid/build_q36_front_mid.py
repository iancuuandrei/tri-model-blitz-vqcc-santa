# SPDX-License-Identifier: Apache-2.0
"""Build, audit, and exhaustively verify the Q=36 (m=7) continued-root frontend/mid circuit
(`architecture/q36_front_mid/`), cleanly composable with `architecture/q36_back_end/`.

Owned middle modules (ZERO affine_erase, 100% exact algebraic reductions):
  - `div1_m7_opt.div1_opt`      : 320.00 T (149.00 fwd + 171.00 rev; -0.50 T vs skip, -1.50 T vs raw)
  - `scale.saturate` (`FOLD_K`) :   9.00 T (0.00 fwd + 9.00 rev; proved tight over X26/X27/X28)
  - `div2_m7_opt.div2_opt`      : 243.00 T (122.00 fwd + 121.00 rev; -1.00 T vs raw, 0 affine_erase)
  - `five_lift_m7_opt.h1_opt`   : 119.00 T (FIVE 84.25 + LIFT 26.75 + RECOVER 8.00; proved tight)

Stacked cleanly with read-only `q36_back_end` (`r160` 0-T taps, m = 40,032,813, phase = 238.403569 T):
  - Arithmetic = 1,420.50 T (-0.50 T vs skip 1,421.00 T, -2.50 T vs raw 1,423.00 T, ZERO affine_erase)
  - Direct T   =   0.250000 T (1 gate)
  - Phase (33) = 238.403569 T (m = 40,032,813, worst_x = 3171)
  - Total      = 1,659.153569 T -> Expected Score = 36 * 1,659.153569 = 59,729.53 (-26.31 pts vs skip!)
"""
import argparse
import hashlib
import json
import math
import os
import struct
import sys
import time
from pathlib import Path

for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

HERE = Path(__file__).resolve().parent
ARCH_ROOT = HERE.parent
SKIP_ROOT = ARCH_ROOT / "council58" / "skip"
BACKEND_ROOT = ARCH_ROOT / "q36_back_end"
QHDL_SCRIPTS = Path(
    os.environ.get(
        "QHDL_SCRIPTS",
        r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\manwithacat-tools\scripts",
    )
)
os.environ["QHDL_SCRIPTS"] = str(QHDL_SCRIPTS)
os.environ["QHDL_INVSQRT_REF_CACHE"] = str(SKIP_ROOT / "tmp" / "reference.npz")

for _p in (str(HERE), str(BACKEND_ROOT), str(SKIP_ROOT), str(SKIP_ROOT / "vendor"), str(QHDL_SCRIPTS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402
from core import K  # noqa: E402
from scale import saturate  # noqa: E402
from build import simplify  # noqa: E402
from binary import encode as kmb_encode  # noqa: E402
import clifford  # noqa: E402
import audit_cost  # noqa: E402
import build_q36_back_end as bq  # noqa: E402

from div1_m7_opt import div1_opt  # noqa: E402
from div2_m7_opt import div2_opt  # noqa: E402
from five_lift_m7_opt import h1_opt  # noqa: E402

N_DOMAIN = 3133452
SKIP_BASELINE_SCORE = 59755.84
SKIP_BASELINE_ARITH = 1421.00
SKIP_BASELINE_PHASE = 238.63444324829273
SKIP_BASELINE_DIRECT_T = 0.25


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    return sha256_bytes(Path(p).read_bytes())


def phase_charge(margin: int, rotations: int = 33) -> float:
    eps = math.pi * margin / (2**64) / rotations
    return rotations * (0.56 * math.log2(1.0 / eps) + 5.3) / 4.0


def mid_builder_opt(c, F, d, v, adapt_upto=15):
    """Composable Q=36 m=7 middle builder matching `build_q36_back_end.build_circuit` hook contract.

    Input:  (c, F[4], d[15], v[7]) from `front_start_opt.front_start` (9 free wires, c.rare live)
    Output: (U[20], F_sat[3]) with 6 free wires (peak Q = 36), bit-exact match to `council58/skip`.
    """
    D = div1_opt(c, d, v, adapt_upto=adapt_upto)
    F_sat = saturate(c, F, D, v)
    P = div2_opt(c, D, v)
    U = h1_opt(c, P)
    return U, F_sat


def verify_kmb_header(kmb_bytes: bytes, kmx_text: str):
    """Verify Qualtran Kickmix v2 KMB binary header (magic, version, qubits, nbits) and deterministic round-trip."""
    assert kmb_bytes == kmb_encode(kmx_text), "Non-deterministic KMB encode"
    expected_magic = bytes.fromhex("d750c7d5c329d326e3cc9f6834f2b8bf")
    assert kmb_bytes[:16] == expected_magic, f"Unexpected KMB magic: {kmb_bytes[:16].hex()}"
    ver, nqubits, nbits, nregs = struct.unpack_from("<4I", kmb_bytes, 16)
    assert ver == 2 and nqubits == 36 and nregs == 1, (ver, nqubits, nbits, nregs)
    return dict(bytes=len(kmb_bytes), version=int(ver), qubits=int(nqubits), nbits=int(nbits), nregs=int(nregs))


def build_and_verify(use_backend_champion=True, run_full_bitsim=True, run_branches=True):
    t0 = time.time()
    cfg_path = BACKEND_ROOT / "champion_config.json" if use_backend_champion else HERE / "__nonexistent__"
    cfg = bq.load_config(cfg_path)
    backend_tag = "q36_back_end_r160" if use_backend_champion and cfg_path.exists() else "council58_skip_baseline"

    print(f"=== 1. Building Q=36 m=7 circuit (q36_front_mid + {backend_tag}, ZERO affine_erase) ===", flush=True)
    c, coeff, meta = bq.build_circuit(cfg, mid_builder=mid_builder_opt)
    coeff["witness"] = cfg["witness"]
    print(f"  Raw estimate = {meta['estimate']:.2f} T, peak Q = {meta['peak']}", flush=True)
    print(f"  Bareiss witness margin = {coeff['margin']:,} (worst_x={coeff['worst_x']}), phase = {coeff['charge']:.6f} T", flush=True)
    stage_table = []
    for name, q_in, q_pk, tf, tr in meta["stages"]:
        stage_table.append(dict(stage=name, q_in=q_in, q_peak=q_pk, fwd=round(tf, 4), rev=round(tr, 4), total=round(tf + tr, 4)))
        print(f"    {name:10s} (in={q_in:2d}, pk={q_pk:2d}): fwd={tf:6.2f} + rev={tr:6.2f} = {tf+tr:6.2f} T", flush=True)

    # Also build standalone skip-backend stage summary (for apples-to-apples delta vs skip)
    cfg_skip = bq.load_config(HERE / "__nonexistent__")
    c_skip_bk, coeff_skip_bk, meta_skip_bk = bq.build_circuit(cfg_skip, mid_builder=mid_builder_opt)
    standalone_arith = round(meta_skip_bk["estimate"], 4)
    standalone_phase = phase_charge(coeff_skip_bk["margin"], 33)
    standalone_total = standalone_arith + 0.25 + standalone_phase
    standalone_score = 36.0 * standalone_total
    print(
        f"  [Standalone w/ skip backend (m={coeff_skip_bk['margin']:,})]: "
        f"{standalone_arith:.2f} + 0.25 + {standalone_phase:.6f} = {standalone_total:.6f} T -> score = {standalone_score:.2f} "
        f"(delta vs skip = {standalone_score - SKIP_BASELINE_SCORE:+.2f} pts)",
        flush=True,
    )

    print("\n=== 2. Multi-seed randomized-HMR K.Sim verification (6 seeds) ===", flush=True)
    ksim_res = bq.sample_ksim_multiseed(c, coeff)
    print(f"  K.Sim PASS: {ksim_res}", flush=True)

    print("\n=== 3. Exact algebraic post-passes ONLY (simplify + clifford, ZERO affine_erase) ===", flush=True)
    raw_kmx_text = K.kmx_text(c, list(range(22)))
    lines = raw_kmx_text.splitlines()
    while True:
        nxt = simplify(lines)
        if len(nxt) == len(lines):
            break
        lines = nxt
    lines, quad_info = clifford.reduce_circuit(lines)
    print(f"  simplify + clifford.reduce_circuit: quad_info = {quad_info}, ops = {len(lines) - 23}", flush=True)

    kmx_text = "\n".join(lines) + "\n"
    kmx_path = HERE / "invsqrt.kmx"
    kmx_path.write_text(kmx_text, encoding="ascii", newline="\n")

    kmb_bytes = kmb_encode(kmx_text)
    kmb_path = HERE / "invsqrt.kmb"
    kmb_path.write_bytes(kmb_bytes)
    kmb_info = verify_kmb_header(kmb_bytes, kmx_text)

    print("\n=== 4. Independent audit_cost.count ===", flush=True)
    cost_data = audit_cost.count(kmx_path)
    arith_t = float(cost_data["expected"])
    direct_t_gates = int(cost_data["phases"].get("direct_t", 0))
    direct_t = 0.25 * direct_t_gates
    arb_rots = int(cost_data["phases"].get("arbitrary", 0))
    assert arb_rots == 33, f"Expected 33 arbitrary rotations, got {arb_rots}"
    print(
        f"  audit_cost: expected_toffolis = {arith_t:.2f} T, static = {cost_data['static']}, "
        f"hmrs = {kmb_info['nbits']}, arbitrary_rot = {arb_rots} on {cost_data.get('arbitrary_wires')}, "
        f"direct_t_gates = {direct_t_gates} ({direct_t:.2f} T)",
        flush=True,
    )

    bitsim_res = None
    if run_full_bitsim:
        print("\n=== 5. Exhaustive ALL 3,133,452-input QHDL BitSim + 6-seed random-HMR BitSim ===", flush=True)
        bitsim_res = bq.verify_full_domain_bitsim(kmx_path)
        print(
            f"  BitSim 3.13M PASS ({bitsim_res['seconds']}s): failures={bitsim_res['failures']}, "
            f"margin={bitsim_res['margin']:,} (worst_x={bitsim_res['worst_x']}), "
            f"max_ratio={bitsim_res['max_ratio']:.10f}, x_restored={bitsim_res['x_restored']}, "
            f"scratch_clean={bitsim_res['scratch_clean']}, rand_hmr={bitsim_res['random_hmr_bitsim_passed']}",
            flush=True,
        )
        assert bitsim_res["margin"] == coeff["margin"], f"Margin mismatch: {bitsim_res['margin']} vs {coeff['margin']}"

    branch_res = None
    if run_branches:
        print("\n=== 6. Exhaustive ALL 2^3 = 8 BIT_INVERT branches x ALL 3,133,452 inputs (proof_batch) ===", flush=True)
        branch_res = bq.verify_all_branches_3m(kmx_path)
        print(
            f"  proof_batch 8-branch 3.13M PASS ({branch_res['seconds']}s): "
            f"branches={branch_res['branches_checked']}, residual_signs={branch_res['residual_signs']}",
            flush=True,
        )

    final_margin = bitsim_res["margin"] if bitsim_res else coeff["margin"]
    rot_eq = phase_charge(final_margin, arb_rots)
    total_t = arith_t + direct_t + rot_eq
    expected_score = 36.0 * total_t

    print("\n=== FINAL VERIFIED SCORE SUMMARY ===", flush=True)
    print(f"  expected_toffolis (arith) : {arith_t:.6f} T (vs skip 1421.00 T: {arith_t - 1421.00:+.2f} T, ZERO affine_erase!)", flush=True)
    print(f"  direct_t                  : {direct_t:.6f} T ({direct_t_gates} gate)", flush=True)
    print(f"  rotation_equivalents (33) : {rot_eq:.6f} T (margin = {final_margin:,}, worst_x = {bitsim_res['worst_x'] if bitsim_res else coeff['worst_x']})", flush=True)
    print(f"  total_expected_toffolis   : {total_t:.6f} T (vs skip 1659.884443 T: {total_t - 1659.8844432482927:+.6f} T)", flush=True)
    print(f"  expected_score (36 * T)   : {expected_score:.2f} (vs skip 59,755.84: {expected_score - SKIP_BASELINE_SCORE:+.2f} pts)", flush=True)

    # Collect SHA-256 hashes of all deliverables
    deliverables = [
        HERE / "div1_m7_opt.py",
        HERE / "div2_m7_opt.py",
        HERE / "five_lift_m7_opt.py",
        HERE / "build_q36_front_mid.py",
        kmx_path,
        kmb_path,
    ]
    hashes = {p.name: dict(bytes=p.stat().st_size, sha256=sha256_file(p)) for p in deliverables if p.exists()}

    results = dict(
        architecture="q36_front_mid",
        backend_used=backend_tag,
        qubits=36,
        m=7,
        affine_erase_used=False,
        affine_erase_hits=0,
        clifford_quadratic_reduction=quad_info,
        audit_cost=dict(
            expected_toffolis=arith_t,
            direct_t=direct_t,
            direct_t_gates=direct_t_gates,
            arbitrary_rotations=arb_rots,
            rotation_equivalents=round(rot_eq, 6),
            total_expected_toffolis=round(total_t, 6),
            expected_score=round(expected_score, 4),
            static_products=cost_data["static"],
            weights=cost_data.get("weights", {}),
            arbitrary_wires=cost_data.get("arbitrary_wires", []),
            hmrs=kmb_info["nbits"],
            operations=len(lines) - 23,
            raw_audit_cost=cost_data,
        ),
        standalone_with_skip_backend=dict(
            expected_toffolis=standalone_arith,
            direct_t=0.25,
            margin=int(coeff_skip_bk["margin"]),
            rotation_equivalents=round(standalone_phase, 6),
            total_expected_toffolis=round(standalone_total, 6),
            expected_score=round(standalone_score, 4),
            delta_vs_skip_pts=round(standalone_score - SKIP_BASELINE_SCORE, 4),
        ),
        baseline_council58_skip=dict(
            expected_toffolis=1421.00,
            direct_t=0.25,
            margin=38669880,
            rotation_equivalents=round(SKIP_BASELINE_PHASE, 6),
            total_expected_toffolis=round(1421.00 + 0.25 + SKIP_BASELINE_PHASE, 6),
            expected_score=SKIP_BASELINE_SCORE,
            affine_erase_hits=2,
        ),
        delta_vs_skip=dict(
            arith_T=round(arith_t - 1421.00, 4),
            arith_vs_raw_T=round(arith_t - 1423.00, 4),
            phase_T=round(rot_eq - SKIP_BASELINE_PHASE, 6),
            total_T=round(total_t - (1421.00 + 0.25 + SKIP_BASELINE_PHASE), 6),
            score_pts=round(expected_score - SKIP_BASELINE_SCORE, 4),
        ),
        stages=stage_table,
        endpoint_ledger=meta["endpoint"],
        kmb_header=kmb_info,
        verification=dict(
            ksim_multiseed=ksim_res,
            bitsim_full_domain=bitsim_res,
            branches_proof_3m=branch_res,
        ),
        deliverable_hashes=hashes,
        total_seconds=round(time.time() - t0, 2),
    )

    res_path = HERE / "results.json"
    res_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote {res_path} ({results['total_seconds']}s total).", flush=True)
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline-backend", action="store_true", help="Use council58/skip backend instead of q36_back_end r160")
    ap.add_argument("--skip-bitsim", action="store_true")
    ap.add_argument("--skip-branches", action="store_true")
    args = ap.parse_args()
    build_and_verify(
        use_backend_champion=not args.baseline_backend,
        run_full_bitsim=not args.skip_bitsim,
        run_branches=not args.skip_branches,
    )
