# SPDX-License-Identifier: Apache-2.0
"""Build, audit, and exhaustively verify the complete Q = 36, m = 7 inverse square root circuit
stitching our drop-in `front_start_q36.py` (U7 5.75-T rev NORM + cp-free ROOT/CENTRE peaking at 34Q/35Q)
onto `q36_front_mid + q36_back_end + router_opt (100.00 T)` (monkeypatching in memory ONLY!).

Runs ALL 5 mandatory exhaustive 3,133,452-input verifications with ZERO `affine_erase`:
  1. Independent `audit_cost.count`
  2. 6-seed randomized-HMR `K.Sim`
  3. Full 3,133,452-input QHDL `BitSim` + 6-seed random-HMR `BitSim`
  4. All 2^3 = 8 `BIT_INVERT` branches x all 3,133,452 inputs via `branches.proof_batch` (`residual_signs = 0`)
  5. KMB v2 deterministic binary roundtrip & header check.
"""
from __future__ import annotations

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
FRONT_MID_ROOT = ARCH_ROOT / "q36_front_mid"
ROUTER_OPT_ROOT = ARCH_ROOT / "router_opt"
OUT_DIR = HERE / "output"
OUT_DIR.mkdir(exist_ok=True)

QHDL_SCRIPTS = Path(
    os.environ.get(
        "QHDL_SCRIPTS",
        r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\manwithacat-tools\scripts",
    )
)
os.environ["QHDL_SCRIPTS"] = str(QHDL_SCRIPTS)
os.environ["QHDL_INVSQRT_REF_CACHE"] = str(SKIP_ROOT / "tmp" / "reference.npz")

for _p in (
    str(HERE),
    str(ROUTER_OPT_ROOT),
    str(FRONT_MID_ROOT),
    str(BACKEND_ROOT),
    str(SKIP_ROOT),
    str(SKIP_ROOT / "vendor"),
    str(QHDL_SCRIPTS),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from core import K  # noqa: E402
from build import simplify  # noqa: E402
from binary import encode as kmb_encode  # noqa: E402
import clifford  # noqa: E402
import audit_cost  # noqa: E402
import front_start_opt  # noqa: E402
import endpoint_opt  # noqa: E402
import build_q36_back_end as bq  # noqa: E402
import build_q36_front_mid as fm  # noqa: E402
import router_opt  # noqa: E402
import front_start_q36  # noqa: E402


def sha256_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def phase_charge(margin: int, rotations: int = 33) -> float:
    eps = math.pi * margin / (2**64) / rotations
    return rotations * (0.56 * math.log2(1.0 / eps) + 5.3) / 4.0


def verify_kmb_header(kmb_bytes: bytes, kmx_text: str):
    assert kmb_bytes == kmb_encode(kmx_text), "Non-deterministic KMB encode"
    expected_magic = bytes.fromhex("d750c7d5c329d326e3cc9f6834f2b8bf")
    assert kmb_bytes[:16] == expected_magic
    ver, nqubits, nbits, nregs = struct.unpack_from("<4I", kmb_bytes, 16)
    assert ver == 2 and nqubits == 36 and nregs == 1, (ver, nqubits, nbits, nregs)
    return dict(bytes=len(kmb_bytes), version=int(ver), qubits=int(nqubits), nbits=int(nbits), nregs=int(nregs))


def main():
    t0 = time.time()
    cfg = bq.load_config(BACKEND_ROOT / "champion_config.json")

    print("=== 1. Building Q = 36 m = 7 circuit (front_start_q36 + q36_front_mid + q36_back_end + router_opt) ===", flush=True)
    orig_fs = front_start_opt.front_start
    orig_sr = endpoint_opt.skip_route
    front_start_opt.front_start = front_start_q36.front_start
    endpoint_opt.skip_route = lambda c, F, word, coeff, profile=None: router_opt.route_opt(
        c, F, word, coeff, profile=profile, keep_alias=True
    )
    try:
        c, coeff, meta = bq.build_circuit(cfg, mid_builder=fm.mid_builder_opt)
    finally:
        front_start_opt.front_start = orig_fs
        endpoint_opt.skip_route = orig_sr

    coeff["witness"] = cfg["witness"]
    print(f"  Raw estimate = {meta['estimate']:.2f} T, peak Q = {meta['peak']}", flush=True)
    stage_table = []
    for name, q_in, q_pk, tf, tr in meta["stages"]:
        stage_table.append(dict(stage=name, q_in=q_in, q_peak=q_pk, fwd=round(tf, 4), rev=round(tr, 4), total=round(tf + tr, 4)))
        print(f"    {name:10s} (in={q_in:2d}, pk={q_pk:2d}): fwd={tf:6.2f} + rev={tr:6.2f} = {tf+tr:6.2f} T", flush=True)

    print("\n=== 2. 6-seed randomized-HMR K.Sim verification ===", flush=True)
    ksim_res = bq.sample_ksim_multiseed(c, coeff)
    print(f"  K.Sim PASS: {ksim_res}", flush=True)

    print("\n=== 3. Exact algebraic passes ONLY (simplify + clifford.reduce_circuit, ZERO affine_erase) ===", flush=True)
    raw_kmx = K.kmx_text(c, list(range(22)))
    lines = raw_kmx.splitlines()
    while True:
        nxt = simplify(lines)
        if len(nxt) == len(lines):
            break
        lines = nxt
    lines, quad_info = clifford.reduce_circuit(lines)
    n_ops = len(lines) - 23
    print(f"  simplify + clifford: quad_info = {quad_info}, ops = {n_ops}", flush=True)

    kmx_text = "\n".join(lines) + "\n"
    kmx_path = OUT_DIR / "invsqrt.kmx"
    kmx_path.write_text(kmx_text, encoding="ascii", newline="\n")

    kmb_bytes = kmb_encode(kmx_text)
    kmb_path = OUT_DIR / "invsqrt.kmb"
    kmb_path.write_bytes(kmb_bytes)
    kmb_info = verify_kmb_header(kmb_bytes, kmx_text)
    print(f"  KMB v2 roundtrip PASS: {kmb_info}", flush=True)

    print("\n=== 4. Independent audit_cost.count ===", flush=True)
    cost_data = audit_cost.count(kmx_path)
    arith_t = float(cost_data["expected"])
    direct_t_gates = int(cost_data["phases"].get("direct_t", 0))
    direct_t = 0.25 * direct_t_gates
    arb_rots = int(cost_data["phases"].get("arbitrary", 0))
    assert arb_rots == 33 and len(cost_data["arbitrary_wires"]) <= 4
    assert arith_t == 1419.50, f"Expected 1419.50 T, got {arith_t}"
    print(
        f"  audit_cost PASS: expected_toffolis = {arith_t:.2f} T, static = {cost_data['static']}, "
        f"hmrs = {kmb_info['nbits']}, arb_rots = {arb_rots} on {cost_data['arbitrary_wires']}, "
        f"direct_t_gates = {direct_t_gates} ({direct_t:.2f} T)",
        flush=True,
    )

    print("\n=== 5. Exhaustive ALL 3,133,452-input QHDL BitSim + 6-seed random-HMR BitSim ===", flush=True)
    bitsim_res = bq.verify_full_domain_bitsim(kmx_path)
    print(
        f"  BitSim 3.13M PASS ({bitsim_res['seconds']}s): failures={bitsim_res['failures']}, "
        f"margin={bitsim_res['margin']:,} (worst_x={bitsim_res['worst_x']}), "
        f"max_ratio={bitsim_res['max_ratio']:.10f}, x_restored={bitsim_res['x_restored']}, "
        f"scratch_clean={bitsim_res['scratch_clean']}, rand_hmr={bitsim_res['random_hmr_bitsim_passed']}",
        flush=True,
    )
    assert bitsim_res["margin"] == coeff["margin"]

    print("\n=== 6. Exhaustive ALL 2^3 = 8 BIT_INVERT branches x ALL 3,133,452 inputs (proof_batch) ===", flush=True)
    branch_res = bq.verify_all_branches_3m(kmx_path)
    print(
        f"  proof_batch 8-branch 3.13M PASS ({branch_res['seconds']}s): "
        f"branches={branch_res['branches_checked']}, residual_signs={branch_res['residual_signs']}",
        flush=True,
    )
    assert branch_res["residual_signs"] == 0

    final_margin = bitsim_res["margin"]
    rot_eq = phase_charge(final_margin, arb_rots)
    total_t = arith_t + direct_t + rot_eq
    expected_score = 36.0 * total_t

    print("\n=== FINAL INTEGRATED Q = 36 VERIFIED SUMMARY ===", flush=True)
    print(f"  expected_toffolis (arith) : {arith_t:.6f} T", flush=True)
    print(f"  direct_t                  : {direct_t:.6f} T ({direct_t_gates} gate)", flush=True)
    print(f"  rotation_equivalents (33) : {rot_eq:.6f} T (margin = {final_margin:,})", flush=True)
    print(f"  total_expected_toffolis   : {total_t:.6f} T", flush=True)
    print(f"  expected_score (36 * T)   : {expected_score:.4f}", flush=True)
    print(f"  circuit ops               : {n_ops} (router_opt baseline was 22,570 -> check delta!)", flush=True)

    # Load standalone unit test results if available
    unit_path = HERE / "unit_test_results.json"
    unit_res = json.loads(unit_path.read_text(encoding="utf-8")) if unit_path.exists() else None

    deliverables = [
        HERE / "front_start_q36.py",
        HERE / "front_start_q35.py",
        HERE / "test_front_starts.py",
        HERE / "build_q36_norm_root_opt.py",
        kmx_path,
        kmb_path,
    ]
    hashes = {
        str(p.relative_to(HERE)).replace("\\", "/"): dict(bytes=p.stat().st_size, sha256=sha256_file(p))
        for p in deliverables
        if p.exists()
    }

    results = dict(
        architecture="norm_root_opt",
        unit_tests=unit_res,
        q36_integrated=dict(
            qubits=36,
            m=7,
            affine_erase_used=False,
            ops=n_ops,
            clifford_quadratic_reduction=quad_info,
            expected_toffolis=arith_t,
            direct_t=direct_t,
            direct_t_gates=direct_t_gates,
            arbitrary_rotations=arb_rots,
            arbitrary_wires=cost_data["arbitrary_wires"],
            margin=final_margin,
            worst_x=bitsim_res["worst_x"],
            rotation_equivalents=round(rot_eq, 6),
            total_expected_toffolis=round(total_t, 6),
            expected_score=round(expected_score, 4),
            stages=stage_table,
            endpoint_ledger=meta["endpoint"],
            kmb_header=kmb_info,
            audit_cost=cost_data,
            ksim_multiseed=ksim_res,
            bitsim_full_domain=bitsim_res,
            branches_proof_3m={k: v for k, v in branch_res.items() if k != "scenarios"},
        ),
        deliverable_hashes=hashes,
        total_seconds=round(time.time() - t0, 2),
    )
    res_path = HERE / "results.json"
    res_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote {res_path} ({results['total_seconds']}s total).", flush=True)


if __name__ == "__main__":
    main()
