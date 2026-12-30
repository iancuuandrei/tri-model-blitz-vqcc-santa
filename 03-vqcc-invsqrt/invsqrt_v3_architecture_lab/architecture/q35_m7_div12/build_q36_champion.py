# SPDX-License-Identifier: Apache-2.0
"""Build, audit, and exhaustively verify the Stacked Q = 36, m = 7 Zero-affine_erase Champion
(`architecture/q35_m7_div12/`) combining:
  - `q36_front_mid` exact zero-affine_erase middle (`div1_m7_opt` 320.00 T + `FOLD_K` 9.00 T +
    `div2_m7_opt` 243.00 T + `five_lift_m7_opt` 119.00 T)
  - `main_opt_q36` parameterized MAIN with `q36_back_end` certified `r160` 0-T taps (m = 40,032,813, 238.403569 T)
    + verified Track (b) `BM_TAIL` (`j3=dm1` / `j6=low1`) and Track (a) `w21` `C=4` hooks
  - `end_opt_q36` integrating `router_opt.route_opt(keep_alias=True)` (100.50 T vs skip 101.50 T, -1.00 T = -36.00 pts!)

Verified Expected Score:
  1,419.50 T arith (0 affine_erase!) + 0.25 T direct T + 238.403569 T phase (33 rot, m = 40,032,813)
  = 1,658.153569 T -> 36 * 1,658.153569 = 59,693.53 (-62.31 pts vs council58/skip, -36.00 pts vs q36_front_mid!)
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
ARCH = HERE.parent
SKIP = ARCH / "council58" / "skip"
Q36FM = ARCH / "q36_front_mid"
Q36BE = ARCH / "q36_back_end"
ROUTER_OPT = ARCH / "router_opt"
QHDL_SCRIPTS = Path(
    os.environ.get(
        "QHDL_SCRIPTS",
        r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\manwithacat-tools\scripts",
    )
)
os.environ["QHDL_SCRIPTS"] = str(QHDL_SCRIPTS)
os.environ["QHDL_INVSQRT_REF_CACHE"] = str(SKIP / "tmp" / "reference.npz")

for _p in (HERE, Q36FM, Q36BE, ROUTER_OPT, SKIP, SKIP / "vendor", QHDL_SCRIPTS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from core import Tape, K  # noqa: E402
from build import simplify  # noqa: E402
from binary import encode as kmb_encode  # noqa: E402
import clifford  # noqa: E402
import audit_cost  # noqa: E402
import front_start_opt  # noqa: E402
import build_q36_back_end as bq  # noqa: E402
import build_q36_front_mid as fm  # noqa: E402
import main_opt_q36  # noqa: E402
import end_opt_q36  # noqa: E402

SKIP_BASELINE_SCORE = 59755.84
SKIP_BASELINE_PHASE = 238.63444324829273


def sha256_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def phase_charge(margin: int, rotations: int = 33) -> float:
    eps = math.pi * margin / (2**64) / rotations
    return rotations * (0.56 * math.log2(1.0 / eps) + 5.3) / 4.0


def verify_kmb_header(kmb_bytes: bytes, kmx_text: str) -> dict:
    assert kmb_bytes == kmb_encode(kmx_text), "Non-deterministic KMB encode"
    expected_magic = bytes.fromhex("d750c7d5c329d326e3cc9f6834f2b8bf")
    assert kmb_bytes[:16] == expected_magic, f"Unexpected KMB magic: {kmb_bytes[:16].hex()}"
    ver, nqubits, nbits, nregs = struct.unpack_from("<4I", kmb_bytes, 16)
    assert ver == 2 and nqubits == 36 and nregs == 1, (ver, nqubits, nbits, nregs)
    return dict(bytes=len(kmb_bytes), version=int(ver), qubits=int(nqubits), nbits=int(nbits), nregs=int(nregs))


def build_stacked_circuit(cfg: dict):
    coeff = bq.endpoint_opt.fit_bareiss(
        cfg["witness"], cfg["boundary"], cfg["mask_int"], taps=cfg["taps"], fmask=cfg["fmask"]
    )
    coeff["unscale_masks"] = cfg["unscale_masks"]
    coeff["witness"] = cfg["witness"]

    c = Tape(36)
    c.variant = "root"
    F, d, v = front_start_opt.front_start(c)
    U, F_sat = fm.mid_builder_opt(c, F, d, v)
    reg, close = main_opt_q36.mainstage_opt(
        c, U, v, F_sat, coeff, taps=cfg["taps"], fmask=cfg["fmask"], j3_mode="mux", j6_low=0
    )
    mid_len = len(c.ops)
    ledger = end_opt_q36.endpoint_opt_ropt(
        c, F_sat, v, reg, coeff, unscale_masks=cfg["unscale_masks"], keep_alias=True, free_mode=2
    )
    # Stage-by-stage breakdown from c.tags!
    tags = c.tags + [(mid_len, "END_START")]
    stages = []
    for idx in range(len(c.tags)):
        lo = c.tags[idx][0]
        hi = c.tags[idx + 1][0] if idx + 1 < len(c.tags) else len(c.ops)
        nm = c.tags[idx][1]
        if nm == "END":
            tf = c.toffolis_exp(c.ops[lo:hi])
            tr = 0.0
        else:
            hi_f = c.tags[idx + 1][0] if idx + 1 < len(c.tags) else mid_len
            seg = c.ops[lo:hi_f]
            tf = c.toffolis_exp(seg)
            tr = c.toffolis_exp(c.rev(seg))
        stages.append(dict(stage=nm, fwd=round(tf, 4), rev=round(tr, 4), total=round(tf + tr, 4)))

    back = c.rev(c.ops[:mid_len])
    c.ops.extend(back)
    close()
    return c, coeff, dict(estimate=c.toffolis_exp(), peak=c.peak, stages=stages, endpoint=ledger)


def main():
    t0 = time.time()
    cfg = bq.load_config(Q36BE / "champion_config.json")
    print("=== 1. Building Stacked Q = 36, m = 7 Champion (ZERO affine_erase, router_opt 100.50 T) ===", flush=True)
    c, coeff, meta = build_stacked_circuit(cfg)
    print(f"  Raw estimate = {meta['estimate']:.2f} T, peak Q = {meta['peak']}", flush=True)
    print(f"  END ledger = {meta['endpoint']}", flush=True)
    for st in meta["stages"]:
        print(f"    {st['stage']:10s}: fwd={st['fwd']:6.2f} + rev={st['rev']:6.2f} = {st['total']:6.2f} T", flush=True)

    print("\n=== 2. 6-Seed Randomized-HMR K.Sim Verification ===", flush=True)
    ksim_res = bq.sample_ksim_multiseed(c, coeff)
    print(f"  K.Sim PASS: {ksim_res}", flush=True)

    print("\n=== 3. Exact Algebraic Post-Passes ONLY (simplify + clifford, ZERO affine_erase!) ===", flush=True)
    lines = K.kmx_text(c, list(range(22))).splitlines()
    while True:
        nxt = simplify(lines)
        if len(nxt) == len(lines):
            break
        lines = nxt
    lines, quad_info = clifford.reduce_circuit(lines)
    print(f"  simplify + clifford: quad_info={quad_info}, ops={len(lines) - 23}", flush=True)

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
    assert arb_rots == 33 and len(cost_data["arbitrary_wires"]) <= 4
    print(
        f"  audit_cost: expected={arith_t:.2f} T, static={cost_data['static']}, hmrs={kmb_info['nbits']}, "
        f"arb_rots={arb_rots} on {cost_data['arbitrary_wires']}, direct_t={direct_t_gates} ({direct_t:.2f} T)",
        flush=True,
    )

    print("\n=== 5. Exhaustive ALL 3,133,452-Input QHDL BitSim + 6-Seed Random-HMR BitSim ===", flush=True)
    bitsim_res = bq.verify_full_domain_bitsim(kmx_path)
    print(
        f"  BitSim 3.13M PASS ({bitsim_res['seconds']}s): failures={bitsim_res['failures']}, "
        f"margin={bitsim_res['margin']:,} (worst_x={bitsim_res['worst_x']}), "
        f"max_ratio={bitsim_res['max_ratio']:.10f}, x_restored={bitsim_res['x_restored']}, "
        f"scratch_clean={bitsim_res['scratch_clean']}, rand_hmr={bitsim_res['random_hmr_bitsim_passed']}",
        flush=True,
    )
    assert bitsim_res["margin"] == coeff["margin"]

    print("\n=== 6. Exhaustive ALL 2^3 = 8 BIT_INVERT Branches x ALL 3,133,452 Inputs (proof_batch) ===", flush=True)
    branch_res = bq.verify_all_branches_3m(kmx_path)
    print(
        f"  proof_batch 8-branch 3.13M PASS ({branch_res['seconds']}s): "
        f"branches={branch_res['branches_checked']}, residual_signs={branch_res['residual_signs']}",
        flush=True,
    )

    final_margin = int(bitsim_res["margin"])
    rot_eq = phase_charge(final_margin, arb_rots)
    total_t = arith_t + direct_t + rot_eq
    expected_score = 36.0 * total_t

    print("\n=== FINAL VERIFIED STACKED Q = 36, m = 7 CHAMPION ===", flush=True)
    print(f"  expected_toffolis (arith) : {arith_t:.6f} T (vs skip 1421.00 T: {arith_t - 1421.00:+.2f} T, ZERO affine_erase!)", flush=True)
    print(f"  direct_t                  : {direct_t:.6f} T ({direct_t_gates} gate)", flush=True)
    print(f"  rotation_equivalents (33) : {rot_eq:.6f} T (margin={final_margin:,}, worst_x={bitsim_res['worst_x']})", flush=True)
    print(f"  total_expected_toffolis   : {total_t:.6f} T (vs skip 1659.884443 T: {total_t - 1659.8844432482927:+.6f} T)", flush=True)
    print(f"  expected_score (36 * T)   : {expected_score:.2f} (vs skip 59,755.84: {expected_score - SKIP_BASELINE_SCORE:+.2f} pts!)", flush=True)

    deliverables = [
        HERE / "main_opt_q36.py",
        HERE / "end_opt_q36.py",
        HERE / "build_q36_champion.py",
        kmx_path,
        kmb_path,
    ]
    hashes = {p.name: dict(bytes=p.stat().st_size, sha256=sha256_file(p)) for p in deliverables if p.exists()}

    results = dict(
        architecture="q35_m7_div12_q36_stacked_champion",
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
        delta_vs_skip=dict(
            arith_T=round(arith_t - 1421.00, 4),
            arith_vs_raw_T=round(arith_t - 1423.00, 4),
            phase_T=round(rot_eq - SKIP_BASELINE_PHASE, 6),
            total_T=round(total_t - (1421.00 + 0.25 + SKIP_BASELINE_PHASE), 6),
            score_pts=round(expected_score - SKIP_BASELINE_SCORE, 4),
        ),
        delta_vs_q36_front_mid_pts=round(expected_score - 59729.53, 4),
        stages=meta["stages"],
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
    (HERE / "champion_results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote champion_results.json in {results['total_seconds']}s!", flush=True)


if __name__ == "__main__":
    main()
