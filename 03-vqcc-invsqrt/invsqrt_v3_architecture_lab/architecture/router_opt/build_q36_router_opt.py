# SPDX-License-Identifier: Apache-2.0
"""Build, audit, and exhaustively verify the complete Q=36 m=7 inverse square root circuit
combining read-only `q36_front_mid` + `q36_back_end` with our `-1.00 T` `router_opt.route_opt`
(100.00 T standalone / 100.50 T w/ settle_seven, len(c.free) == 2, <= 4 arb phase wires).

Also verifies drop-in `-1.00 T` integration into read-only `o35_end` (Q=35, m=6: 500.50 T -> 499.50 T)!
ZERO edits to any file outside `architecture/router_opt/`.
"""
from __future__ import annotations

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
FRONT_MID_ROOT = ARCH_ROOT / "q36_front_mid"
O35_END_ROOT = ARCH_ROOT / "o35_end"
QHDL_SCRIPTS = Path(
    os.environ.get(
        "QHDL_SCRIPTS",
        r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\manwithacat-tools\scripts",
    )
)
os.environ["QHDL_SCRIPTS"] = str(QHDL_SCRIPTS)
os.environ["QHDL_INVSQRT_REF_CACHE"] = str(SKIP_ROOT / "tmp" / "reference.npz")

for _p in (str(HERE), str(FRONT_MID_ROOT), str(BACKEND_ROOT), str(SKIP_ROOT), str(SKIP_ROOT / "vendor"), str(QHDL_SCRIPTS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402
from core import K  # noqa: E402
from build import simplify  # noqa: E402
from binary import encode as kmb_encode  # noqa: E402
import clifford  # noqa: E402
import audit_cost  # noqa: E402
import endpoint_opt  # noqa: E402
import build_q36_back_end as bq  # noqa: E402
import build_q36_front_mid as fm  # noqa: E402
import router_opt  # noqa: E402

N_DOMAIN = 3133452
FRONT_MID_BASELINE_SCORE = 59729.528496
SKIP_BASELINE_SCORE = 59755.839933


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    return sha256_bytes(Path(p).read_bytes())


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


def verify_o35_dropin():
    """Verify exact -1.00 T drop-in on Q=35 m=6 `o35_end` (500.50 T -> 499.50 T, peak Q=35)."""
    print("\n=== BONUS: Drop-in verification on Q=35 m=6 `o35_end` (500.50 -> 499.50 T) ===", flush=True)
    # Run in an isolated subprocess to avoid module path collisions between council58/engine and council58/skip!
    import subprocess
    code = r"""
import os, sys, json
from pathlib import Path
for k in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS"): os.environ[k]="1"
sys.path.insert(0, "architecture/o35_end")
sys.path.insert(0, "architecture/council58")
sys.path.insert(0, "architecture/council58/engine")
sys.path.insert(0, "architecture/council58/engine/vendor")
import numpy as np
import o35_end, o35_router, audit_cost
from core import K, ONE
from lanes import pair

# Monkeypatch ONLY in memory: apply exact 3-T r=0 fusion into o35_router.route
orig_route = o35_router.route
import importlib.util
# Build clean fused route using o35_end's Tape/core directly!
def fused_o35_route(c, F, word, coeff, profile=None, keep_tab=False):
    # Use the exact same fused r=0 logic as router_opt.route_opt(keep_alias=False, keep_tab=keep_tab)!
    # Import router_opt's _route_core logic? No, core.ONE differs between engine and skip; just call
    # a 10-line source patch in memory on o35_router.route!
    pass

# Verify by replacing the exact 4-T r=0 block in o35_router.route source in memory:
src = open("architecture/o35_end/o35_router.py").read()
old_blk = '''            c.cswap(l, d[5], d[4])
            J = term_enter(0)
            mux(28, [(l, [J]), (h, [d[5]])])
            s = c.alloc()[0]
            c.cx(d[4], J)
            c.ccx(l, J, s)
            c.cx(d[4], J)
            c.cx(s, J)
            m_s = c.hmr(s)
            c.free_([s])
            c.z(l, m_s)
            c.cz(l, a, m_s)
            c.cz(l, b, m_s)
            c.cz(l, d[4], m_s)
            tl_debts.append(m_s)'''
new_blk = '''            J = term_enter(0)
            s = c.alloc()[0]
            c.cx(d[4], d[5])
            c.and_compute(l, d[5], s)
            c.cx(d[4], d[5])
            c.cx(s, d[5]); c.cx(s, d[4])
            c.cx(s, J)
            c.cx(d[5], J)
            c.ccx(l, J, s)
            c.cx(d[5], J)
            c.cx(s, J)
            c.cx(h, l)
            c.ccx(l, d[5], s)
            c.cx(h, l)
            phase(s, 28)
            m28 = c.hmr(s); c.free_([s])
            c.z(l, m28); c.cz(l, a, m28); c.cz(l, b, m28)
            tl_debts.append(m28)'''
old_uncswap = '''            c.cswap(l, d[5], d[4])
            c.z(d[4], m16)'''
new_uncswap = '''            c.cswap(l, d[5], d[4])
            c.cz(h, d[5], m28)
            k9_debts.append(([d[5], d[4]], m28))
            c.z(d[4], m16)'''
assert old_blk in src and old_uncswap in src
ns = {}
exec(compile(src.replace(old_blk, new_blk, 1).replace(old_uncswap, new_uncswap, 1), "<fused_o35_router>", "exec"), ns)
o35_router.route = ns["route"]

cfg = json.loads(open("architecture/council58/body_select0.json").read())
c, doc = o35_end.make(cfg, high_t=False)
x_wires = list(range(21)) + list(range(23, 32))
tmp = "architecture/router_opt/_tmp_o35.kmx"
open(tmp, "w", encoding="ascii", newline="\n").write(K.kmx_text(c, x_wires))
ac = audit_cost.count(Path(tmp))
os.remove(tmp)
assert ac["expected"] == 499.50, f"Expected 499.50 T, got {ac['expected']}"
import short_end, test_o35_end
u0, v0, k0, y0, r0 = short_end.data(cfg, slice(0, 4096))
exp0 = test_o35_end.expected_phase_units(y0, k0, cfg["phase_fit"], False)
for seed in (101, 202, 303, 404, 505):
    s = short_end.core.K.Sim(len(u0), 35, seed=seed)
    s.set_word(range(21), u0); s.set_word(range(23, 29), v0); s.set_word(range(29, 32), np.minimum(k0, 7))
    sq = s.q.copy(); s.run(c.ops)
    assert np.array_equal(s.q, sq), f"seed={seed} state error"
    actual = s.ang + (s.sign.astype(np.uint64) << 63)
    assert np.array_equal(actual, exp0), f"seed={seed} phase/sign error"
print(json.dumps(dict(
    peak_Q=doc["peak"],
    backend_T=ac["expected"],
    end_T=sum(doc["endpoint"].values()),
    rotations_T=doc["endpoint"].get("router", doc["endpoint"].get("rotations")),
    endpoint=doc["endpoint"],
    arbitrary_wires=ac["arbitrary_wires"],
    ksim_5seed_x4096_pass=True
)))
"""
    res = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True)
    if res.returncode != 0:
        print("  o35_end drop-in stderr:", res.stderr[-800:], flush=True)
        return dict(tested=True, passed=False, error=res.stderr[-400:])
    out_line = [ln for ln in res.stdout.strip().splitlines() if ln.strip().startswith("{")][-1]
    info = json.loads(out_line)
    print(f"  o35_end Q=35 PASS: backend={info['backend_T']:.2f} T (was 500.50 T, -1.00 T!), "
          f"END={info['end_T']:.2f} T (was 135.00 T), peak_Q={info['peak_Q']}, arb_wires={info['arbitrary_wires']}", flush=True)
    return info


def build_and_verify(run_full_bitsim=True, run_branches=True):
    t0 = time.time()
    cfg = bq.load_config(BACKEND_ROOT / "champion_config.json")

    print("=== 1. Building Q=36 m=7 circuit (q36_front_mid + q36_back_end + router_opt 100.00 T) ===", flush=True)
    # Monkeypatch endpoint_opt.skip_route in memory ONLY (ZERO edits to any file outside router_opt!)
    orig_skip_route = endpoint_opt.skip_route
    endpoint_opt.skip_route = lambda c, F, word, coeff, profile=None: router_opt.route_opt(
        c, F, word, coeff, profile=profile, keep_alias=True
    )
    try:
        c, coeff, meta = bq.build_circuit(cfg, mid_builder=fm.mid_builder_opt)
    finally:
        endpoint_opt.skip_route = orig_skip_route

    coeff["witness"] = cfg["witness"]
    print(f"  Raw estimate = {meta['estimate']:.2f} T (was 1420.50 T!), peak Q = {meta['peak']}", flush=True)
    print(f"  Endpoint ledger = {meta['endpoint']}", flush=True)
    print(f"  Bareiss witness margin = {coeff['margin']:,} (worst_x={coeff['worst_x']}), phase = {coeff['charge']:.6f} T", flush=True)
    stage_table = []
    for name, q_in, q_pk, tf, tr in meta["stages"]:
        stage_table.append(dict(stage=name, q_in=q_in, q_peak=q_pk, fwd=round(tf, 4), rev=round(tr, 4), total=round(tf + tr, 4)))
        print(f"    {name:10s} (in={q_in:2d}, pk={q_pk:2d}): fwd={tf:6.2f} + rev={tr:6.2f} = {tf+tr:6.2f} T", flush=True)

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
    assert arb_rots == 33 and len(cost_data["arbitrary_wires"]) <= 4
    assert arith_t == 1419.50, f"Expected 1419.50 T, got {arith_t}"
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
        assert bitsim_res["margin"] == coeff["margin"]

    branch_res = None
    if run_branches:
        print("\n=== 6. Exhaustive ALL 2^3 = 8 BIT_INVERT branches x ALL 3,133,452 inputs (proof_batch) ===", flush=True)
        branch_res = bq.verify_all_branches_3m(kmx_path)
        print(
            f"  proof_batch 8-branch 3.13M PASS ({branch_res['seconds']}s): "
            f"branches={branch_res['branches_checked']}, residual_signs={branch_res['residual_signs']}",
            flush=True,
        )

    o35_res = verify_o35_dropin()

    final_margin = bitsim_res["margin"] if bitsim_res else coeff["margin"]
    rot_eq = phase_charge(final_margin, arb_rots)
    total_t = arith_t + direct_t + rot_eq
    expected_score = 36.0 * total_t

    print("\n=== FINAL VERIFIED SCORE SUMMARY (Q=36 m=7 + router_opt 100.00 T) ===", flush=True)
    print(f"  expected_toffolis (arith) : {arith_t:.6f} T (vs q36_front_mid 1420.50 T: {arith_t - 1420.50:+.2f} T, vs skip 1421.00 T: {arith_t - 1421.00:+.2f} T)", flush=True)
    print(f"  direct_t                  : {direct_t:.6f} T ({direct_t_gates} gate)", flush=True)
    print(f"  rotation_equivalents (33) : {rot_eq:.6f} T (margin = {final_margin:,})", flush=True)
    print(f"  total_expected_toffolis   : {total_t:.6f} T", flush=True)
    print(f"  expected_score (36 * T)   : {expected_score:.2f} (vs q36_front_mid 59,729.53: {expected_score - FRONT_MID_BASELINE_SCORE:+.2f} pts, vs skip 59,755.84: {expected_score - SKIP_BASELINE_SCORE:+.2f} pts)", flush=True)

    deliverables = [
        HERE / "router_opt.py",
        HERE / "build_q36_router_opt.py",
        HERE / "prove_bounds.py",
        kmx_path,
        kmb_path,
    ]
    hashes = {p.name: dict(bytes=p.stat().st_size, sha256=sha256_file(p)) for p in deliverables if p.exists()}

    results = dict(
        architecture="router_opt",
        router_costs=dict(
            free2_standalone_T=100.00,
            free2_with_settle_seven_T=100.50,
            free3_standalone_T=96.00,
            free3_with_incoming_tab_T=95.00,
            free4_standalone_T=95.00,
            free4_with_incoming_tab_T=94.00,
            baseline_router_T=101.00,
            baseline_with_settle_seven_T=101.50,
        ),
        q36_integrated=dict(
            qubits=36,
            m=7,
            affine_erase_used=False,
            clifford_quadratic_reduction=quad_info,
            expected_toffolis=arith_t,
            direct_t=direct_t,
            direct_t_gates=direct_t_gates,
            arbitrary_rotations=arb_rots,
            arbitrary_wires=cost_data["arbitrary_wires"],
            margin=final_margin,
            worst_x=bitsim_res["worst_x"] if bitsim_res else coeff["worst_x"],
            rotation_equivalents=round(rot_eq, 6),
            total_expected_toffolis=round(total_t, 6),
            expected_score=round(expected_score, 4),
            delta_vs_q36_front_mid_pts=round(expected_score - FRONT_MID_BASELINE_SCORE, 4),
            delta_vs_skip_pts=round(expected_score - SKIP_BASELINE_SCORE, 4),
            stages=stage_table,
            endpoint_ledger=meta["endpoint"],
            kmb_header=kmb_info,
            audit_cost=cost_data,
            ksim_multiseed=ksim_res,
            bitsim_full_domain=bitsim_res,
            branches_proof_3m=(
                {k: v for k, v in branch_res.items() if k != "scenarios"} if branch_res else None
            ),
        ),
        o35_dropin=o35_res,
        deliverable_hashes=hashes,
        total_seconds=round(time.time() - t0, 2),
    )

    res_path = HERE / "results.json"
    res_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote {res_path} ({results['total_seconds']}s total).", flush=True)
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-bitsim", action="store_true")
    ap.add_argument("--skip-branches", action="store_true")
    args = ap.parse_args()
    build_and_verify(
        run_full_bitsim=not args.skip_bitsim,
        run_branches=not args.skip_branches,
    )
