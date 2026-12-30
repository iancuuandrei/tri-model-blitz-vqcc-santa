# SPDX-License-Identifier: Apache-2.0
"""Generate consolidated architecture/o35_curve/results.json from verified artifacts."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
fv = json.loads((HERE / "j61_front_verify.json").read_text())
bm = json.loads((HERE / "j61_backend_masks.json").read_text())
v1 = json.loads((HERE / "verified_3133452_curves.json").read_text())
v2 = json.loads((HERE / "verified_sweet_spots_v2.json").read_text())

bridges = {}
print("=== 9 EXHAUSTIVELY 3,133,452-INPUT BRIDGE-VERIFIED j6_1 CURVES ===")
for name, rec in sorted(bm.items(), key=lambda kv: kv[1]["bridge_verification"]["outer_total"]):
    br = rec["bridge_verification"]
    cm = rec["curve_meta"]
    pr = rec["backend_symbolic_hmr_proof"]
    bridges[name] = dict(
        L=rec["L"], B=rec["B"],
        nh_keep=cm.get("nh_keep"), max_i=cm.get("max_i"), sq_int=cm.get("sq_int"),
        cubic_name=cm.get("cubic_name"), ub=cm.get("ub"), c3_cap=cm.get("c3_cap"), n_capped=cm.get("n_capped"),
        H_real_range=cm.get("H_real_range"), n_H_neg_real=cm.get("n_H_neg_real"),
        C_real_range=cm.get("C_real_range"), n_C_top_real=cm.get("n_C_top_real"),
        u_range=cm.get("u_range"),
        H_npy=Path(rec["H_npy"]).name, H_sha256=rec["H_sha256"],
        f_par_npy=Path(rec["f_par_npy"]).name, f_par_sha256=rec["f_par_sha256"],
        cnot_count=sum(tag != "const" for tag, _ in rec["cfg"]["cnot"]),
        x_count=sum(tag == "const" for tag, _ in rec["cfg"]["cnot"]),
        o35_end_masks=rec["o35_end_masks"],
        backend_kmx=Path(rec["backend_kmx"]).name,
        backend_kmx_sha256=rec["backend_kmx_sha256"],
        backend_arithmetic=rec["backend_arithmetic"],
        backend_static=rec["backend_audit"]["static"],
        backend_hmrs=rec["backend_audit"]["measurements"],
        backend_residual_signs=pr["residual_signs"],
        backend_cond_intervals=pr["conditional_intervals"],
        bridge=br,
    )
    print(
        f"  {name:32s} | L={rec['L']} B={rec['B']} nh={cm.get('nh_keep')} ncap={cm.get('n_capped'):2d} | "
        f"H={cm.get('H_real_range')} C={cm.get('C_real_range')} | M={br['margin']:10,d} | "
        f"ph={br['phase_charge']:7.3f} | OUT={br['outer_total']:8.3f} | BUD={br['strict_budget_P_to_U_for_58k']:7.3f} T | "
        f"cx={bridges[name]['cnot_count']:2d} | sha={rec['backend_kmx_sha256'][:12]}"
    )

res = dict(
    task="Q35 m=6 F1=5 F2=1 j6_1 optimized frontend (761.75 T) + o35_end (500.50 T) + zero-LUT algebraic P->U curves",
    q=35,
    domain=3133452,
    baselines=dict(
        council58_u5_front=809.50,
        council58_short_end=511.50,
        council58_phase=240.812040,
        council58_outer_total=1561.812040,
        council58_budget_P_to_U=95.330817,
        o35_p0_front=769.75,
        o35_p0_end=500.50,
        o35_p0_phase=240.812040,
        o35_p0_outer_total=1511.062040,
        o35_p0_budget_P_to_U=146.080817,
    ),
    j61_front_opt=dict(
        div1_retire_true=fv["div1_standalone"]["retire"],
        div1_retire_false=fv["div1_standalone"]["keep"],
        u5_front=fv["u5_front"],
    ),
    bridged_j61_curves=bridges,
    total_verified_curves_v1=len(v1),
    total_verified_curves_v2=len(v2),
    track0_p0_finding=(
        "Baseline p0.npy (j6_mode=s) has asymmetric P skew [-7.0, +4.0] U (margin 28.96M with 7-bit binom7_cap60). "
        "Every 4-quarter zero-LUT cubic (4q_2and, 4q_3and, 4q_1and, 4qP_2and, L=7) failed physical CNOT tap fitting on p0.npy "
        "(best relaxed margin +3.75M -> tap_fail -9.49M on 4q_2and_cap60). Switching DIV1 rounding to j6_1 centers 2*(P-P_ex) "
        "to [-4.8, +4.8], simultaneously saving -8.00 T in DIV1 (353.75 -> 345.75 T), doubling margin (28.96M -> 59.03M, -4.75 T phase), "
        "and unlocking zero-LUT 4q/partial-h/zero-cap/L=7 algebraic curves (+12.75 T outer gain over o35 on p0.npy, +63.50 T over council58)."
    ),
    l7_c31_obstruction=(
        "At L=7 (B=13), real-domain H(T) spans [0, 4064] at ub=+1 (0 negative H, 0 negative C, H>>7 strictly 5-bit in 0..31). "
        "C = ((P & 127) + H(T)) >> 7 reaches 32 on 75 legal inputs (near T=-4065 with H=4004 and T=+4063 with H=4061). "
        "Capping H <= 3968 to force C <= 31 introduces 186 U-units of error (vs ~4 U tolerance), so C in [0, 32] is an exact "
        "mathematical necessity for any valid L=7 curve; ub=+1 eliminates all negative H=-1 / C=-1 cleanly while raising margin to 38.40M."
    ),
)
(HERE / "results.json").write_text(json.dumps(res, indent=2) + "\n")
print("\nWrote architecture/o35_curve/results.json!")
print("Front SHA256:", fv["u5_front"]["kmx_sha256"])
print("Front audit:", fv["u5_front"]["gate_audit"]["expected"], "static:", fv["u5_front"]["gate_audit"]["static"], "HMRs:", fv["u5_front"]["gate_audit"]["measurements"])
print("Front proof:", fv["u5_front"]["symbolic_hmr_proof"])
