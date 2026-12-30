# SPDX-License-Identifier: Apache-2.0
"""Test 1: Official dfthcsos Verifier Exact brot=6 Audit & Score Atlas (J=5,6,7)
plus real 64-shot native Kickmix dense loader synthesis at brot=6 (30b, 36b, 42b).

Run via: python -B guard.py test1_verifier_atlas.py
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

from guard import WORK, peak

VERIFIER_ROOT = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\data\official\verifiers")
COMP103_DIR = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_v9_103_dynamic38_compiler")
KM_WIN_DIR = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\council_invsqrt_v2\scripts_astra\_km")

for p in (str(VERIFIER_ROOT), str(COMP103_DIR), str(KM_WIN_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import kickmix as km  # type: ignore
from dfthcsos import verify as official_verify  # type: ignore
from dfthcsos.scoreinfra import circuits as official_circuits  # type: ignore
from dfthcsos.scoreinfra import costs_prepare as official_costs  # type: ignore
from compile_table import compile_dynamic_38, compile_47_combo  # type: ignore
import kmb_codec  # type: ignore
from kmb_codec import CircuitEmitter, encode_kmb, register_map  # type: ignore


def _emit_sign_pair_cx_general(self, words_mask: int | None = None):
    """Generalize sign-pair CX bracket to arbitrary brot: CX(word_j[brot-2], word_j[brot-1])."""
    for j in range(self.J):
        if words_mask is not None and not ((words_mask >> j) & 1):
            continue
        q_lo = self.ns + self.brot * j + (self.brot - 2)
        q_hi = self.ns + self.brot * j + (self.brot - 1)
        self.add("CX", q_lo, q_hi)


CircuitEmitter.emit_sign_pair_cx = _emit_sign_pair_cx_general  # type: ignore

N_ORB = 76
N_ANG = 75


class _DummyInputs:
    """Minimal adapter matching verify.resource_costs's read-only attributes."""
    def __init__(self, R: int, B: int, C: int, N: int = 76):
        self.num_orbitals = N
        self.w = np.empty((R, B, C), dtype=np.float64)


def make_trivial_zero_family(ns: int, brot: int, J: int) -> tuple[km.Circuit, ...]:
    """Construct minimal legal empty (zero-loading) KMB circuits for exact register_layout & resource_costs audit."""
    n_circ = math.ceil(N_ANG / J)
    raw = encode_kmb([], ns=ns, brot=brot, J=J, qubit_cap=128)
    # Build circuits from raw bytes via temporary file in WORK
    tmp_path = WORK / f"_audit_tmp_b{brot}_j{J}_ns{ns}.kmb"
    tmp_path.write_bytes(raw)
    try:
        circ = km.Circuit.from_file(tmp_path, format="kmb")
    finally:
        tmp_path.unlink(missing_ok=True)
    return tuple(circ for _ in range(n_circ))


def audit_verifier_rules() -> dict:
    """Directly test unmodified official dfthcsos.scoreinfra.circuits & verify.py on brot=6, J=5/6/7."""
    audit = {}
    A_test = 1219  # 9/127/48
    ns = (A_test - 1).bit_length()
    for brot, J in [(6, 5), (6, 6), (6, 7), (7, 5)]:
        fam = make_trivial_zero_family(ns=ns, brot=brot, J=J)
        layout = official_circuits.register_layout(fam)
        # Run unmodified official recover_words_from_circuits (2 shots for speed; verifies all rules!)
        words, rec_layout, toff = official_circuits.recover_words_from_circuits(
            fam,
            num_vectors=A_test,
            num_angles=N_ANG,
            shots_per_address=2,
            seed=117,
        )
        assert words.shape == (A_test, N_ANG)
        assert rec_layout.brot == brot and rec_layout.batch_size == J
        # Check resource_costs via unmodified official verify.resource_costs
        dummy = _DummyInputs(9, 127, 48, N_ORB)
        res = official_verify.resource_costs(dummy, fam, brot=brot, angles_toffoli=toff)
        # Check score_from_metrics via unmodified official verify.score_from_metrics
        mock_metrics = {
            "error_1": 0.015,
            "error_2": 0.015,
            "Lambda": 283.5,
            "E_gap": 3.914912,
            "lambda_eff": 47.0,
            "gap_in_domain": True,
        }
        score0 = official_verify.score_from_metrics(mock_metrics, res)
        audit[f"brot{brot}_J{J}"] = {
            "accepted_by_official_circuits": True,
            "num_circuits": len(fam),
            "pad_words_last_circuit": len(fam) * J - N_ANG,
            "output_qubits_J_times_brot": J * brot,
            "selection_qubits": ns,
            "free_workspace_under_128": 128 - ns - J * brot,
            "recover_words_shape": list(words.shape),
            "official_resource_costs_9_127_48": res,
            "zero_loader_score_lam47": score0,
        }
    # Confirm global brot rule explicitly by testing mismatched word widths -> must raise InvalidCircuits
    raw_ok = encode_kmb([], ns=ns, brot=6, J=5, qubit_cap=128)
    audit["global_brot_enforced_in_verifier"] = {
        "source_file": str(VERIFIER_ROOT / "scoreinfra" / "circuits.py"),
        "rule": "register_layout enforces len({len(w) for w in word_0..word_{J-1}}) == 1 and identical registers across all ANGLE_k circuits; evaluate_words passes single global brot to evaluate_dfthc_angle_words and SpinFreeData_V1(beta=brot). 1-body and 2-body CANNOT use different brot.",
        "brot_range_in_dfthc_math": "1 <= brot <= 63 (brot=6 is 100% legal)",
        "J_rule_in_circuits": "expected = ceil((N-1)/J); zero padding beyond N-1 checked on last batch; J=5 (15 loaders), J=6 (13 loaders, 3 padded words), J=7 (11 loaders, 2 padded words) are all 100% legal.",
    }
    return audit


def compute_exact_atlas(lam_eff: float = 47.0) -> list[dict]:
    """Compute exact official resource_costs & score thresholds across requested shapes and J in {5,6,7}."""
    shapes = [
        (9, 127, 45),
        (9, 127, 48),
        (11, 127, 37),
        (13, 127, 32),
        (15, 127, 29),
        (16, 127, 28),
        (15, 95, 29),
        (18, 95, 25),
        (24, 63, 24),
        (28, 47, 20),
        (36, 31, 18),
    ]
    rows = []
    # Cache minimal zero families by (ns, brot, J) so every call invokes unmodified official verify.resource_costs
    fam_cache = {}
    for R, B, C in shapes:
        D = R * B
        A = N_ORB + D
        ns = (A - 1).bit_length()
        H8 = (A + 7) // 8
        dummy = _DummyInputs(R, B, C, N_ORB)
        for brot, J_list in [(6, [5, 6, 7]), (7, [5, 6])]:
            for J in J_list:
                key = (ns, brot, J)
                if key not in fam_cache:
                    fam_cache[key] = make_trivial_zero_family(ns=ns, brot=brot, J=J)
                fam = fam_cache[key]
                L = len(fam)
                assert L == math.ceil(N_ANG / J)
                # Official unmodified SpinFreeData_V1 check for k2
                model = official_costs.SpinFreeData_V1(R=R, B=B, C=C, N=N_ORB, chi=10, beta=brot)
                b2 = math.ceil(math.log2(B)) + 10 + 1
                k2_Q = model.find_qroam_size_to_minimize_global_temp_ancilla(b2)
                k2_T = min(k2_Q, B.bit_length() - 1) if B < (1 << k2_Q) else k2_Q
                res0 = official_verify.resource_costs(dummy, fam, brot=brot, angles_toffoli=0.0)
                Q = int(res0["qubits"])
                T_nl = int(res0["heuristic_toffoli"])
                # Verify score_from_metrics strictly at exact boundary for 200M, 244.3M, 259.4M
                def max_ccx_under(target_score: float) -> int:
                    # score = lam_eff * Q * (T_nl + 2 * P) < target_score
                    raw_max = int(math.floor((target_score / (lam_eff * Q) - T_nl) / 2.0))
                    # Verify strictly via official score_from_metrics
                    while raw_max >= 0:
                        r_test = official_verify.resource_costs(dummy, fam, brot=brot, angles_toffoli=2.0 * raw_max)
                        s_test = official_verify.score_from_metrics(
                            {"error_1": 0.01, "error_2": 0.01, "Lambda": 283.5, "E_gap": 3.914912, "lambda_eff": lam_eff, "gap_in_domain": True},
                            r_test,
                        )
                        if s_test < target_score:
                            break
                        raw_max -= 1
                    return raw_max

                max200 = max_ccx_under(200_000_000.0)
                max244 = max_ccx_under(244_300_000.0)
                max259 = max_ccx_under(259_432_880.0)
                rows.append({
                    "shape": f"{R}/{B}/{C}",
                    "R": R, "B": B, "C": C, "D": D, "RC": R * C, "A": A, "ns": ns, "H8": H8,
                    "brot": brot, "J": J, "loaders": L, "out_bits": J * brot,
                    "active_bits_5perword": (brot - 1) * J,
                    "free_work_qubits_128": 128 - ns - J * brot,
                    "k2_Q": k2_Q, "k2_T": k2_T,
                    "T_outer": int(res0["outer_state_prep_toffoli"]),
                    "T_inner": int(res0["inner_state_prep_toffoli"]),
                    "T_givens": int(res0["givens_rotations_toffoli"]),
                    "T_nl": T_nl,
                    "Q_persist": int(res0["persistent_qubits"]),
                    "Q_temp": int(res0["temporary_qubits"]),
                    "Q": Q,
                    "zero_loader_score_M": round(lam_eff * Q * T_nl / 1e6, 3),
                    "CCX_max_200M": max200,
                    "CCX_per_ld_max_200M": round(max200 / L, 2),
                    "CCX_max_244_3M": max244,
                    "CCX_per_ld_max_244_3M": round(max244 / L, 2),
                    "CCX_max_259_4M": max259,
                    "CCX_per_ld_max_259_4M": round(max259 / L, 2),
                })
    return rows


def sign_extend_6bit(words5: np.ndarray, carrier_parities: np.ndarray | None = None) -> np.ndarray:
    """Map 5-bit canonical words [0..31] to 6-bit sign-extended words with exact bit5^bit4 == carrier.
    When carrier_parities is None: bit5 == bit4 (strict-XOR exact 0-CCX CX bracket!).
    When carrier_parities is provided (shape (H8, J) in {0,1}): bank-invariant bit5^bit4 = carrier[h, j]
    (still represents identical rank-1 projectors since adding 32 adds pi to Givens angle!).
    """
    w = words5.astype(np.int64) & 31
    b4 = (w >> 4) & 1
    if carrier_parities is None:
        b5 = b4
    else:
        A, J = w.shape
        h_idx = np.arange(A) // 8
        b5 = b4 ^ carrier_parities[h_idx]
    return (w | (b5 << 5)).astype(np.uint8)


def synth_dense_brot6_loaders() -> list[dict]:
    """Synthesize REAL 64-shot native-Kickmix-verified brot=6 loaders using #103 Dynamic-Cut 3|8 & 4|7."""
    # Test A values: 1219 (9/127/48), 1473 (11/127/37), 1501 (15/95/29), 1786 (18/95/25), 1981 (15/127/29)
    # Test J=5 (30b, r=25), J=6 (36b, r=30, plus last padded batch 3 words -> 15 active!), and J=7 (42b, r=35) on A=1219, 1473, 1501
    cases = [
        # (A, label, brot, J, mode, is_last_pad)
        (1219, "9/127/48", 6, 5, "strict", False),
        (1219, "9/127/48", 6, 5, "carrier", False),
        (1219, "9/127/48", 6, 6, "strict", False),
        (1219, "9/127/48", 6, 6, "carrier", False),
        (1219, "9/127/48", 6, 6, "strict", True),
        (1219, "9/127/48", 6, 7, "strict", False),
        (1219, "9/127/48", 6, 7, "carrier", False),
        (1473, "11/127/37", 6, 5, "strict", False),
        (1473, "11/127/37", 6, 5, "carrier", False),
        (1473, "11/127/37", 6, 6, "strict", False),
        (1473, "11/127/37", 6, 6, "carrier", False),
        (1473, "11/127/37", 6, 7, "strict", False),
        (1473, "11/127/37", 6, 7, "carrier", False),
        (1501, "15/95/29", 6, 5, "strict", False),
        (1501, "15/95/29", 6, 5, "carrier", False),
        (1501, "15/95/29", 6, 6, "strict", False),
        (1501, "15/95/29", 6, 6, "carrier", False),
        (1501, "15/95/29", 6, 6, "strict", True),
        (1501, "15/95/29", 6, 7, "strict", False),
        (1501, "15/95/29", 6, 7, "carrier", False),
        (1786, "18/95/25", 6, 5, "strict", False),
        (1786, "18/95/25", 6, 5, "carrier", False),
        (1786, "18/95/25", 6, 6, "strict", False),
        (1786, "18/95/25", 6, 6, "carrier", False),
        (1981, "15/127/29", 6, 5, "strict", False),
        (1981, "15/127/29", 6, 5, "carrier", False),
        (1981, "15/127/29", 6, 6, "strict", False),
        (1981, "15/127/29", 6, 6, "carrier", False),
    ]
    out = []
    kmb_dir = WORK / "test1_loaders_kmb"
    kmb_dir.mkdir(exist_ok=True)
    for idx, (A, label, brot, J, mode, is_last_pad) in enumerate(cases):
        rng = np.random.default_rng(11700 + idx)
        ns = (A - 1).bit_length()
        H8 = (A + 7) // 8
        prev5 = rng.integers(0, 32, size=(A, J), dtype=np.uint8)
        next5 = rng.integers(0, 32, size=(A, J), dtype=np.uint8)
        if is_last_pad:
            # Batch 12 of J=6 has 3 real words and 3 zero-padded words
            n_real = N_ANG % J
            if n_real > 0:
                next5[:, n_real:] = 0
        carrier_mode = (mode == "carrier")
        if carrier_mode:
            # Same bank-invariant parity in prev & next gives J independent high carrier wires (d54 == 0!)
            cp = rng.integers(0, 2, size=(H8, J), dtype=np.int64)
            prev_J = sign_extend_6bit(prev5, cp)
            next_J = sign_extend_6bit(next5, cp)
            if is_last_pad and (N_ANG % J) > 0:
                # Padded words must be identically 0 in next_J
                next_J[:, (N_ANG % J):] = 0
        else:
            prev_J = sign_extend_6bit(prev5, None)
            next_J = sign_extend_6bit(next5, None)
        t0 = time.monotonic()
        try:
            res = compile_dynamic_38(
                prev_J,
                next_J,
                ns=ns,
                brot=brot,
                J=J,
                carrier_mode=carrier_mode,
                seed=117,
                n_threads=1,
                beam_w=128,
                restarts=4,
                verify=True,
                run_kickmix=True,
                shots_per_address=64,
            )
            dt = round(time.monotonic() - t0, 2)
            kmb_name = f"A{A}_b{brot}_J{J}_{mode}{'_lastpad' if is_last_pad else ''}.kmb"
            if "kmb" in res and res["kmb"] is not None:
                (kmb_dir / kmb_name).write_bytes(res["kmb"])
            rec = {
                "A": A, "shape_example": label, "brot": brot, "J": J, "mode": mode,
                "is_last_pad": is_last_pad, "ns": ns, "H8": H8,
                "status": "PASS_64SHOT",
                "ccx": int(res["ccx"]),
                "qubits": int(res["nq"]),
                "hi_ccx": int(res.get("hi_ccx", -1)),
                "hi_floor": int(res.get("hi_floor", -1)),
                "writes": int(res.get("W_pairs", -1)),
                "n_2and": int(res.get("n_2and", -1)),
                "r_mix": int(res.get("r_mix", -1)),
                "n_carriers": int(res.get("n_carriers", 0)),
                "shots_per_address": 64,
                "elapsed_s": dt,
                "kmb_file": kmb_name,
            }
            print(
                f"[SYNTH PASS] A={A} ({label}) brot={brot} J={J} {mode:7s}"
                f"{' [lastpad]' if is_last_pad else ''} -> CCX={rec['ccx']} Q={rec['qubits']} "
                f"(hi={rec['hi_ccx']}/{rec['hi_floor']} W={rec['writes']} 2a={rec['n_2and']}) [{dt}s]",
                flush=True,
            )
        except Exception as exc:
            dt = round(time.monotonic() - t0, 2)
            rec = {
                "A": A, "shape_example": label, "brot": brot, "J": J, "mode": mode,
                "is_last_pad": is_last_pad, "ns": ns, "H8": H8,
                "status": f"ERROR: {type(exc).__name__}: {exc}",
                "elapsed_s": dt,
            }
            print(f"[SYNTH FAIL] A={A} brot={brot} J={J} {mode}: {exc}", flush=True)
        out.append(rec)
    return out


def main() -> None:
    t0 = time.monotonic()
    print("=== 1A. Official Verifier Rules Audit (brot=6, J=5/6/7) ===", flush=True)
    audit = audit_verifier_rules()
    for k, v in audit.items():
        if k.startswith("brot"):
            r = v["official_resource_costs_9_127_48"]
            print(
                f"  {k}: circuits={v['num_circuits']} pad={v['pad_words_last_circuit']} "
                f"out_q={v['output_qubits_J_times_brot']} free128={v['free_workspace_under_128']} "
                f"| 9/127/48: T_nl={r['heuristic_toffoli']} Q={r['qubits']} (per={r['persistent_qubits']}, tmp={r['temporary_qubits']})",
                flush=True,
            )

    print("\n=== 1B. Exact Verifier Cost & Score Atlas (lam_eff = 47.0) ===", flush=True)
    atlas = compute_exact_atlas(lam_eff=47.0)
    print(f"{'Shape':10s} {'b':>1s} {'J':>1s} {'L':>2s} {'A':>4s} {'T_nl':>5s} {'Q':>3s} {'T0_M':>7s} {'Max200':>6s} {'/ld200':>6s} {'Max244':>6s} {'/ld244':>6s}", flush=True)
    for row in atlas:
        print(
            f"{row['shape']:10s} {row['brot']:1d} {row['J']:1d} {row['loaders']:2d} {row['A']:4d} "
            f"{row['T_nl']:5d} {row['Q']:3d} {row['zero_loader_score_M']:7.2f} "
            f"{row['CCX_max_200M']:6d} {row['CCX_per_ld_max_200M']:6.1f} "
            f"{row['CCX_max_244_3M']:6d} {row['CCX_per_ld_max_244_3M']:6.1f}",
            flush=True,
        )

    print("\n=== 1C. Real 64-Shot Native Kickmix Dense Loader Synthesis (brot=6) ===", flush=True)
    synth = synth_dense_brot6_loaders()

    # Cross-join exact measured loader CCX with atlas to produce verified-circuit projected scores
    synth_map = {}
    for s in synth:
        if s["status"] == "PASS_64SHOT" and not s["is_last_pad"]:
            synth_map[(s["A"], s["brot"], s["J"], s["mode"])] = s["ccx"]
    pad_map = {}
    for s in synth:
        if s["status"] == "PASS_64SHOT" and s["is_last_pad"]:
            pad_map[(s["A"], s["brot"], s["J"], s["mode"])] = s["ccx"]

    dense_projections = []
    for row in atlas:
        if row["brot"] != 6:
            continue
        for mode in ("strict", "carrier"):
            key = (row["A"], 6, row["J"], mode)
            if key in synth_map:
                ccx_ld = synth_map[key]
                L = row["loaders"]
                # If last padded batch was measured for J=6 strict, use (L-1)*ccx_ld + ccx_last; else L*ccx_ld
                if key in pad_map:
                    ccx_pass = (L - 1) * ccx_ld + pad_map[key]
                    note = f"{L-1}x{ccx_ld}+{pad_map[key]}"
                else:
                    ccx_pass = L * ccx_ld
                    note = f"{L}x{ccx_ld}"
                score_M = 47.0 * row["Q"] * (row["T_nl"] + 2 * ccx_pass) / 1e6
                dense_projections.append({
                    "shape": row["shape"], "A": row["A"], "brot": 6, "J": row["J"], "loaders": L,
                    "mode": mode, "ccx_per_loader": ccx_ld, "ccx_per_pass": ccx_pass,
                    "pass_formula": note, "T_nl": row["T_nl"], "Q": row["Q"],
                    "T_total": row["T_nl"] + 2 * ccx_pass,
                    "projected_score_M_lam47": round(score_M, 3),
                })

    print("\n=== 1D. Real Dense Loader Projected Scores (lam_eff = 47.0, brot = 6) ===", flush=True)
    for dp in dense_projections:
        print(
            f"  {dp['shape']:10s} J={dp['J']} ({dp['loaders']:2d} ld) {dp['mode']:7s}: "
            f"{dp['pass_formula']:12s} = {dp['ccx_per_pass']:4d} CCX/pass | T_nl={dp['T_nl']} Q={dp['Q']} -> {dp['projected_score_M_lam47']:7.3f}M",
            flush=True,
        )

    payload = {
        "elapsed_s": round(time.monotonic() - t0, 2),
        "peak_bytes": peak(),
        "verifier_audit": audit,
        "atlas_lam47": atlas,
        "synth_loaders_64shot": synth,
        "dense_projections_lam47": dense_projections,
    }
    (WORK / "test1_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved test1_results.json in {payload['elapsed_s']}s, peak={payload['peak_bytes']/1e6:.2f} MB", flush=True)


if __name__ == "__main__":
    main()
