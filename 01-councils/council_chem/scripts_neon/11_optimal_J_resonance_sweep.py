"""Exact J = 4..10 resonance sweep for 10-bit 4+6 Piggyback Multi-Tier compilers (brot=7 & brot=6).

On 10-bit shapes with A <= 1024 (H <= 63, or H = 53 at A=853), 4+6 cache needs ONLY:
  W_cache = 11 (low) + (H - 6 - n_inv) (high) + 3 (streaming) <= 65 qubits!
That unlocks J = 7 (K = 11) and J = 8 (K = 10) INSIDE the 128-qubit cap, slashing cache overhead
from 15x -> 10x while barely moving Q_total!
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

VERIFIER_ROOT = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\data\official\verifiers")
sys.path.insert(0, str(VERIFIER_ROOT))
from dfthcsos.scoreinfra.costs_prepare import SpinFreeData_V1

OUT_JSON = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\council_chem\scripts_neon\11_optimal_J_resonance.json")
N = 76
REF_688B = 6_881_997_448.62


def sweep_J(shape: tuple[int, int, int], brot: int, sum_r_full: int, lam: float = 47.0) -> list[dict]:
    R, B, C = shape
    A = N + R * B
    sel = (A - 1).bit_length()
    high_bits = sel - 4
    H = math.ceil(A / 16) - 1
    sf = SpinFreeData_V1(R=R, B=B, C=C, N=N, chi=10, beta=brot)
    t_heur = sf.outer_state_prep() + sf.inner_state_prep() + sf.givens_rotations()
    oq, iq = sf.outer_state_prep_qubit_cost(), sf.inner_state_prep_qubit_cost()
    base_q = oq["persistent"] + iq["persistent"] + max(oq["temporary"], iq["temporary"])

    rows = []
    for J in range(4, 11):
        K = math.ceil(75 / J)
        w_cap = 128 - sel - J * brot
        # Free invariant word controls per follower: at least J (sign-gauge) + up to min(3, J//2) exact LSB clones
        n_inv = J  # conservative: ONLY the J exact sign-gauge invariants!
        c_low = 11
        c_high_foll = max(0, H - high_bits - n_inv)
        c_high_lead = max(0, H - high_bits)
        # Streaming workspace needed (11 low + c_high_lead + 3 streaming; note leader has 0 inv controls!)
        # With streaming-low (recomputing low on the fly or 6-qubit C-4 low cache), workspace saves 5 qubits!
        w_needed_full = c_low + c_high_lead + 3
        w_needed_stream = 6 + c_high_lead + 3  # streaming low (like C-4 in DOSSIER)
        if w_needed_stream > w_cap:
            continue
        Q = base_q + J * brot
        # Calibrated Neon #6 cache + writes:
        # Cache per follower = 11 + c_high_foll + 5 (calibrated overhead), leader = 11 + c_high_lead + 8
        cache_tot = (11 + c_high_lead + 8) + (K - 1) * (11 + c_high_foll + 5)
        # Total writes across all K batches depends ONLY on sum_r_full * (5.47 * H / 75.0)!
        writes_tot = math.ceil(sum_r_full * (5.47 * H / 75.0))
        ccx_cal = cache_tot + writes_tot
        # Depth-3 stretch (~10% tighter on writes & cache)
        ccx_str = math.ceil(0.90 * ccx_cal)
        score_cal = lam * (t_heur + 2 * ccx_cal) * Q / 1e6
        score_str = lam * (t_heur + 2 * ccx_str) * Q / 1e6
        rows.append({
            "shape": list(shape), "brot": brot, "J": J, "K": K, "A": A, "H": H,
            "Q": Q, "W_cap": w_cap, "W_need_full": w_needed_full, "W_need_stream": w_needed_stream,
            "fits_full": w_needed_full <= w_cap,
            "cache_ccx": cache_tot, "writes_ccx": writes_tot, "ccx_cal": ccx_cal,
            "score_cal_M": round(score_cal, 2), "speedup_cal": round(REF_688B / (score_cal * 1e6), 2),
            "score_str_M": round(score_str, 2), "speedup_str": round(REF_688B / (score_str * 1e6), 2),
        })
    return rows


def main() -> None:
    cases = [
        ("BP-A: 11-bit (8,127,46) b=7 sum_r=265", (8, 127, 46), 7, 265),
        ("BP-B: 10-bit (7,111,52) b=7 sum_r=242", (7, 111, 52), 7, 242),
        ("BP-B2: 10-bit (9,95,40) b=7 sum_r=242", (9, 95, 40), 7, 242),
        ("BP-C: 10-bit (8,111,45) b=6 sum_r=205", (8, 111, 45), 6, 205),
        ("BP-D: 10-bit (12,79,30) b=7 sum_r=242", (12, 79, 30), 7, 242),
    ]
    all_out = {}
    for label, sh, brot, sr in cases:
        rows = sweep_J(sh, brot, sr)
        all_out[label] = rows
        print(f"\n=== {label} ===")
        for r in rows:
            tag = "FULL" if r["fits_full"] else "STRM"
            print(
                f"  J={r['J']:2d} (K={r['K']:2d}) Q={r['Q']:3d} Wcap={r['W_cap']:2d} (need={r['W_need_full']:2d}/{r['W_need_stream']:2d} {tag}) "
                f"| cache={r['cache_ccx']:4d} + writes={r['writes_ccx']:4d} = {r['ccx_cal']:4d} CCX "
                f"-> {r['score_cal_M']:6.2f}M ({r['speedup_cal']:5.2f}x) [d3: {r['score_str_M']:6.2f}M]"
            )
    OUT_JSON.write_text(json.dumps(all_out, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT_JSON}")


if __name__ == "__main__":
    main()
