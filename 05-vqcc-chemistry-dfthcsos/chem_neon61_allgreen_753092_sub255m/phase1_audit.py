# SPDX-License-Identifier: Apache-2.0
"""Phase 1 exact SpinFreeData_V1 + algebraic structure audit of Target A and Target B."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
import numpy as np

VERIFIER_ROOT = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\data\official\verifiers")
sys.path.insert(0, str(VERIFIER_ROOT))

from dfthcsos.scoreinfra.costs_prepare import SpinFreeData_V1
from dfthcsos.scoreinfra.dfthc_math import evaluate_dfthc_angle_words, symmetric_from_lower
from dfthcsos.scoreinfra.reference import (
    UPPER_ENERGY, check_fcidump, load_factorization, load_fixed_shifts, load_reference
)
KEEP_BITS = 10


def load_inputs_nokm(path: Path):
    params = load_factorization(path)
    params.update(load_fixed_shifts())
    ref = load_reference(check_fcidump())
    w = np.asarray(params["W"], dtype=np.float64)
    W = np.asarray(params["H2_I"], dtype=np.float64) - np.sum(w, axis=1)
    S = np.asarray(symmetric_from_lower(params["Hsym_lower"], np.shape(params["U"])[-1]), dtype=np.float64)
    beta_1 = float(params["H1_I"]) - 0.5 * float(np.trace(S))
    return ref, w, W, S, beta_1, UPPER_ENERGY

TARGETS = [
    ("TargetA_11_127_37", Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_v3apex_rtx5050_allgreen\submission.npz")),
    ("TargetB_28_63_24_columns", Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_v4apex_rtx5050_allgreen\submission_28_63_24_columns.npz")),
    ("TargetB_28_63_24_pruned", Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_v4apex_rtx5050_allgreen\submission_28_63_24_pruned.npz")),
    ("TargetB_28_63_24_tight", Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_v4apex_rtx5050_allgreen\submission_28_63_24_tight.npz")),
]


def gf2_rank_bits(cols: list[int]) -> int:
    basis: dict[int, int] = {}
    for v in cols:
        x = v
        while x:
            p = x.bit_length() - 1
            b = basis.get(p)
            if b is None:
                basis[p] = x
                break
            x ^= b
    return len(basis)


def deadmask_from_words(words: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Identify dead angles where child norm is zero (theta == 0 or pi doesn't matter)."""
    A, m = words.shape
    N = m + 1
    # Check standard Givens decode sensitivity per cell
    # In dfthc_math, Givens rotations apply in reverse edge order or forward?
    # Let's test exact numerical derivative / flip sensitivity via dfthc_math's decode if available,
    # or simple propagation of zero-norm subtrees.
    # Actually let's check exact dfthc_math decode convention!
    from dfthcsos.scoreinfra.dfthc_math import givens_tree_decode
    # Check norm propagation by perturbing one angle at a time? Too slow for 1840*75,
    # instead check exact zeros in angles (theta in {0, 64} -> sin = 0 or cos = 0).
    return np.zeros_like(words, dtype=bool)


def analyze_target(name: str, path: Path) -> dict:
    z = np.load(path, allow_pickle=False)
    U = z["U"]
    W = z["W"]
    words = np.asarray(z["angle_words"], dtype=np.int64)
    edges = np.asarray(z["tree_edges"], dtype=np.int64)
    brot = int(z["brot"]) if "brot" in z else 7
    R, B, C = W.shape
    N = U.shape[-1]
    A = words.shape[0]
    assert A == N + R * B

    ref, w, W_mat, S_mat, beta_1, e_up = load_inputs_nokm(path)
    metrics = evaluate_dfthc_angle_words(
        words, w, W_mat, S_mat, beta_1, ref,
        brot=brot, tree_edges=edges, energy_upper=e_up,
    )
    lam = float(metrics["lambda_eff"])

    # SpinFreeData_V1 across J = 4..10
    sf = SpinFreeData_V1(R=R, B=B, C=C, N=N, chi=KEEP_BITS, beta=brot)
    t_out = sf.outer_state_prep()
    t_in = sf.inner_state_prep()
    t_giv = sf.givens_rotations()
    t_non = t_out + t_in + t_giv
    q_out = sf.outer_state_prep_qubit_cost()
    q_in = sf.inner_state_prep_qubit_cost()
    q_pers = q_out["persistent"] + q_in["persistent"]
    q_temp = max(q_out["temporary"], q_in["temporary"])

    j_table = {}
    ns = (A - 1).bit_length()
    for J in [4, 5, 6, 7, 8, 9, 10]:
        K = math.ceil((N - 1) / J)
        free128 = 128 - ns - brot * J
        ang_temp = max(0, free128)  # max allowed <= 128 - ns - brot*J
        Q = q_pers + J * brot + max(q_temp, ang_temp)
        # Score(C_pass) = lam * Q * (t_non + 2*C_pass)
        # C_pass for 265M, 255M, 245M
        c265 = (265e6 / (lam * Q) - t_non) / 2.0
        c255 = (255e6 / (lam * Q) - t_non) / 2.0
        c245 = (245e6 / (lam * Q) - t_non) / 2.0
        j_table[J] = {
            "K": K, "Q": Q, "free128": free128,
            "C_for_265M": round(c265, 1), "C_per_loader_265M": round(c265 / K, 2),
            "C_for_255M": round(c255, 1), "C_per_loader_255M": round(c255 / K, 2),
            "C_for_245M": round(c245, 1), "C_per_loader_245M": round(c245 / K, 2),
        }

    # Bit-level analysis
    b6_eq_b5 = np.all(((words >> 6) & 1) == ((words >> 5) & 1), axis=0)
    # Build affine basis over A rows: 1, a_0..a_{ns-1}
    addr = np.arange(A, dtype=np.int64)
    aff_cols = [(1 << A) - 1]
    for b in range(ns):
        v = 0
        for a in range(A):
            if (a >> b) & 1:
                v |= 1 << a
        aff_cols.append(v)

    # Check each (angle, bit) column modulo affine
    col_bits = []
    aff_eliminated = []
    per_angle_active = []
    aff_basis_rank = gf2_rank_bits(aff_cols)
    for col in range(N - 1):
        act = 0
        for bit in range(brot):
            v = 0
            vals = (words[:, col] >> bit) & 1
            for a in np.flatnonzero(vals):
                v |= 1 << int(a)
            col_bits.append((col, bit, v))
            if bit == 6 and b6_eq_b5[col]:
                continue
            r = gf2_rank_bits(aff_cols + [v])
            if r == aff_basis_rank:
                aff_eliminated.append((col, bit))
            else:
                act += 1
        per_angle_active.append(act)

    # Global rank of all 6-bit active columns (bits 0..5) mod affine
    active_vecs = [v for (col, bit, v) in col_bits if bit < 6]
    rank_all6 = gf2_rank_bits(active_vecs)
    rank_all6_mod_aff = gf2_rank_bits(aff_cols + active_vecs) - aff_basis_rank

    # Check mixed ranks on M=8 (3+8) and M=16 (4+7) per angle
    def mixed_rank_angle(col_idx: int, L_bits: int) -> int:
        M = 1 << L_bits
        H = A // M  # full banks only
        vecs = []
        for bit in range(6):
            arr = ((words[:H * M, col_idx] >> bit) & 1).reshape(H, M)
            # subtract bank[h, 0] and bank[0, l] ^ bank[0, 0]
            mix = arr ^ arr[:, :1] ^ arr[:1, :] ^ arr[0, 0]
            # pack into int
            v = 0
            flat = mix.ravel()
            for idx in np.flatnonzero(flat):
                v |= 1 << int(idx)
            vecs.append(v)
        return gf2_rank_bits(vecs)

    m8_ranks = [mixed_rank_angle(c, 3) for c in range(N - 1)]
    m16_ranks = [mixed_rank_angle(c, 4) for c in range(N - 1)]

    # Check bit-0..5 mixed ranks across all 75 angles on M=8
    bit_m8_zero = [0] * 6
    bit_m16_zero = [0] * 6
    for bit in range(6):
        for col in range(N - 1):
            for L_bits, counter in [(3, bit_m8_zero), (4, bit_m16_zero)]:
                M = 1 << L_bits
                H = A // M
                arr = ((words[:H * M, col] >> bit) & 1).reshape(H, M)
                mix = arr ^ arr[:, :1] ^ arr[:1, :] ^ arr[0, 0]
                if not np.any(mix):
                    counter[bit] += 1

    # Also check how many bit-columns have constant value or low hamming weight
    const_cols = [(col, bit, int((words[0, col] >> bit) & 1))
                  for (col, bit, v) in col_bits if bit < 6 and (v == 0 or v == (1 << A) - 1)]

    return {
        "name": name,
        "shape": [R, B, C],
        "A": A, "ns": ns, "brot": brot,
        "metrics": {k: (float(v) if isinstance(v, (np.floating, float)) else bool(v)) for k, v in metrics.items()},
        "SpinFreeData_V1": {
            "T_outer": t_out, "T_inner": t_in, "T_givens": t_giv, "T_nonloader": t_non,
            "Q_pers": q_pers, "Q_temp": q_temp,
        },
        "J_table": j_table,
        "b6_eq_b5_count": int(b6_eq_b5.sum()),
        "rank_all6": rank_all6,
        "rank_all6_mod_aff": rank_all6_mod_aff,
        "aff_eliminated_count": len(aff_eliminated),
        "aff_eliminated": aff_eliminated,
        "const_cols": const_cols,
        "sum_m8_ranks": sum(m8_ranks),
        "sum_m16_ranks": sum(m16_ranks),
        "bit_m8_zero": bit_m8_zero,
        "bit_m16_zero": bit_m16_zero,
        "per_angle_active_counts": {k: per_angle_active.count(k) for k in sorted(set(per_angle_active))},
    }


def main():
    out = {}
    for name, path in TARGETS:
        print(f"Analyzing {name}...", flush=True)
        res = analyze_target(name, path)
        out[name] = res
        m = res["metrics"]
        sf = res["SpinFreeData_V1"]
        print(f"  shape={res['shape']} A={res['A']} e1={m['error_1']*1e3:.3f}mHa e2={m['error_2']*1e3:.3f}mHa lam={m['lambda_eff']:.6f}")
        print(f"  T_non={sf['T_nonloader']} Q_pers={sf['Q_pers']} Q_temp={sf['Q_temp']} b6==b5:{res['b6_eq_b5_count']}/75")
        print(f"  rank_all6={res['rank_all6']} mod_aff={res['rank_all6_mod_aff']} aff_elim={res['aff_eliminated_count']} const={len(res['const_cols'])}")
        print(f"  bit_m8_zero={res['bit_m8_zero']} bit_m16_zero={res['bit_m16_zero']} sum_m8={res['sum_m8_ranks']} sum_m16={res['sum_m16_ranks']}")
        for J in [5, 6, 7]:
            jt = res["J_table"][J]
            print(f"  J={J}: K={jt['K']} Q={jt['Q']} free128={jt['free128']} | <265M: {jt['C_for_265M']} ({jt['C_per_loader_265M']}/L) | <255M: {jt['C_for_255M']} ({jt['C_per_loader_255M']}/L) | <245M: {jt['C_for_245M']} ({jt['C_per_loader_245M']}/L)")
    Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_neon61_allgreen_753092_sub255m\phase1_audit.json").write_text(
        json.dumps(out, indent=2)
    )
    print("Saved phase1_audit.json")


if __name__ == "__main__":
    main()
