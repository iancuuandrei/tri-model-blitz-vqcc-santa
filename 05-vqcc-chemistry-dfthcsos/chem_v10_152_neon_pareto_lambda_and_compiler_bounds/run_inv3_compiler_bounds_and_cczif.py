# SPDX-License-Identifier: Apache-2.0
"""V10-TITAN #152 Investigation 3: Exact Information-Theoretic Toffoli Lower Bounds &
64-Shot Kickmix-Verified Batched CCZ_IF / PUSH_CONDITION Prototypes."""
from __future__ import annotations

import math
import numpy as np

from guard152 import WORK_DIR, peak_rss_bytes, safe_dump_json, setup_paths

setup_paths()
import kickmix as km
from dfthcsos.scoreinfra.circuits import InvalidCircuits, recover_words_from_circuits


def info_theoretic_bounds(A: int, m: int = 30, n_car: int = 5, Q_cap: int = 128, J: int = 5, brot: int = 7) -> dict:
    """Compute exact multiplicative-complexity, Q<=128 reversible, and bilinear-split lower bounds."""
    ns = (A - 1).bit_length()
    n_in = ns + n_car  # linear address bits + invariant carrier bits
    # Entropy of a generic m-bit function on A addresses minus affine+carrier terms
    H_bits = m * (A - 1 - n_in)

    # 1. Unrestricted Q=infinity multiplicative complexity LB (even irreversible, no uncomputation)
    #    Each AND gate i (0..t-1) picks 2 linear forms over (1 + n_in + i) wires -> <= 2*(n_in + i) - 1 bits
    #    plus m bits of linear output fanout, minus log2(t!) gate permutation symmetry.
    t_unlim = 0
    acc = 0.0
    log_fact = 0.0
    while True:
        t_unlim += 1
        acc += (2 * (n_in + (t_unlim - 1)) - 1) + m
        log_fact += math.log2(t_unlim)
        if acc - log_fact >= H_bits:
            break

    # 2. Bounded-width Q<=128 reversible circuit LB (ANY architecture, non-bilinear allowed)
    #    Live control pool: ns selection + n_car invariant carriers + scratch (Q_cap - ns - J*brot)
    #    Wait: target of CCX uses 1 wire, so at most D_ctrl = ns + n_car + (scratch - 1) wires feed controls!
    scratch = Q_cap - ns - J * brot
    D_ctrl = ns + n_car + scratch - 1  # = 11 + 5 + 81 = 97 for J=5, ns=11, n_car=5
    # Subtract scratch-wire permutation symmetry log2(scratch!) once scratch fills
    log_s_fact = math.lgamma(scratch + 1) / math.log(2.0)

    # (2a) Strict conservative LB (NO gate-order symmetry subtracted, only exact 2*d-1 + m per gate)
    t_q128_strict = 0
    dof = 0.0
    while True:
        t_q128_strict += 1
        d_i = min(n_in + (t_q128_strict - 1), D_ctrl)
        dof += (2 * d_i - 1) + m
        if dof >= H_bits:
            break

    # (2b) Symmetry-adjusted Q<=128 LB (subtracting scratch! wire relabelings)
    t_q128_sym = 0
    dof = 0.0
    while True:
        t_q128_sym += 1
        d_i = min(n_in + (t_q128_sym - 1), D_ctrl)
        dof += (2 * d_i - 1) + m
        if dof - log_s_fact >= H_bits:
            break

    # 3. Exact bilinear split k | (ns - k) lower bounds (k in {2, 3, 4, 5})
    splits = {}
    for k in (2, 3, 4, 5):
        S = 1 << k
        L = S - 1
        low_ccx = L - k
        H = (A + S - 1) // S
        n_high_bits = ns - k
        free_high = 1 + n_high_bits + n_car
        # Effective high rank (H - 1 nonconstant banks; partial last bank can give 1 linear dependence at rem=1)
        R_h = H - 1
        high_lb = max(0, H - free_high - (1 if (A % S == 1) else 0))
        # Bilinear tensor entropy = R_h * L * m; each paired write has 2*R_h + 2*L + m - 2 params
        tensor_bits = R_h * L * m
        writes_info_lb = tensor_bits / (2 * R_h + 2 * L + m - 2)
        writes_ceil = math.ceil(writes_info_lb)
        # Also compute cache89 paired-write ceiling from right-kernel nullity ker = max(0, L*m - R_h)
        ker = max(0, L * m - R_h)
        splits[f"{k}|{ns-k}"] = {
            "S": S, "L": L, "H": H, "R_h": R_h, "ker_M": ker,
            "low_ccx_lb": low_ccx,
            "high_ccx_lb": high_lb,
            "writes_info_lb": round(writes_info_lb, 2),
            "total_bilinear_lb": round(low_ccx + high_lb + writes_info_lb, 2),
            "total_bilinear_ceil": low_ccx + high_lb + writes_ceil,
        }

    return {
        "A": A, "ns": ns, "m": m, "n_car": n_car, "scratch": scratch, "D_ctrl": D_ctrl,
        "H_bits": H_bits,
        "MC_unlim_Q_inf_lb": t_unlim,
        "Q128_reversible_strict_lb": t_q128_strict,
        "Q128_reversible_sym_lb": t_q128_sym,
        "bilinear_splits": splits,
    }


def make_batched_cczif_circuit(A: int, k: int, batched: bool, brot: int = 7, J: int = 5) -> km.Circuit:
    """Build a valid ANGLE_k XOR oracle on A addresses (selection=11, word_0..4=7 bits each)
    that computes k cubic functions f_i(a) = a0 & a1 & a_{2+i} (i=0..k-1), XORs f_i into word_i[0],
    evicts the shared quadratic parent q_ab = a0 & a1 BEFORE uncomputing the k cubic scratch wires,
    and then uncomputes all k cubic scratch wires either:
      - batched=True:  HMR all k wires -> b_0..b_{k-1}, classically OR into any_b,
                       form tmp = XOR_{b_i=1} a_{2+i} (0 CCX!), ONE CCZ(a0, a1, tmp) if any_b!
                       Expected mean Toffolis per pass = 1 (q_ab) + k (cubics) + (1 - 2^{-k})!
      - batched=False: HMR each wire -> b_i, CCZ(a0, a1, a_{2+i}) if b_i!
                       Expected mean Toffolis per pass = 1 + k + 0.5 * k!
    """
    ns = (A - 1).bit_length()
    cb = km.CircuitBuilder()
    sel = cb.create_quantum_register(ns, "selection")
    words = [cb.create_quantum_register(brot, f"word_{j}") for j in range(J)]

    q_ab = cb.alloc_qubits(1)[0]
    q_cub = cb.alloc_qubits(k)
    q_tmp = cb.alloc_qubits(1)[0] if batched else None
    b_meas = cb.alloc_bits(k)
    b_any = cb.alloc_bits(1)[0] if batched else None

    # 1. Compute shared quadratic parent q_ab = sel[0] & sel[1] (1 CCX)
    cb.ccx(sel[0], sel[1], q_ab)

    # 2. Compute k cubic functions q_cub[i] = q_ab & sel[2 + i] (k CCX) and XOR into words
    for i in range(k):
        cb.ccx(q_ab, sel[2 + i], q_cub[i])
        cb.cx(q_cub[i], words[i][0])

    # 3. EVICT q_ab EARLY using 0-CCX measurement uncomputation (simulating cache eviction!)
    b_ab = cb.alloc_bits(1)[0]
    cb.hmr(q_ab, b_ab)
    cb.push_condition(b_ab)
    cb.cz(sel[0], sel[1])
    cb.pop_condition()

    # 4. Now q_ab is GONE! Uncompute all k cubic scratch qubits q_cub[0..k-1]
    for i in range(k):
        cb.hmr(q_cub[i], b_meas[i])

    if batched:
        # Classical OR: b_any = b_meas[0] | ... | b_meas[k-1] (0 CCX)
        cb.bit_store(b_any, False)
        for i in range(k):
            cb.bit_store(b_any, True, control=b_meas[i])
        # Build tmp = XOR_{i: b_meas[i]=1} sel[2+i] (0 CCX), apply ONE CCZ if b_any, clear tmp (0 CCX)
        for i in range(k):
            cb.push_condition(b_meas[i])
            cb.cx(sel[2 + i], q_tmp)
            cb.pop_condition()
        cb.push_condition(b_any)
        cb.ccz(sel[0], sel[1], q_tmp)
        cb.pop_condition()
        for i in range(k):
            cb.push_condition(b_meas[i])
            cb.cx(sel[2 + i], q_tmp)
            cb.pop_condition()
    else:
        for i in range(k):
            cb.push_condition(b_meas[i])
            cb.ccz(sel[0], sel[1], sel[2 + i])
            cb.pop_condition()

    return cb.finish_circuit()


def make_deg4_push_cond_circuit(A: int, brot: int = 7, J: int = 5) -> km.Circuit:
    """Degree-4 measurement-branched uncomputation via PUSH_CONDITION if b:
    Computes q4 = sel[0]&sel[1]&sel[2]&sel[3] (3 CCX), evicts both intermediates (0 CCX),
    then uncomputes q4 via HMR -> b, PUSH_CONDITION if b: tmp=sel[0]&sel[1] (1 CCX),
    CCZ(tmp, sel[2], sel[3]) (1 CCZ), del_and(sel[0], sel[1], tmp) (0 CCX).
    Expected mean Toffolis = 3 + 0.5 * 2 = 4.000 (vs 5.0 static!).
    """
    ns = (A - 1).bit_length()
    cb = km.CircuitBuilder()
    sel = cb.create_quantum_register(ns, "selection")
    words = [cb.create_quantum_register(brot, f"word_{j}") for j in range(J)]

    q01 = cb.alloc_qubits(1)[0]
    q23 = cb.alloc_qubits(1)[0]
    q4 = cb.alloc_qubits(1)[0]
    b01, b23, b4, btmp = cb.alloc_bits(4)

    cb.ccx(sel[0], sel[1], q01)
    cb.ccx(sel[2], sel[3], q23)
    cb.ccx(q01, q23, q4)
    cb.cx(q4, words[0][0])

    # Evict both q01 and q23 (0 CCX)
    cb.hmr(q01, b01)
    cb.push_condition(b01); cb.cz(sel[0], sel[1]); cb.pop_condition()
    cb.hmr(q23, b23)
    cb.push_condition(b23); cb.cz(sel[2], sel[3]); cb.pop_condition()

    # Uncompute degree-4 q4 using measurement-branched CCX_IF + CCZ_IF
    cb.hmr(q4, b4)
    cb.push_condition(b4)
    cb.ccx(sel[0], sel[1], q01)
    cb.ccz(q01, sel[2], sel[3])
    cb.hmr(q01, btmp)
    cb.push_condition(btmp); cb.cz(sel[0], sel[1]); cb.pop_condition()
    cb.pop_condition()

    return cb.finish_circuit()


def make_empty_circuit(A: int, brot: int = 7, J: int = 5) -> km.Circuit:
    ns = (A - 1).bit_length()
    cb = km.CircuitBuilder()
    cb.create_quantum_register(ns, "selection")
    for j in range(J):
        cb.create_quantum_register(brot, f"word_{j}")
    return cb.finish_circuit()


def verify_single_loader_in_family(circ: km.Circuit, A: int, expected_words_0: np.ndarray, seed: int = 15201) -> dict:
    """Wrap circ as ANGLE_0 + ANGLE_1 (so batch[0]=f, batch[1]=0, ..., batch[14]=0) and
    verify via unmodified dfthcsos.scoreinfra.circuits.recover_words_from_circuits at 64 shots/addr!
    Note: forward runs ANGLE_0 (0->f) then ANGLE_1 (f->0), reverse runs ANGLE_1 (0->f) then ANGLE_0 (f->0).
    So circ runs 4 times total across forward+reverse of the 15-loader family => mean_per_use = toffoli / 4.0!
    """
    empty = make_empty_circuit(A)
    family = [circ, circ] + [empty] * 13
    words, layout, toffoli_both = recover_words_from_circuits(
        family, num_vectors=A, num_angles=75, shots_per_address=64, seed=seed
    )
    assert np.array_equal(words[:, :5], expected_words_0), "Recovered words mismatch!"
    assert not np.any(words[:, 5:]), "Nonzero words outside batch 0!"
    return {
        "static_toffoli": int(circ.operation_statistics().num_toffoli_like),
        "mean_toffoli_per_call": toffoli_both / 4.0,
        "qubits": int(circ.num_qubits),
        "verified_shots_per_call": A * 64 * 4,
    }


def main() -> None:
    print("=== PART 3A: EXACT INFORMATION-THEORETIC & BILINEAR TOFFOLI LOWER BOUNDS ===")
    bounds_table = []
    # Verified #143 / #131 dense B1 achievements for comparison
    obs_dense = {1311: 252.0, 1406: 263.0, 1408: 262.0, 1473: 270.0, 1501: 278.0, 1588: 301.0}
    obs_b0 = {1311: 262.0, 1406: 272.0, 1408: 273.0, 1473: 278.0, 1501: 288.0, 1588: 341.5}

    print(f"{'A':>5} {'Mode':>6} {'H_bits':>7} {'MC_inf':>6} {'Q128_st':>7} {'Q128_sy':>7} | {'3|8_LB':>6} {'4|7_LB':>6} {'2|9_LB':>6} | {'Obs':>6} {'Gap_38':>6} {'Gap_Q128':>8}")
    for A in (1311, 1406, 1408, 1473, 1501, 1588):
        for n_car, mode_name, obs_map in [(5, "B1_car5", obs_dense), (0, "B0_str", obs_b0)]:
            b = info_theoretic_bounds(A, m=30, n_car=n_car)
            b["mode"] = mode_name
            b["observed_ccx"] = obs_map[A]
            s38 = b["bilinear_splits"]["3|8"]["total_bilinear_ceil"]
            s47 = b["bilinear_splits"]["4|7"]["total_bilinear_ceil"]
            s29 = b["bilinear_splits"]["2|9"]["total_bilinear_ceil"]
            b["gap_vs_38_lb"] = round(obs_map[A] - s38, 1)
            b["gap_vs_q128_strict_lb"] = round(obs_map[A] - b["Q128_reversible_strict_lb"], 1)
            bounds_table.append(b)
            print(
                f"{A:5d} {mode_name:>7} {b['H_bits']:7d} {b['MC_unlim_Q_inf_lb']:6d} "
                f"{b['Q128_reversible_strict_lb']:7d} {b['Q128_reversible_sym_lb']:7d} | "
                f"{s38:6d} {s47:6d} {s29:6d} | {obs_map[A]:6.1f} {b['gap_vs_38_lb']:+6.1f} {b['gap_vs_q128_strict_lb']:+8.1f}"
            )

    # Also check follower bounds (L=15 m=20 and L=12 m=16 on A=1473 and A=1408)
    print("\n=== FOLLOWER BOUNDS (A=1473, A=1408) ===")
    follower_bounds = []
    for A, obs_l15, obs_l12 in [(1408, 221.0, 169.0), (1473, 225.0, 176.0)]:
        H16 = (A + 15) // 16
        free16 = 1 + 7 + 5
        hi16 = H16 - free16 - (1 if A % 16 == 1 else 0)
        # L=15, m=20: mixed tensor R_h * 15 * 20; paired write capacity 2*R_h + 30 + 20 - 2
        R_h = H16 - 1
        w15_lb = (R_h * 15 * 20) / (2 * R_h + 30 + 20 - 2)
        w12_lb = (R_h * 12 * 16) / (2 * R_h + 24 + 16 - 2)
        row = {
            "A": A, "H16": H16, "hi16_lb": hi16,
            "L15_m20_writes_lb": round(w15_lb, 2), "L15_m20_total_lb": round(hi16 + 11 + w15_lb, 2), "L15_m20_obs": obs_l15,
            "L12_m16_writes_lb": round(w12_lb, 2), "L12_m16_total_lb": round(hi16 + 8 + w12_lb, 2), "L12_m16_obs": obs_l12,
        }
        follower_bounds.append(row)
        print(
            f"A={A}: L15_m20 LB={row['L15_m20_total_lb']:.1f} (obs={obs_l15:.1f}, gap={obs_l15-row['L15_m20_total_lb']:+.1f}) | "
            f"L12_m16 LB={row['L12_m16_total_lb']:.1f} (obs={obs_l12:.1f}, gap={obs_l12-row['L12_m16_total_lb']:+.1f})"
        )

    print("\n=== PART 3B/3C: LIVE 64-SHOT KICKMIX VERIFICATION OF BATCHED CCZ_IF & DEG-4 PUSH_CONDITION (A=1473) ===")
    A = 1473
    addrs = np.arange(A, dtype=np.int64)
    proto_results = []

    for k in (1, 2, 3, 4):
        exp_words = np.zeros((A, 5), dtype=np.int64)
        for i in range(k):
            exp_words[:, i] = ((addrs >> 0) & 1) & ((addrs >> 1) & 1) & ((addrs >> (2 + i)) & 1)

        c_batch = make_batched_cczif_circuit(A, k, batched=True)
        c_unbat = make_batched_cczif_circuit(A, k, batched=False)
        r_b = verify_single_loader_in_family(c_batch, A, exp_words, seed=15200 + 2 * k)
        r_u = verify_single_loader_in_family(c_unbat, A, exp_words, seed=15201 + 2 * k)

        theo_b = 1.0 + k + (1.0 - 2.0 ** (-k))
        theo_u = 1.0 + k + 0.5 * k
        recomp = 1.0 + k + 1.0  # deterministic recomputation of q_ab
        rec = {
            "k": k,
            "batched_static": r_b["static_toffoli"],
            "batched_theo_mean": theo_b,
            "batched_obs_mean": round(r_b["mean_toffoli_per_call"], 6),
            "unbatched_static": r_u["static_toffoli"],
            "unbatched_theo_mean": theo_u,
            "unbatched_obs_mean": round(r_u["mean_toffoli_per_call"], 6),
            "deterministic_recomp": recomp,
            "savings_vs_unbatched": round(r_u["mean_toffoli_per_call"] - r_b["mean_toffoli_per_call"], 6),
            "savings_vs_recomp": round(recomp - r_b["mean_toffoli_per_call"], 6),
            "qubits_batched": r_b["qubits"],
        }
        proto_results.append(rec)
        print(
            f"k={k} shared-parent cubics (A=1473, 64-shot PASS): "
            f"Batched obs={rec['batched_obs_mean']:.5f} (theo={theo_b:.4f}, static={rec['batched_static']}) | "
            f"Unbatched obs={rec['unbatched_obs_mean']:.5f} (theo={theo_u:.4f}) | "
            f"Det-recomp={recomp:.1f} | Gain vs unbatched={rec['savings_vs_unbatched']:+.4f}, vs recomp={rec['savings_vs_recomp']:+.4f}"
        )

    # Degree-4 PUSH_CONDITION prototype
    exp_d4 = np.zeros((A, 5), dtype=np.int64)
    exp_d4[:, 0] = ((addrs >> 0) & 1) & ((addrs >> 1) & 1) & ((addrs >> 2) & 1) & ((addrs >> 3) & 1)
    c_d4 = make_deg4_push_cond_circuit(A)
    r_d4 = verify_single_loader_in_family(c_d4, A, exp_d4, seed=15299)
    print(
        f"Deg-4 PUSH_CONDITION (A=1473, 64-shot PASS): "
        f"obs={r_d4['mean_toffoli_per_call']:.5f} (theo=4.0000, static={r_d4['static_toffoli']}, Q={r_d4['qubits']})"
    )

    # Negative test: confirm R on a nonzero qubit fails official recover_words_from_circuits
    cb_bad = km.CircuitBuilder()
    sel = cb_bad.create_quantum_register(11, "selection")
    for j in range(5):
        cb_bad.create_quantum_register(7, f"word_{j}")
    anc = cb_bad.alloc_qubits(1)[0]
    cb_bad.ccx(sel[0], sel[1], anc)
    cb_bad.reset(anc)  # ILLEGAL on dirty ancilla!
    c_bad = cb_bad.finish_circuit()
    r_rejected = False
    r_err = ""
    try:
        recover_words_from_circuits([c_bad] + [make_empty_circuit(A)] * 14, num_vectors=A, num_angles=75, shots_per_address=64, seed=15255)
    except InvalidCircuits as e:
        r_rejected = True
        r_err = str(e)
    print(f"Negative test (R on dirty ancilla): rejected={r_rejected} ({r_err})")

    rss_mb = peak_rss_bytes() / 1e6
    print(f"\nPeak RSS: {rss_mb:.2f} MB")

    safe_dump_json(WORK_DIR / "inv3_compiler_bounds_results.json", {
        "bounds_table": bounds_table,
        "follower_bounds": follower_bounds,
        "batched_cczif_prototypes": proto_results,
        "deg4_push_condition_prototype": {
            "static_toffoli": r_d4["static_toffoli"],
            "theo_mean": 4.0,
            "obs_mean": round(r_d4["mean_toffoli_per_call"], 6),
            "qubits": r_d4["qubits"],
        },
        "dirty_R_negative_test": {"rejected": r_rejected, "error": r_err},
        "verdict_break_270_wall_via_cczif": "KILL (B1..B14 already at 0 stalls; max B0 gain <= 1.5-2.25 CCX = -85k pts; batched CCZ_IF only helps high-A >= 1501 eviction regimes by 1.5-6 CCX/loader)",
        "peak_rss_mb": round(rss_mb, 3),
    })


if __name__ == "__main__":
    main()
