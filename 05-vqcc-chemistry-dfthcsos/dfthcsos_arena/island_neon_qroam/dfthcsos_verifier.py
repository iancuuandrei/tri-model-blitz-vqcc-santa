"""
Zero-Trust Independent Verifier & Cost Evaluator for VQCC Benchmark III (`dfthcsos`).

Verifies a family of K binary `.kmb` circuits (`Angles_0.kmb .. Angles_{K-1}.kmb`) directly
from disk using Google Quantum AI's native C++20 `kickmix` simulator:
  1. Structural audit:
     - Loads each `.kmb` via `km.Circuit.from_file(path, format="kmb")`.
     - Enforces hard per-circuit qubit cap `Q <= 128`.
     - Enforces STRICT ZERO `Z_POW` instructions.
     - Enforces exact named register contract: `"selection"` of width ceil(log2(N + R*B))
       and `"word_0" .. "word_{J-1}"` each of width `beta`, pairwise disjoint.
  2. Exhaustive Fiat-Shamir 64-shot-per-address forward + reverse simulation:
     - Derives deterministic 256-bit PRNG seed from SHA-256 of concatenated `.kmb` bytes.
     - Simulates EVERY valid address `a in [0, N + R*B)` with `shots_per_address = 64`
       using SIMD bit-packed `km.Simulator(..., counting_operations=True)`.
     - Verifies across ALL shots and ALL addresses:
         * `selection` is untouched (`== a`) after every `Angles_k`.
         * All workspace qubits outside `{selection, word_0..word_{J-1}}` return cleanly to `|0>`.
         * ZERO residual phase flips (`read_phase_flipped_across_shots() == 0`) after every `Angles_k`.
         * All 64 stochastic HMR trajectories agree bit-for-bit on `word_0..word_{J-1}`.
         * Reverse traversal (`Angles_{K-1} .. Angles_0`) restores `word_0..word_{J-1}` step by
           step back to `|0>` with clean workspace and zero phase flips.
  3. Zero-trust physics reconstruction & official Benchmark III scoring:
     - Decodes angles ONLY from the words read back out of the `kickmix` simulator.
     - Runs `TreeCoeff(T, theta)` and computes exact `eps_1`, `eps_2`, `Lambda`, `E_SOS`,
       `E_gap`, `lambda_eff` against strict floors (`eps_1, eps_2 <= 0.020 Ha`,
       `Lambda > 49.0 Ha`, `E_gap > 3.914898 Ha`).
     - Computes exact simulated `T_ang_fwd`, `T_ang_rev`, `T_ang_total`, Low et al. (PRX 2025,
       Table 3) `Outer`/`Inner`/`Givens` heuristics, `T_tot`, `Q_tot`, and official score
       `S = lambda_eff * T_tot * Q_tot`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import math
from pathlib import Path
from typing import Any, Sequence

import kickmix as km
import numpy as np

from femoco_model import (
    FeMoCoInstance,
    PhysicsMetrics,
    decode_angles,
    evaluate_dfthc_physics,
    tree_majorana_coefficients,
    validate_givens_tree,
)


HARD_QUBIT_CAP = 128
DEFAULT_SHOTS_PER_ADDRESS = 64


@dataclass
class HeuristicBlackBoxCosts:
    """
    Black-box state-preparation & Givens heuristic cost model following
    Low et al. PRX 15, 041016 (arXiv:2502.15882, Table 3) and arXiv:2610.23832v2 Appendix A.
    """
    nu_out: int
    C_out_single: int
    W_out: int
    nu_in: int
    C_in_single: int
    W_in: int
    C_givens_uniform: int
    C_givens_adaptive: int
    C_select_misc: int
    Q_persistent: int


def compute_black_box_heuristics(
    instance: FeMoCoInstance,
    *,
    J: int,
    beta: int,
    edge_bitwidths: Sequence[int] | None = None,
) -> HeuristicBlackBoxCosts:
    """
    Compute prescribed DF-THC-SOS black-box heuristic costs for fixed (N, R, B, C, J, beta).
    Matches Table 3 of Low et al. (arXiv:2502.15882) and arXiv:2610.23832v2 Sec. 3.3 / App. A.
    """
    N, R, B, C = instance.N, instance.R, instance.B, instance.C
    n_sel = instance.selection_bits
    M_out = N + R * C
    n_out = max(1, (M_out - 1).bit_length())
    n_in = max(1, B.bit_length())  # indexes 0..B (B+1 terms)

    # Alias sampling keep precision (standard 10-bit keep register for chem accuracy)
    b_keep = 10
    b_out_data = n_out + b_keep
    b_in_data = n_in + b_keep + 2  # alt index + keep + sign/identity flags

    # Outer Prep (QROAM coherent alias sampling over M_out = N + R*C terms)
    lam_out = 1 << max(0, int(round(0.5 * math.log2(max(1.0, M_out / b_out_data)))))
    lam_out = min(lam_out, max(1, 1 << (n_out - 1)))
    C_out_single = (
        math.ceil(M_out / lam_out)
        + (lam_out - 1) * b_out_data
        + b_keep  # comparator
        + n_out   # conditional swap to alt
        + int(2 * math.sqrt(M_out))  # measurement-based uncompute
    )
    W_out = lam_out * b_out_data + n_out + b_keep

    # Inner Prep (multiplexed QROAM over R*C*(B+1) entries, workspace capped at balanced footprint)
    M_in_total = R * C * (B + 1)
    # Choose balanced lane count so W_in stays in the ~64-qubit workspace budget
    target_w_in = 64
    lam_in = 1
    while (lam_in * 2) * b_in_data + n_in <= target_w_in and (lam_in * 2) <= (B + 1):
        lam_in *= 2
    C_in_single = (
        math.ceil(M_in_total / lam_in)
        + (lam_in - 1) * b_in_data
        + b_keep
        + n_in
        + int(2 * math.sqrt(M_in_total))
    )
    W_in = lam_in * b_in_data + n_in + b_keep

    # Givens rotation circuits (Appendix A: each t-th Givens rotation is a b_t-bit controlled
    # adder costing 2*b_t - 1 Toffolis; applied forward & reverse = 2 passes over N-1 edges)
    C_givens_uniform = 2 * (N - 1) * (2 * beta - 1)
    if edge_bitwidths is not None:
        C_givens_adaptive = 2 * sum(2 * int(bt) - 1 for bt in edge_bitwidths)
    else:
        C_givens_adaptive = C_givens_uniform

    # Fixed Majorana select + reflection overhead (independent of J, beta)
    C_select_misc = 4 * n_out + 4 * n_in + 8

    # Persistent logical qubits:
    #   2*N system spin-orbitals + beta phase-gradient + outer/inner/selection + flags/alias + J*beta words
    Q_persistent = 2 * N + beta + n_out + n_in + n_sel + 2 * b_keep + 12 + J * beta

    return HeuristicBlackBoxCosts(
        nu_out=2,
        C_out_single=int(C_out_single),
        W_out=int(W_out),
        nu_in=2,
        C_in_single=int(C_in_single),
        W_in=int(W_in),
        C_givens_uniform=int(C_givens_uniform),
        C_givens_adaptive=int(C_givens_adaptive),
        C_select_misc=int(C_select_misc),
        Q_persistent=int(Q_persistent),
    )


@dataclass
class BatchVerifyStats:
    k: int
    kmb_path: str | None
    kmb_bytes: int
    sha256: str
    num_qubits: int
    workspace_qubits: int
    num_bits: int
    static_toffoli: int
    static_ccx: int
    static_cswap: int
    static_ccz: int
    static_cx: int
    static_z_pow: int
    static_ops: int
    reaction_depth: int


@dataclass
class DFTHCSOSVerificationResult:
    valid: bool
    variant: str
    instance_name: str
    N: int
    R: int
    B: int
    C: int
    A: int
    n_sel: int
    J: int
    beta: int
    K: int
    shots_per_address: int
    total_trajectories: int
    seed_sha256: str
    # Circuit metrics (simulated & verified)
    Q_ang_max: int
    W_ang_max: int
    T_ang_fwd_sim: float
    T_ang_rev_sim: float
    T_ang_total_sim: float
    T_ang_static_2x: int
    CNOT_ang_total_2x: int
    ops_ang_total_2x: int
    Z_POW_total: int
    kmb_total_bytes: int
    # Pure angle-oracle spacetime product
    T_ang_x_Q_ang: float
    # Physics metrics
    physics: dict[str, Any]
    # Full DF-THC-SOS block-encoding score
    heuristics: dict[str, Any]
    T_tot: float
    T_tot_adaptive_givens: float
    Q_tot: int
    S_dfthcsos: float
    S_dfthcsos_adaptive_givens: float
    violations: list[str] = field(default_factory=list)
    per_batch: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _extract_reg_qubits(reg_arr: km.array, reg_name: str) -> list[km.q]:
    qs: list[km.q] = []
    for item in reg_arr:
        if not isinstance(item, km.q):
            raise ValueError(f"Register '{reg_name}' contains non-qubit item {item!r}")
        qs.append(item)
    return qs


def verify_angles_kmb_family(
    instance: FeMoCoInstance,
    edges: Sequence[tuple[int, int]],
    kmb_paths_or_circuits: Sequence[str | Path | km.Circuit],
    *,
    variant: str = "unknown",
    shots_per_address: int = DEFAULT_SHOTS_PER_ADDRESS,
    edge_bitwidths: Sequence[int] | None = None,
    address_chunk_size: int = 128,
    salt: bytes = b"vqcc-dfthcsos-island-neon-v1",
) -> DFTHCSOSVerificationResult:
    """
    Zero-trust verification of a complete `Angles_0 .. Angles_{K-1}` family.
    Reads binary `.kmb` files directly from disk if paths are provided, enforces
    `Q <= 128` and ZERO `Z_POW`, exhaustively simulates all `A = N + R*B` addresses
    forward and reverse with `shots_per_address = 64`, reconstructs the DF-THC
    Hamiltonian strictly from simulated register outputs, and computes the exact
    Benchmark III score `S = lambda_eff * T_tot * Q_tot`.
    """
    validate_givens_tree(instance.N, edges)
    A = instance.num_addresses
    n_sel_expected = instance.selection_bits
    violations: list[str] = []

    # 1. Load circuits from disk (or accept in-memory km.Circuit) & hash canonical .kmb bytes
    circuits: list[km.Circuit] = []
    batch_stats: list[BatchVerifyStats] = []
    hasher = hashlib.sha256(salt)
    total_kmb_bytes = 0

    for k, src in enumerate(kmb_paths_or_circuits):
        if isinstance(src, (str, Path)):
            p = Path(src)
            raw = p.read_bytes()
            c = km.Circuit.from_file(p, format="kmb")
            path_str = str(p.resolve())
        else:
            c = src
            import io
            buf = io.BytesIO()
            c.to_file(buf, format="kmb")
            raw = buf.getvalue()
            path_str = None

        digest = hashlib.sha256(raw).hexdigest()
        hasher.update(raw)
        total_kmb_bytes += len(raw)
        circuits.append(c)

        st = c.operation_statistics()
        z_pow = int(st["Z_POW"])
        if c.num_qubits > HARD_QUBIT_CAP:
            violations.append(
                f"Angles_{k}: num_qubits={c.num_qubits} exceeds hard cap {HARD_QUBIT_CAP}"
            )
        if z_pow != 0:
            violations.append(f"Angles_{k}: contains {z_pow} forbidden Z_POW instructions")

        batch_stats.append(
            BatchVerifyStats(
                k=k,
                kmb_path=path_str,
                kmb_bytes=len(raw),
                sha256=digest,
                num_qubits=int(c.num_qubits),
                workspace_qubits=0,  # filled after register check
                num_bits=int(c.num_bits),
                static_toffoli=int(st.num_toffoli_like),
                static_ccx=int(st["CCX"]),
                static_cswap=int(st["CSWAP"]),
                static_ccz=int(st["CCZ"]),
                static_cx=int(st["CX"]),
                static_z_pow=z_pow,
                static_ops=int(st.num_instructions),
                reaction_depth=0,
            )
        )

    K = len(circuits)
    if K == 0:
        raise ValueError("Empty Angles_k circuit list")

    # 2. Verify named register contract across all K circuits & infer (J, beta) from registers
    reg0 = circuits[0].register_data
    if "selection" not in reg0:
        raise ValueError("Angles_0 missing required named register 'selection'")
    sel0 = _extract_reg_qubits(reg0["selection"], "selection")
    if len(sel0) != n_sel_expected:
        violations.append(
            f"Angles_0: 'selection' width {len(sel0)} != ceil(log2(N+RB))={n_sel_expected}"
        )

    word_names: list[str] = []
    j_idx = 0
    while f"word_{j_idx}" in reg0:
        word_names.append(f"word_{j_idx}")
        j_idx += 1
    J = len(word_names)
    if J == 0:
        raise ValueError("Angles_0 missing required named register 'word_0'")
    expected_K = (instance.N - 1 + J - 1) // J
    if K != expected_K:
        violations.append(f"Expected K=ceil((N-1)/J)={expected_K} circuits, got {K}")

    beta = len(_extract_reg_qubits(reg0["word_0"], "word_0"))
    if beta < 2:
        violations.append(f"Invalid angle bit-width beta={beta} < 2")

    # Verify every circuit Angles_k declares matching selection & word_0..word_{J-1} registers
    # and compute per-circuit workspace qubits
    per_circuit_io: list[tuple[list[km.q], list[list[km.q]], list[km.q]]] = []
    for k, c in enumerate(circuits):
        rdata = c.register_data
        if "selection" not in rdata:
            violations.append(f"Angles_{k}: missing 'selection' register")
            continue
        sel_q = _extract_reg_qubits(rdata["selection"], "selection")
        if len(sel_q) != len(sel0):
            violations.append(f"Angles_{k}: selection width mismatch ({len(sel_q)} vs {len(sel0)})")
        w_qs: list[list[km.q]] = []
        used_ids: set[int] = {int(str(q)[1:]) for q in sel_q}
        if len(used_ids) != len(sel_q):
            violations.append(f"Angles_{k}: duplicate qubits in 'selection'")
        for j in range(J):
            wn = f"word_{j}"
            if wn not in rdata:
                violations.append(f"Angles_{k}: missing register '{wn}'")
                w_qs.append([])
                continue
            wq = _extract_reg_qubits(rdata[wn], wn)
            if len(wq) != beta:
                violations.append(f"Angles_{k}: '{wn}' width {len(wq)} != beta={beta}")
            for q in wq:
                qid = int(str(q)[1:])
                if qid in used_ids:
                    violations.append(f"Angles_{k}: qubit {q} aliased across I/O registers")
                used_ids.add(qid)
            w_qs.append(wq)
        # Also verify identical qubit indices for I/O registers across batches so they compose
        # cleanly in-place without relabeling!
        if k > 0 and (sel_q != per_circuit_io[0][0] or w_qs != per_circuit_io[0][1]):
            violations.append(
                f"Angles_{k}: I/O register qubit IDs differ from Angles_0 (in-place composition broken)"
            )
        ws_qs = [km.q(qid) for qid in range(c.num_qubits) if qid not in used_ids]
        batch_stats[k].workspace_qubits = len(ws_qs)
        per_circuit_io.append((sel_q, w_qs, ws_qs))

    seed_hex = hasher.hexdigest()
    seed_int = int(seed_hex, 16)

    # 3. Exhaustive Fiat-Shamir forward & reverse simulation across ALL A addresses x 64 shots
    #    Check consistency across all 64 shots, clean workspace, unchanged selection, ZERO phase flip!
    recovered_words = np.zeros((A, K, J), dtype=np.int64)
    total_tof_fwd = 0
    total_tof_rev = 0
    total_trajectories = A * shots_per_address

    sel_q0, word_qs0, _ = per_circuit_io[0]
    all_word_flat0 = [q for wq in word_qs0 for q in wq]
    max_num_qubits = max(c.num_qubits for c in circuits)
    io_ids = {int(str(q)[1:]) for q in sel_q0} | {int(str(q)[1:]) for q in all_word_flat0}
    all_ws_qubits = [km.q(qid) for qid in range(max_num_qubits) if qid not in io_ids]

    shot_block_mask = (1 << shots_per_address) - 1
    sim_ok = True

    bit_weights = (1 << np.arange(beta, dtype=np.int64))  # (beta,)

    if not any("missing" in v or "width" in v or "aliased" in v for v in violations):
        sel_arr = km.array(sel_q0)
        word_arr = km.array(all_word_flat0)
        ws_arr = km.array(all_ws_qubits) if all_ws_qubits else None

        for chunk_idx, a_start in enumerate(range(0, A, address_chunk_size)):
            a_end = min(a_start + address_chunk_size, A)
            n_addrs = a_end - a_start
            batch_shots = n_addrs * shots_per_address

            # Derive independent deterministic 256-bit seed per chunk from Fiat-Shamir hash
            chunk_seed = int(
                hashlib.sha256(seed_hex.encode() + f":{chunk_idx}".encode()).hexdigest(), 16
            )
            sim = km.Simulator(batch_size=batch_shots, seed=chunk_seed, counting_operations=True)

            # Vectorized selection initialization via bool array (n_sel, batch_shots)
            addrs_vec = np.arange(a_start, a_end, dtype=np.int64)
            sel_bool_per_addr = ((addrs_vec[None, :] >> np.arange(len(sel_q0), dtype=np.int64)[:, None]) & 1).astype(np.bool_)
            sel_init_bool = np.repeat(sel_bool_per_addr, shots_per_address, axis=1)
            sim.write_across_shots(sel_arr, sel_init_bool)

            # ---- FORWARD PASS: Angles_0 -> Angles_1 -> ... -> Angles_{K-1} ----
            for k in range(K):
                sim.clear_operation_statistics()
                sim.do(circuits[k])
                total_tof_fwd += int(sim.operation_statistics().num_toffoli_like)

                # Verify ZERO phase flip across all shots (and no non-pi phases!)
                try:
                    pf = sim.read_phase_flipped_across_shots(out=int)
                except ValueError as exc:
                    violations.append(
                        f"Forward Angles_{k} (addrs {a_start}..{a_end-1}): non-pi phase detected ({exc})"
                    )
                    sim_ok = False
                    break
                if pf != 0:
                    violations.append(
                        f"Forward Angles_{k} (addrs {a_start}..{a_end-1}): non-zero phase kickback!"
                    )
                    sim_ok = False
                    break

                # Verify `selection` unchanged
                if not np.array_equal(sim.read_across_shots(sel_arr), sel_init_bool):
                    violations.append(
                        f"Forward Angles_{k} (addrs {a_start}..{a_end-1}): selection register corrupted!"
                    )
                    sim_ok = False
                    break

                # Verify ALL workspace qubits returned cleanly to |0>
                if ws_arr is not None:
                    ws_bool = sim.read_across_shots(ws_arr)
                    if np.any(ws_bool):
                        dirty_idx = np.flatnonzero(np.any(ws_bool, axis=1))
                        dirty = [str(all_ws_qubits[int(idx)]) for idx in dirty_idx[:5]]
                        violations.append(
                            f"Forward Angles_{k} (addrs {a_start}..{a_end-1}): dirty workspace {dirty}!"
                        )
                        sim_ok = False
                        break

                # Vectorized 64-shot consistency check & word decoding!
                word_bool = sim.read_across_shots(word_arr)  # (J*beta, n_addrs*shots)
                w4 = word_bool.reshape(J, beta, n_addrs, shots_per_address)
                if not np.all(w4 == w4[:, :, :, :1]):
                    violations.append(
                        f"Forward Angles_{k} (addrs {a_start}..{a_end-1}): inconsistent words across {shots_per_address} shots!"
                    )
                    sim_ok = False
                    break
                # Decode (J, beta, n_addrs) -> (n_addrs, J)
                decoded_chunk = np.tensordot(w4[:, :, :, 0].astype(np.int64), bit_weights, axes=([1], [0])).T
                recovered_words[a_start:a_end, k, :] = decoded_chunk

            if not sim_ok:
                break

            # ---- REVERSE PASS: Angles_{K-1} -> ... -> Angles_1 -> Angles_0 ----
            for k in range(K - 1, -1, -1):
                sim.clear_operation_statistics()
                sim.do(circuits[k])
                total_tof_rev += int(sim.operation_statistics().num_toffoli_like)

                try:
                    pf_rev = sim.read_phase_flipped_across_shots(out=int)
                except ValueError as exc:
                    violations.append(
                        f"Reverse Angles_{k} (addrs {a_start}..{a_end-1}): non-pi phase detected ({exc})"
                    )
                    sim_ok = False
                    break
                if pf_rev != 0:
                    violations.append(
                        f"Reverse Angles_{k} (addrs {a_start}..{a_end-1}): non-zero phase kickback!"
                    )
                    sim_ok = False
                    break

                if not np.array_equal(sim.read_across_shots(sel_arr), sel_init_bool):
                    violations.append(
                        f"Reverse Angles_{k} (addrs {a_start}..{a_end-1}): selection register corrupted!"
                    )
                    sim_ok = False
                    break

                if ws_arr is not None:
                    ws_bool = sim.read_across_shots(ws_arr)
                    if np.any(ws_bool):
                        dirty_idx = np.flatnonzero(np.any(ws_bool, axis=1))
                        dirty = [str(all_ws_qubits[int(idx)]) for idx in dirty_idx[:5]]
                        violations.append(
                            f"Reverse Angles_{k} (addrs {a_start}..{a_end-1}): dirty workspace {dirty}!"
                        )
                        sim_ok = False
                        break

                # Verify words match previous batch (or 0 after k == 0) across all 64 shots!
                word_bool = sim.read_across_shots(word_arr)
                if k == 0:
                    if np.any(word_bool):
                        violations.append(
                            f"Reverse Angles_0 (addrs {a_start}..{a_end-1}): word registers not cleared to |0>!"
                        )
                        sim_ok = False
                        break
                else:
                    w4 = word_bool.reshape(J, beta, n_addrs, shots_per_address)
                    if not np.all(w4 == w4[:, :, :, :1]):
                        violations.append(
                            f"Reverse Angles_{k} (addrs {a_start}..{a_end-1}): inconsistent reverse shots!"
                        )
                        sim_ok = False
                        break
                    rev_chunk = np.tensordot(w4[:, :, :, 0].astype(np.int64), bit_weights, axes=([1], [0])).T
                    if not np.array_equal(rev_chunk, recovered_words[a_start:a_end, k - 1, :]):
                        violations.append(
                            f"Reverse Angles_{k} (addrs {a_start}..{a_end-1}): did not restore batch {k-1}!"
                        )
                        sim_ok = False
                        break

            if not sim_ok:
                break

    # 4. Reconstruct all A unit vectors strictly from simulator-recovered words & verify physics!
    n_edges = instance.N - 1
    flat_words = recovered_words.reshape(A, K * J)[:, :n_edges]
    # Check deterministic zero padding on unused tail slots (if K*J > n_edges)
    if K * J > n_edges:
        pad_slice = recovered_words.reshape(A, K * J)[:, n_edges:]
        if np.any(pad_slice != 0):
            violations.append("Non-zero padding word found for edge index t >= N-1!")

    decoded_angles = decode_angles(flat_words, beta)
    decoded_vectors = tree_majorana_coefficients(instance.N, edges, decoded_angles)
    phys: PhysicsMetrics = evaluate_dfthc_physics(instance, decoded_vectors)
    violations.extend(phys.violations)

    # 5. Aggregate simulated & static circuit costs and official Benchmark III score
    T_ang_fwd_sim = total_tof_fwd / float(total_trajectories)
    T_ang_rev_sim = total_tof_rev / float(total_trajectories)
    T_ang_total_sim = T_ang_fwd_sim + T_ang_rev_sim
    T_ang_static_2x = 2 * sum(bs.static_toffoli for bs in batch_stats)
    CNOT_ang_total_2x = 2 * sum(bs.static_cx for bs in batch_stats)
    ops_ang_total_2x = 2 * sum(bs.static_ops for bs in batch_stats)
    Z_POW_total = sum(bs.static_z_pow for bs in batch_stats)
    Q_ang_max = max(bs.num_qubits for bs in batch_stats)
    W_ang_max = max(bs.workspace_qubits for bs in batch_stats)

    # Automatically infer actual effective edge bit-widths from simulator-recovered words
    # (for adaptive Givens reporting — zero trust, derived strictly from circuit outputs!)
    if edge_bitwidths is None:
        inferred_bt: list[int] = []
        for t in range(n_edges):
            col = flat_words[:, t]
            or_all = int(np.bitwise_or.reduce(col)) if len(col) > 0 else 0
            if or_all == 0:
                inferred_bt.append(1)
            else:
                # Active span from lowest set bit to highest set bit
                msb = or_all.bit_length()
                lsb = (or_all & -or_all).bit_length() - 1
                inferred_bt.append(max(1, msb - lsb))
        edge_bitwidths_use = inferred_bt
    else:
        edge_bitwidths_use = list(edge_bitwidths)

    heur = compute_black_box_heuristics(
        instance, J=J, beta=beta, edge_bitwidths=edge_bitwidths_use
    )

    T_tot = (
        T_ang_total_sim
        + heur.nu_out * heur.C_out_single
        + heur.nu_in * heur.C_in_single
        + heur.C_givens_uniform
        + heur.C_select_misc
    )
    T_tot_adaptive = (
        T_ang_total_sim
        + heur.nu_out * heur.C_out_single
        + heur.nu_in * heur.C_in_single
        + heur.C_givens_adaptive
        + heur.C_select_misc
    )
    Q_tot = heur.Q_persistent + max(heur.W_out, heur.W_in, W_ang_max)

    valid = len(violations) == 0
    if valid:
        S_score = phys.lambda_eff * T_tot * float(Q_tot)
        S_score_adaptive = phys.lambda_eff * T_tot_adaptive * float(Q_tot)
    else:
        S_score = float("inf")
        S_score_adaptive = float("inf")

    return DFTHCSOSVerificationResult(
        valid=valid,
        variant=variant,
        instance_name=instance.name,
        N=instance.N,
        R=instance.R,
        B=instance.B,
        C=instance.C,
        A=A,
        n_sel=n_sel_expected,
        J=J,
        beta=beta,
        K=K,
        shots_per_address=shots_per_address,
        total_trajectories=total_trajectories,
        seed_sha256=seed_hex,
        Q_ang_max=Q_ang_max,
        W_ang_max=W_ang_max,
        T_ang_fwd_sim=T_ang_fwd_sim,
        T_ang_rev_sim=T_ang_rev_sim,
        T_ang_total_sim=T_ang_total_sim,
        T_ang_static_2x=T_ang_static_2x,
        CNOT_ang_total_2x=CNOT_ang_total_2x,
        ops_ang_total_2x=ops_ang_total_2x,
        Z_POW_total=Z_POW_total,
        kmb_total_bytes=total_kmb_bytes,
        T_ang_x_Q_ang=T_ang_total_sim * float(Q_ang_max),
        physics=asdict(phys),
        heuristics=asdict(heur),
        T_tot=T_tot,
        T_tot_adaptive_givens=T_tot_adaptive,
        Q_tot=Q_tot,
        S_dfthcsos=S_score,
        S_dfthcsos_adaptive_givens=S_score_adaptive,
        violations=violations,
        per_batch=[asdict(bs) for bs in batch_stats],
    )
