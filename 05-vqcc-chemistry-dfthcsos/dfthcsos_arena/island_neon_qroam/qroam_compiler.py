"""
Clifford+T / Toffoli QROAM Compiler for VQCC Benchmark III (`dfthcsos`) `Angles_k` `.kmb` Oracles.

Implements 4 progressive, bit-exact circuit-level optimization tiers — ALL strictly obeying:
  - Total qubits Q <= 128 per `Angles_k` circuit
  - ZERO `Z_POW` instructions (pure reversible classical + Clifford + Toffoli/CSWAP + HMR)
  - 100% clean workspace ancilla uncomputation with ZERO phase kickback residual
  - True self-inverse XOR semantics: |a>|z> -> |a>|z ^ Delta_theta_a^[k]> for arbitrary |z>

Variants:
  - v0_unary_qrom:
      Standard Babbush unary-iteration QROM (baseline).
  - v1_selectswap_128cap:
      Clean SelectSwap QROAM (both lambda-lane 1-swap and (lambda-1)-lane 2-swap modes)
      with Berry et al. (2019) measurement-based phase uncomputation (`binary_to_unary` +
      classically-controlled Z phase table + 0-Toffoli `unary_to_binary`), automatically
      tuning (mode, lambda, h) inside Q <= 128 to minimize Toffoli count.
  - v2_gray_bitplane_cse:
      All of v1 PLUS:
        (a) Exact F2 affine column-space compression via zero-Toffoli, zero-ancilla
            pre/post CNOT basis conjugation (reduces active width W -> rank r <= W,
            saving CSWAP Toffolis AND unlocking larger lambda under the 128-qubit cap!).
        (b) Adaptive binary-tree QROM with exact constant/zero/don't-care subtree
            pruning (0 Toffolis on constant subtrees, uses only n_hi - 1 tree ancillas)
            and optimal per-bit tree-DP CNOT folding!
        (c) Gray-code block address bijection (0-Toffoli CNOT map on high address bits)
            and Russian-Peasants / Patel-Markov-Hayes iterative column-XOR CNOT fusion!
  - v3_sign_magnitude_pruned:
      Physics-aware co-compiler combining:
        (a) Z2 vector sign-gauge canonicalization on the path Givens tree so EVERY angle
            lies in [0, pi) -> MSB is identically 0 across all 75 edges and all A addresses!
        (b) Minimum global angle precision beta and greedy sensitivity-guided per-edge
            LSB truncation + small-angle zero-snapping within strict eps_1, eps_2 <= 0.019 Ha!
        (c) Precision-aligned batch slot packing so truncated LSB planes remain zero
            across XOR differences Delta_theta_a^[k], feeding directly into the v2 QROAM engine!
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Sequence

import kickmix as km
import numpy as np

from femoco_model import (
    FEMOCO_EPS_MAX,
    FeMoCoInstance,
    build_balanced_tree,
    build_delta_angle_batches,
    build_path_tree,
    canonicalize_vector_signs_for_path,
    decode_angles,
    evaluate_dfthc_physics,
    extract_givens_angles,
    get_all_ideal_vectors,
    get_internal_edge_mask,
    quantize_angles,
    refine_quantized_angles_for_vectors,
    tree_majorana_coefficients,
)


VariantName = Literal[
    "v0_unary_qrom",
    "v1_selectswap_128cap",
    "v2_gray_bitplane_cse",
    "v3_sign_magnitude_pruned",
]


@dataclass
class BatchCompileMeta:
    k: int
    variant: str
    mode: str
    lam: int
    uncompute_h: int
    W_total: int
    W_active: int
    W_rank: int
    use_gray: bool
    cse_cnots_saved: int
    pruned_subtrees: int
    num_qubits: int
    num_bits: int
    num_toffoli: int
    num_ccx: int
    num_cswap: int
    num_cx: int
    num_z_pow: int
    num_ops: int
    reaction_depth: int


# ---------------------------------------------------------------------------
# Bit-Vector Helpers (Arbitrary Width > 64 Supported via Python ints)
# ---------------------------------------------------------------------------


def _to_int_list(table: Sequence[int] | np.ndarray) -> list[int]:
    return [int(x) for x in table]


def _extract_bit_matrix(table: list[int], width: int) -> np.ndarray:
    """Return uint8 matrix of shape (len(table), width) with entry [a, b] = (table[a] >> b) & 1."""
    A = len(table)
    mat = np.zeros((A, width), dtype=np.uint8)
    for b in range(width):
        mask = 1 << b
        col = [1 if (val & mask) else 0 for val in table]
        mat[:, b] = col
    return mat


def _pack_bit_matrix(mat: np.ndarray) -> list[int]:
    """Pack uint8 matrix (A, width) into list[int] of length A."""
    A, width = mat.shape
    out = [0] * A
    for b in range(width):
        col = mat[:, b]
        nz = np.flatnonzero(col)
        bit = 1 << b
        for a in nz.tolist():
            out[a] |= bit
    return out


# ---------------------------------------------------------------------------
# Low-Level Verified Kickmix Primitives
# ---------------------------------------------------------------------------


def emit_swap_with_zero(
    builder: km.CircuitBuilder,
    sel_lo: Sequence[km.q],
    lanes: list[list[km.q]],
) -> None:
    """
    Forward SwapWithZero on lambda = 2^ell lanes of equal width w.
    Moves lane `sel_lo` into lane 0 using exactly (lambda - 1) * w CSWAP gates.
    """
    ell = len(sel_lo)
    if ell == 0 or not lanes or len(lanes[0]) == 0:
        return
    for s in range(ell - 1, -1, -1):
        stride = 1 << s
        ctrl = sel_lo[s]
        for j in range(stride):
            builder.cswap(ctrl, lanes[j], lanes[j + stride])


def emit_swap_with_zero_inv(
    builder: km.CircuitBuilder,
    sel_lo: Sequence[km.q],
    lanes: list[list[km.q]],
) -> None:
    """
    Exact inverse of `emit_swap_with_zero`.
    Moves lane 0 into lane `sel_lo` using exactly (lambda - 1) * w CSWAP gates.
    """
    ell = len(sel_lo)
    if ell == 0 or not lanes or len(lanes[0]) == 0:
        return
    for s in range(ell):
        stride = 1 << s
        ctrl = sel_lo[s]
        for j in range(stride - 1, -1, -1):
            builder.cswap(ctrl, lanes[j], lanes[j + stride])


def swap_with_zero_lane_perm(ell: int) -> list[list[int]]:
    """
    Return table `perm[a_lo][slot] = orig_lane` describing which original lane
    occupies `slot` after `emit_swap_with_zero` for each `a_lo in range(2**ell)`.
    Always satisfies `perm[a_lo][0] == a_lo`.
    """
    lam = 1 << ell
    perms: list[list[int]] = []
    for a_lo in range(lam):
        state = list(range(lam))
        for s in range(ell - 1, -1, -1):
            if (a_lo >> s) & 1:
                stride = 1 << s
                for j in range(stride):
                    state[j], state[j + stride] = state[j + stride], state[j]
        assert state[0] == a_lo
        perms.append(state)
    return perms


def emit_binary_to_unary(builder: km.CircuitBuilder, u: list[km.q], h: int) -> None:
    """
    In-place one-hot decoder: given u[0..h-1] = binary `v` and u[h..2^h-1] = |0>,
    produces u[v] = |1> and u[j != v] = |0> using exactly (2^h - h - 1) CSWAP gates.
    """
    if h == 0:
        builder.x(u[0])
        return
    assert len(u) == (1 << h)
    # Reset ancillas u[h..] as a clean assertion
    if len(u) > h:
        builder.reset(u[h:])
    for k in range(h - 1, -1, -1):
        builder.swap(u[k], u[(2 << k) - 1])
    builder.x(u[0])
    for k in range(h):
        m = 1 << k
        c = 2 * m - 1
        for j in range(m - 1):
            builder.cswap(u[c], u[j], u[j + m])
        for j in range(m - 1):
            builder.cx(u[j + m], u[c])
        builder.cx(u[c], u[m - 1])


def emit_unary_to_binary(builder: km.CircuitBuilder, u: list[km.q], h: int) -> None:
    """
    Measurement-based inverse of `emit_binary_to_unary`:
    Restores u[0..h-1] = binary `v` and u[h..2^h-1] = |0> with ZERO Toffoli gates
    and ZERO residual phase error (uses HMR + classically-controlled CZ via `del_and`).
    """
    if h == 0:
        builder.x(u[0])
        return
    assert len(u) == (1 << h)
    for k in range(h - 1, -1, -1):
        m = 1 << k
        c = 2 * m - 1
        builder.cx(u[c], u[m - 1])
        for j in range(m - 2, -1, -1):
            builder.cx(u[j + m], u[c])
        for j in range(m - 2, -1, -1):
            builder.cx(u[j + m], u[j])
            builder.del_and(u[c], u[j], u[j + m])
    builder.x(u[0])
    for k in range(h):
        builder.swap(u[k], u[(2 << k) - 1])


def _solve_tree_dp_for_bit(vals: list[int | None]) -> tuple[dict[tuple[int, int], int], int]:
    """
    Exact O(M) dynamic programming for minimum CNOT placement of a single bit across
    a complete binary tree of size `2^n` with optional `None` (don't-care) leaves.

    At each tree node (node_idx, depth), we may optionally emit a CX from that node's
    control qubit, flipping the polarity of all leaves in its subtree.
    Returns:
      (emit_at_node, total_cnots) where `emit_at_node[(l, r)] in {0, 1}`.
    """
    size = len(vals)
    # Build bottom-up over intervals [l, r)
    # cost0 = min CNOTs to realize subtree with incoming flip=0
    # cost1 = min CNOTs to realize subtree with incoming flip=1
    nodes_cost: dict[tuple[int, int], tuple[int, int]] = {}
    nodes_flip: dict[tuple[int, int], tuple[int, int]] = {}  # choice for incoming (0, 1)

    # Leaves
    for i, v in enumerate(vals):
        key = (i, i + 1)
        if v is None:
            nodes_cost[key] = (0, 0)
            nodes_flip[key] = (0, 0)
        else:
            # If incoming==v: 0 CNOTs (no emit); if incoming!=v: 1 CNOT (emit here)
            nodes_cost[key] = (v, 1 - v)
            nodes_flip[key] = (v, 1 - v)

    step = 2
    while step <= size:
        for l in range(0, size, step):
            r = l + step
            mid = l + (step >> 1)
            lc0, lc1 = nodes_cost[(l, mid)]
            rc0, rc1 = nodes_cost[(mid, r)]
            # Incoming 0: either don't emit (lc0 + rc0) or emit (1 + lc1 + rc1)
            no0 = lc0 + rc0
            yes0 = 1 + lc1 + rc1
            if yes0 < no0:
                c0, f0 = yes0, 1
            else:
                c0, f0 = no0, 0
            # Incoming 1: either don't emit (lc1 + rc1) or emit (1 + lc0 + rc0)
            no1 = lc1 + rc1
            yes1 = 1 + lc0 + rc0
            if yes1 < no1:
                c1, f1 = yes1, 1
            else:
                c1, f1 = no1, 0
            nodes_cost[(l, r)] = (c0, c1)
            nodes_flip[(l, r)] = (f0, f1)
        step <<= 1

    # Reconstruct top-down starting with incoming=0
    emit_map: dict[tuple[int, int], int] = {}

    def _trace(l: int, r: int, incoming: int) -> None:
        do_flip = nodes_flip[(l, r)][incoming]
        if do_flip:
            emit_map[(l, r)] = 1
        new_in = incoming ^ do_flip
        if r - l > 1:
            mid = (l + r) >> 1
            _trace(l, mid, new_in)
            _trace(mid, r, new_in)

    _trace(0, size, 0)
    return emit_map, nodes_cost[(0, size)][0]


def _gray_prefix_table(table: list[int], n_addr: int, g_bits: int) -> list[int | None]:
    """
    Apply Gray-code permutation to the lowest `g_bits` of the `n_addr`-bit address:
        addr = (hi << g_bits) | lo  -->  gray_addr = (hi << g_bits) | Gray(lo).
    Maps every 2^g_bits-aligned block onto itself so out-of-range indices (>= M) stay
    localized in the final block as `None` (don't-care)!
    """
    full_size = 1 << n_addr
    M = len(table)
    mask_lo = (1 << g_bits) - 1
    out: list[int | None] = [None] * full_size
    for g_addr in range(full_size):
        hi = g_addr >> g_bits
        lo_orig = _gray_inv(g_addr & mask_lo)
        orig = (hi << g_bits) | lo_orig
        if orig < M:
            out[g_addr] = table[orig]
    return out


def _choose_best_gray_prefix_bits(table: list[int], n_addr: int) -> int:
    """
    Pick Gray-code prefix width `g in {0, 2, ..., n_addr}` that minimizes adjacent-pair
    XOR Hamming weight (proxy for tree-DP CNOT cost) WITHOUT increasing active leaf blocks!
    For non-power-of-2 M, only considers `g` where `2^g` divides M cleanly (or `g == 0`),
    guaranteeing ZERO extra Toffolis!
    """
    M = len(table)
    if n_addr < 2 or M < 4:
        return 0

    def _pair_xor_weight(arr: list[int | None]) -> int:
        tot = 0
        for i in range(0, len(arr), 2):
            a, b = arr[i], arr[i + 1]
            if a is not None and b is not None:
                tot += (a ^ b).bit_count()
        return tot

    base_padded: list[int | None] = list(table) + [None] * ((1 << n_addr) - M)
    best_score = _pair_xor_weight(base_padded)
    best_g = 0
    for g in range(2, n_addr + 1):
        block = 1 << g
        if M % block != 0:
            continue
        gt = _gray_prefix_table(table, n_addr, g)
        sc = _pair_xor_weight(gt)
        if sc < best_score:
            best_score = sc
            best_g = g
    return best_g


def emit_pruned_qrom_tree(
    builder: km.CircuitBuilder,
    address: Sequence[km.q],
    targets: Sequence[km.q],
    table: Sequence[int | None],
    *,
    use_tree_dp_cnot: bool = True,
) -> int:
    """
    Adaptive binary-tree QROM XOR emitter:
        |a>|z> -> |a>|z ^ table[a]>   for all defined (non-None) a in [0, len(table)).

    Key advantages over naive unary iteration:
      1. Pure XOR (NEVER resets `targets`).
      2. Uses only `max(0, len(address) - 1)` clean ancillas (root uses MSB directly!).
      3. Prunes EVERY constant / all-zero / don't-care subtree with ZERO Toffolis!
      4. Optionally runs optimal per-bit tree-DP CNOT folding (when a subtree is already
         active) to cut CNOT fanout dramatically without adding any Toffolis!

    Returns:
      Number of pruned non-trivial subtrees (for telemetry).
    """
    n_addr = len(address)
    n_tgt = len(targets)
    M = len(table)
    if n_tgt == 0 or M == 0:
        return 0
    if n_addr == 0:
        val = table[0]
        if val:
            for b in range(n_tgt):
                if (val >> b) & 1:
                    builder.x(targets[b])
        return 0

    full_size = 1 << n_addr
    # Pad beyond M with None (don't-care!)
    padded: list[int | None] = list(table) + [None] * (full_size - M)

    # Step 1: Identify maximal constant subtrees first (for Toffoli optimality!)
    # A subtree [l, r) is constant if all non-None values in [l, r) are equal.
    const_val: dict[tuple[int, int], int | None] = {}
    is_const: dict[tuple[int, int], bool] = {}

    for i, v in enumerate(padded):
        is_const[(i, i + 1)] = True
        const_val[(i, i + 1)] = v

    step = 2
    while step <= full_size:
        for l in range(0, full_size, step):
            r = l + step
            mid = l + (step >> 1)
            lc, rc = is_const[(l, mid)], is_const[(mid, r)]
            lv, rv = const_val[(l, mid)], const_val[(mid, r)]
            if lc and rc and (lv is None or rv is None or lv == rv):
                is_const[(l, r)] = True
                const_val[(l, r)] = lv if lv is not None else rv
            else:
                is_const[(l, r)] = False
                const_val[(l, r)] = None
        step <<= 1

    # Step 2: Build per-node bit emission schedule.
    # For each bit b, run tree-DP ONLY over the active (non-pruned) tree topology so
    # we NEVER wake up a pruned constant subtree!
    node_masks: dict[tuple[int, int], int] = {}

    if use_tree_dp_cnot:
        # Collect active-tree structure (pruned constant nodes become leaves of the active tree!)
        for b in range(n_tgt):
            bit_mask = 1 << b
            c_cost: dict[tuple[int, int], tuple[int, int]] = {}
            c_flip: dict[tuple[int, int], tuple[int, int]] = {}

            def _dp(l: int, r: int) -> tuple[int, int]:
                if is_const[(l, r)]:
                    v_all = const_val[(l, r)]
                    if v_all is None:
                        c_cost[(l, r)] = (0, 0)
                        c_flip[(l, r)] = (0, 0)
                    else:
                        vb = 1 if (v_all & bit_mask) else 0
                        c_cost[(l, r)] = (vb, 1 - vb)
                        c_flip[(l, r)] = (vb, 1 - vb)
                    return c_cost[(l, r)]
                mid = (l + r) >> 1
                lc0, lc1 = _dp(l, mid)
                rc0, rc1 = _dp(mid, r)
                # Check if either child is entirely None (don't-care)
                no0, yes0 = lc0 + rc0, 1 + lc1 + rc1
                c0, f0 = (yes0, 1) if yes0 < no0 else (no0, 0)
                no1, yes1 = lc1 + rc1, 1 + lc0 + rc0
                c1, f1 = (yes1, 1) if yes1 < no1 else (no1, 0)
                c_cost[(l, r)] = (c0, c1)
                c_flip[(l, r)] = (f0, f1)
                return (c0, c1)

            _dp(0, full_size)

            def _apply(l: int, r: int, incoming: int) -> None:
                do_flip = c_flip[(l, r)][incoming]
                if do_flip:
                    node_masks[(l, r)] = node_masks.get((l, r), 0) | bit_mask
                if not is_const[(l, r)]:
                    new_in = incoming ^ do_flip
                    mid = (l + r) >> 1
                    _apply(l, mid, new_in)
                    _apply(mid, r, new_in)

            _apply(0, full_size, 0)
    else:
        # Direct constant-subtree emission (only at pruned leaves)
        def _direct(l: int, r: int) -> None:
            if is_const[(l, r)]:
                v = const_val[(l, r)]
                if v:
                    node_masks[(l, r)] = v
                return
            mid = (l + r) >> 1
            _direct(l, mid)
            _direct(mid, r)

        _direct(0, full_size)

    # Precompute which subtrees have any non-zero mask inside them (so empty subtrees are skipped!)
    subtree_has_work: dict[tuple[int, int], bool] = {}

    def _mark_work(l: int, r: int) -> bool:
        has_here = node_masks.get((l, r), 0) != 0
        if is_const[(l, r)]:
            subtree_has_work[(l, r)] = has_here
            return has_here
        mid = (l + r) >> 1
        lw = _mark_work(l, mid)
        rw = _mark_work(mid, r)
        res = has_here or lw or rw
        subtree_has_work[(l, r)] = res
        return res

    if not _mark_work(0, full_size):
        return 1

    # Allocate at most (n_addr - 1) clean ancillas lazily as needed by actual recursion depth
    anc_pool: list[km.q] = []
    pruned_count = 0

    def _emit_mask(ctrl: km.q | bool, mask: int) -> None:
        if mask == 0:
            return
        if ctrl is True:
            for b in range(n_tgt):
                if (mask >> b) & 1:
                    builder.x(targets[b])
        else:
            for b in range(n_tgt):
                if (mask >> b) & 1:
                    builder.cx(ctrl, targets[b])

    def _recurse(l: int, r: int, bit_idx: int, ctrl: km.q | bool, depth: int) -> None:
        nonlocal pruned_count
        if not subtree_has_work.get((l, r), False):
            if r - l >= 2:
                pruned_count += 1
            return
        _emit_mask(ctrl, node_masks.get((l, r), 0))
        if is_const[(l, r)]:
            if r - l >= 2:
                pruned_count += 1
            return

        mid = (l + r) >> 1
        left_w = subtree_has_work.get((l, mid), False)
        right_w = subtree_has_work.get((mid, r), False)
        if not left_w and not right_w:
            if r - l >= 2:
                pruned_count += 1
            return

        a_q = address[bit_idx]
        if ctrl is True:
            # Root level: ZERO Toffolis and ZERO ancillas!
            if left_w:
                builder.x(a_q)
                _recurse(l, mid, bit_idx - 1, a_q, depth)
                builder.x(a_q)
            if right_w:
                _recurse(mid, r, bit_idx - 1, a_q, depth)
            return

        # Need 1 clean ancilla at this depth
        while len(anc_pool) <= depth:
            anc_pool.append(builder.alloc_qubits(1)[0])
        child = anc_pool[depth]

        if left_w and right_w:
            builder.x(a_q)
            builder.init_and(ctrl, a_q, child)
            builder.x(a_q)
            _recurse(l, mid, bit_idx - 1, child, depth + 1)
            builder.cx(ctrl, child)
            _recurse(mid, r, bit_idx - 1, child, depth + 1)
            builder.del_and(ctrl, a_q, child)
        elif left_w:
            builder.x(a_q)
            builder.init_and(ctrl, a_q, child)
            builder.x(a_q)
            _recurse(l, mid, bit_idx - 1, child, depth + 1)
            builder.x(a_q)
            builder.del_and(ctrl, a_q, child)
            builder.x(a_q)
        else:
            builder.init_and(ctrl, a_q, child)
            _recurse(mid, r, bit_idx - 1, child, depth + 1)
            builder.del_and(ctrl, a_q, child)

    _recurse(0, full_size, n_addr - 1, True, 0)
    if anc_pool:
        builder.free(anc_pool)
    return pruned_count


def emit_berry_phase_unlookup(
    builder: km.CircuitBuilder,
    selection: Sequence[km.q],
    phase_bits: list[km.b],
    A: int,
    h: int,
) -> None:
    """
    Berry et al. (2019) Appendix C measurement-based phase fixup:
        |a> -> (-1)^{phase_bits[a]} |a>    for all a in [0, A).

    Uses split `h` (2^h unary wires, n_sel - h high address bits):
      - `binary_to_unary` on selection[0:h] + (2^h - h) clean ancillas: (2^h - h - 1) CSWAPs
      - Unary iteration over selection[h:n_sel] for M' = ceil(A / 2^h) blocks:
        emits classically-controlled CZ(match_qubit, u[j]) if phase_bits[m*2^h + j] (0 Toffolis!)
      - Measurement-based `unary_to_binary`: 0 Toffolis!
    Total Toffolis: (2^h - h - 1) + max(0, ceil(A / 2^h) - 2).
    """
    n_sel = len(selection)
    assert 0 <= h <= n_sel
    assert len(phase_bits) == A

    if h == 0:
        # Pure unary iteration over all n_sel bits
        with builder.unary_iteration(km.array(list(selection)), range(A)) as it:
            for a, match_q in it:
                builder.cz(match_q, phase_bits[a])
        return

    n_unfolded = 1 << h
    n_anc = n_unfolded - h
    anc = list(builder.alloc_qubits(n_anc)) if n_anc > 0 else []
    u = list(selection[:h]) + anc
    emit_binary_to_unary(builder, u, h)

    sel_hi = list(selection[h:])
    M_hi = (A + n_unfolded - 1) // n_unfolded

    if len(sel_hi) == 0:
        for j in range(min(A, n_unfolded)):
            builder.cz(u[j], phase_bits[j])
    else:
        # Pruned/clean unary iteration using only n_hi - 1 ancillas (root uses MSB directly)
        _emit_phase_tree(builder, sel_hi, u, phase_bits, A, n_unfolded)

    emit_unary_to_binary(builder, u, h)
    if anc:
        builder.free(anc)


def _emit_phase_tree(
    builder: km.CircuitBuilder,
    sel_hi: list[km.q],
    u: list[km.q],
    phase_bits: list[km.b],
    A: int,
    n_unfolded: int,
) -> None:
    """
    Recursive binary-tree phase emitter over `sel_hi` with `max(0, len(sel_hi) - 1)` ancillas.
    Applies `CZ(ctrl, u[j]) if phase_bits[m * n_unfolded + j]` at every active block m < M_hi.
    Costs at most `M_hi - 2` Toffolis (0 Toffolis at root!).
    """
    n_hi = len(sel_hi)
    M_hi = (A + n_unfolded - 1) // n_unfolded
    anc_pool: list[km.q] = []

    def _emit_block(ctrl: km.q | bool, m: int) -> None:
        base = m * n_unfolded
        limit = min(n_unfolded, A - base)
        if ctrl is True:
            for j in range(limit):
                builder.cz(u[j], phase_bits[base + j])
        else:
            for j in range(limit):
                builder.ccz(ctrl, u[j], phase_bits[base + j])

    def _rec(l: int, r: int, bit_idx: int, ctrl: km.q | bool, depth: int) -> None:
        if l >= M_hi:
            return
        if r - l == 1:
            _emit_block(ctrl, l)
            return
        mid = (l + r) >> 1
        left_on = l < M_hi
        right_on = mid < M_hi
        a_q = sel_hi[bit_idx]
        if ctrl is True:
            if left_on:
                builder.x(a_q)
                _rec(l, mid, bit_idx - 1, a_q, depth)
                builder.x(a_q)
            if right_on:
                _rec(mid, r, bit_idx - 1, a_q, depth)
            return
        while len(anc_pool) <= depth:
            anc_pool.append(builder.alloc_qubits(1)[0])
        child = anc_pool[depth]
        if left_on and right_on:
            builder.x(a_q)
            builder.init_and(ctrl, a_q, child)
            builder.x(a_q)
            _rec(l, mid, bit_idx - 1, child, depth + 1)
            builder.cx(ctrl, child)
            _rec(mid, r, bit_idx - 1, child, depth + 1)
            builder.del_and(ctrl, a_q, child)
        elif left_on:
            builder.x(a_q)
            builder.init_and(ctrl, a_q, child)
            builder.x(a_q)
            _rec(l, mid, bit_idx - 1, child, depth + 1)
            builder.x(a_q)
            builder.del_and(ctrl, a_q, child)
            builder.x(a_q)
        else:
            builder.init_and(ctrl, a_q, child)
            _rec(mid, r, bit_idx - 1, child, depth + 1)
            builder.del_and(ctrl, a_q, child)

    _rec(0, 1 << n_hi, n_hi - 1, True, 0)
    if anc_pool:
        builder.free(anc_pool)


# ---------------------------------------------------------------------------
# Algebraic Compression: F2 Column Basis Reduction & Russian-Peasants CNOT CSE
# ---------------------------------------------------------------------------


@dataclass
class F2ColumnReduction:
    const_ones: list[int]               # original bit indices identically 1 -> X gate
    pivot_cols: list[int]               # independent bit indices fed to QROAM (length r)
    dep_cx_pairs: list[tuple[int, int]] # (pivot_orig_idx, dep_orig_idx) for pre/post CX conjugation
    reduced_table: list[int]            # length A, r-bit packed values on pivot_cols


def f2_affine_column_basis_reduce(table: list[int], width: int) -> F2ColumnReduction:
    """
    Exact F2 affine column-space compression for an XOR oracle |a>|z> -> |a>|z ^ T[a]>:
      1. Strips constant-0 columns (0 gates) and constant-1 columns (1 X gate each).
      2. Finds an F2 basis (pivot columns P, |P| = r) of the remaining columns and expresses
         every dependent column d in D as XOR of pivots: T_d(a) = XOR_{p in S_d} T_p(a).
      3. Applying CX(p, d) before AND after QROAM(P) implements the EXACT XOR oracle on
         arbitrary initial state |z> with 0 Toffolis and 0 ancillas, shrinking the QROAM
         target width from W down to r!
    """
    A = len(table)
    mat = _extract_bit_matrix(table, width)  # (A, width)

    const_ones: list[int] = []
    nonconst_cols: list[int] = []
    for b in range(width):
        s = int(np.sum(mat[:, b]))
        if s == 0:
            continue
        elif s == A:
            const_ones.append(b)
        else:
            nonconst_cols.append(b)

    if not nonconst_cols:
        return F2ColumnReduction(
            const_ones=const_ones,
            pivot_cols=[],
            dep_cx_pairs=[],
            reduced_table=[0] * A,
        )

    # Also test for affine complements (column d == 1 ^ XOR(pivots)):
    # Augment with an all-ones column at index 0 in the basis!
    # Basis tracks vectors in F2^A together with their representation over {const_1, pivots...}.
    # Represent each A-bit vector as a Python int for ultra-fast XOR & bit_length!
    all_ones_mask = (1 << A) - 1
    col_masks: dict[int, int] = {}
    for b in nonconst_cols:
        m = 0
        for a in np.flatnonzero(mat[:, b]).tolist():
            m |= 1 << a
        col_masks[b] = m

    # Gaussian elimination over F2^A with the constant-1 vector pre-inserted as pivot -1
    # Each entry in `pivots` maps highest_set_bit -> (vec_mask, combo_set_of_orig_cols)
    pivots: dict[int, tuple[int, set[int]]] = {}
    pivots[all_ones_mask.bit_length() - 1] = (all_ones_mask, {-1})  # -1 represents constant 1

    pivot_cols: list[int] = []
    dep_cx_pairs: list[tuple[int, int]] = []

    for b in nonconst_cols:
        v = col_masks[b]
        combo: set[int] = set()
        while v:
            hb = v.bit_length() - 1
            if hb in pivots:
                pv, pcombo = pivots[hb]
                v ^= pv
                combo ^= pcombo
            else:
                break
        if v == 0:
            # Column b is an exact affine combination of {-1} U pivot_cols!
            if -1 in combo:
                const_ones.append(b)
                combo.discard(-1)
            for p in sorted(combo):
                dep_cx_pairs.append((p, b))
        else:
            # Independent pivot column!
            hb = v.bit_length() - 1
            pivots[hb] = (v, {b} ^ combo)
            pivot_cols.append(b)

    # Build reduced table on pivot_cols
    r = len(pivot_cols)
    reduced_mat = mat[:, pivot_cols] if r > 0 else np.zeros((A, 0), dtype=np.uint8)
    reduced_table = _pack_bit_matrix(reduced_mat) if r > 0 else [0] * A

    return F2ColumnReduction(
        const_ones=sorted(const_ones),
        pivot_cols=pivot_cols,
        dep_cx_pairs=dep_cx_pairs,
        reduced_table=reduced_table,
    )


def greedy_column_xor_cse(
    block_table: list[int],
    L_bits: int,
    *,
    allow_bit_invert: bool = True,
) -> tuple[list[int], list[tuple[str, int, int]], int]:
    """
    Russian-Peasants / Patel-Markov-Hayes iterative column-XOR CSE on QROM block payload.
    Finds a sequence of reversible post-QROM Clifford ops (`CX(src, dst)` and optional `X(dst)`)
    that minimizes total Hamming weight of the QROM payload across all M blocks!

    If QROM loads transformed table T' into clean lanes and we apply `undo_ops` ONCE after
    the QROM loop (in reverse order of reduction!), lanes recover exact T with 0 Toffolis
    and 0 ancillas, saving `cnots_saved` CNOTs!

    Returns:
      (transformed_table, post_ops, cnots_saved)
      where post_ops is a list of ("CX", src, dst) or ("X", dst, -1) to execute in order.
    """
    M = len(block_table)
    if M <= 2 or L_bits <= 1:
        return list(block_table), [], 0

    # Pack each of the L_bits columns into an M-bit Python int for instant XOR & bit_count()
    cols = [0] * L_bits
    for m, val in enumerate(block_table):
        if val == 0:
            continue
        bit_m = 1 << m
        v = val
        while v:
            lsb = v & -v
            b = lsb.bit_length() - 1
            cols[b] |= bit_m
            v ^= lsb

    all_m = (1 << M) - 1
    weights = [c.bit_count() for c in cols]
    ops_applied: list[tuple[str, int, int]] = []
    total_saved = 0

    # Phase 1: Optional constant inversion if column weight > M // 2 + 1
    if allow_bit_invert:
        for b in range(L_bits):
            inv_w = M - weights[b]
            if inv_w + 1 < weights[b]:
                cols[b] ^= all_m
                total_saved += weights[b] - inv_w - 1
                weights[b] = inv_w
                ops_applied.append(("X", b, -1))

    # Phase 2: Iterative greedy Russian-Peasants column-XOR fusion
    # Cap iterations so compile time stays fast (<5ms per batch)
    max_iters = min(L_bits * 2, 160)
    for _ in range(max_iters):
        best_gain = 1  # must strictly beat the 1 undo CX cost
        best_i = -1
        best_j = -1
        for i in range(L_bits):
            wi = weights[i]
            if wi <= 2:
                continue
            ci = cols[i]
            for j in range(L_bits):
                if i == j or weights[j] == 0:
                    continue
                new_w = (ci ^ cols[j]).bit_count()
                gain = wi - new_w - 1
                if gain > best_gain:
                    best_gain = gain
                    best_i = i
                    best_j = j
        if best_i < 0:
            break
        cols[best_i] ^= cols[best_j]
        weights[best_i] = cols[best_i].bit_count()
        total_saved += best_gain
        ops_applied.append(("CX", best_j, best_i))

    if not ops_applied:
        return list(block_table), [], 0

    # Repack transformed table
    new_table = [0] * M
    for b in range(L_bits):
        c = cols[b]
        if c == 0:
            continue
        bit_b = 1 << b
        while c:
            lsb = c & -c
            m = lsb.bit_length() - 1
            new_table[m] |= bit_b
            c ^= lsb

    # Undo order is exact reverse of forward reduction ops!
    post_ops = list(reversed(ops_applied))
    return new_table, post_ops, total_saved


def emit_gray_encode(builder: km.CircuitBuilder, reg: Sequence[km.q]) -> None:
    """In-place binary -> Gray code: g[i] = b[i] ^ b[i+1]. Pure Clifford (n-1 CNOTs, 0 Toffolis)."""
    for i in range(len(reg) - 1):
        builder.cx(reg[i + 1], reg[i])


def emit_gray_decode(builder: km.CircuitBuilder, reg: Sequence[km.q]) -> None:
    """Exact inverse of `emit_gray_encode` (n-1 CNOTs, 0 Toffolis)."""
    for i in range(len(reg) - 2, -1, -1):
        builder.cx(reg[i + 1], reg[i])


def _gray_code(x: int) -> int:
    return x ^ (x >> 1)


def _gray_inv(g: int) -> int:
    x = g
    shift = 1
    while (x >> shift) > 0:
        x ^= x >> shift
        shift <<= 1
    return x


# ---------------------------------------------------------------------------
# Cost Predictor & Auto-Tuner inside Q <= 128 Cap
# ---------------------------------------------------------------------------


def _predict_phase_unlookup(A: int, n_sel: int, q_free: int) -> tuple[int, int]:
    """
    Choose optimal Berry phase-unlookup split `h in [0, n_sel]` fitting in `q_free` ancillas.
    Returns (best_h, predicted_toffolis).
    """
    best_h = 0
    best_t = 10**18
    for h in range(n_sel + 1):
        n_unfolded = 1 << h
        n_anc_u = n_unfolded - h if h > 0 else 0
        n_hi = n_sel - h
        n_anc_tree = max(0, n_hi - 1) if h > 0 else n_sel
        if n_anc_u + n_anc_tree > q_free:
            continue
        cswap_t = (n_unfolded - h - 1) if h > 0 else 0
        M_hi = (A + n_unfolded - 1) // n_unfolded
        tree_t = max(0, M_hi - 2) if n_hi > 0 else 0
        tot = cswap_t + tree_t
        if tot < best_t:
            best_t = tot
            best_h = h
    return best_h, best_t


def _choose_best_qroam_plan(
    A: int,
    n_sel: int,
    W_total: int,
    W_eff: int,
    max_qubits: int = 128,
) -> tuple[str, int, int, int]:
    """
    Sweep all feasible QROAM execution plans strictly inside `max_qubits`:
      - ("unary", 1, 0)
      - ("clean_1swap", 2^ell, h): lambda * W_eff ancillas, 1 SwapWithZero + Berry uncompute
      - ("clean_2swap", 2^ell, h): (lambda - 1) * W_eff ancillas, 2 SwapWithZeros + Berry uncompute

    Returns (best_mode, best_lam, best_h, predicted_toffolis).
    """
    q_io = n_sel + W_total
    q_free = max_qubits - q_io
    if q_free < 0:
        raise ValueError(f"I/O registers alone ({q_io} qubits) exceed max_qubits={max_qubits}!")

    if W_eff == 0:
        return ("trivial", 1, 0, 0)

    # Candidate 0: Unary / Pruned Tree (needs max(0, n_sel - 1) ancillas)
    best_mode = "unary"
    best_lam = 1
    best_h = 0
    best_tof = max(0, A - 2) if q_free >= max(0, n_sel - 1) else 10**18

    # Optimal Berry phase-uncompute cost (runs AFTER lane ancillas are freed!)
    h_opt, uncomp_t = _predict_phase_unlookup(A, n_sel, q_free)

    for ell in range(1, n_sel + 1):
        lam = 1 << ell
        n_hi = n_sel - ell
        M = (A + lam - 1) // lam
        qrom_t = max(0, M - 2) if n_hi > 0 else 0
        tree_anc = max(0, n_hi - 1)

        # Mode 1B: clean_1swap -> lam * W_eff lane ancillas + tree_anc
        if lam * W_eff + tree_anc <= q_free:
            tot = qrom_t + (lam - 1) * W_eff + uncomp_t
            if tot < best_tof:
                best_tof = tot
                best_mode = "clean_1swap"
                best_lam = lam
                best_h = h_opt

        # Mode 1C: clean_2swap -> (lam - 1) * W_eff lane ancillas + tree_anc
        if (lam - 1) * W_eff + tree_anc <= q_free:
            tot = qrom_t + 2 * (lam - 1) * W_eff + uncomp_t
            if tot < best_tof:
                best_tof = tot
                best_mode = "clean_2swap"
                best_lam = lam
                best_h = h_opt

    if best_tof >= 10**18:
        raise ValueError(
            f"No feasible QROAM plan fits in max_qubits={max_qubits} "
            f"(n_sel={n_sel}, W_total={W_total}, W_eff={W_eff}, q_free={q_free})"
        )
    return best_mode, best_lam, best_h, best_tof


# ---------------------------------------------------------------------------
# Core SelectSwap QROAM Emitter (Shared by v1, v2, v3)
# ---------------------------------------------------------------------------


def _emit_selectswap_core(
    builder: km.CircuitBuilder,
    selection: list[km.q],
    active_targets: list[km.q],
    active_table: list[int],
    *,
    mode: str,
    lam: int,
    uncompute_h: int,
    use_tree_dp_cnot: bool,
    use_cse: bool,
    use_gray_hi: bool,
) -> tuple[int, int]:
    """
    Emit exact XOR lookup on `active_targets` (width w) for `active_table` (length A):
        |a>|z_act> -> |a>|z_act ^ active_table[a]>
    using `mode` in {"trivial", "unary", "clean_1swap", "clean_2swap"}.

    Returns:
      (cse_cnots_saved, pruned_subtrees)
    """
    A = len(active_table)
    w = len(active_targets)
    if w == 0 or mode == "trivial":
        return 0, 0

    if mode == "unary":
        cse_saved = 0
        post_ops: list[tuple[str, int, int]] = []
        work_table = list(active_table)
        if use_cse:
            # For XOR into arbitrary z, conjugate pre/post by linear CX ops (X ops don't need pre!)
            work_table, post_ops, cse_saved = greedy_column_xor_cse(
                work_table, w, allow_bit_invert=True
            )
            # Pre-conjugate with CX ops in reverse of post_ops
            for op, s, d in reversed(post_ops):
                if op == "CX":
                    builder.cx(active_targets[s], active_targets[d])

        if use_gray_hi and len(selection) >= 2:
            g_bits = _choose_best_gray_prefix_bits(work_table, len(selection))
            if g_bits >= 2:
                gray_table = _gray_prefix_table(work_table, len(selection), g_bits)
                emit_gray_encode(builder, selection[:g_bits])
                pruned = emit_pruned_qrom_tree(
                    builder, selection, active_targets, gray_table, use_tree_dp_cnot=use_tree_dp_cnot
                )
                emit_gray_decode(builder, selection[:g_bits])
            else:
                pruned = emit_pruned_qrom_tree(
                    builder, selection, active_targets, work_table, use_tree_dp_cnot=use_tree_dp_cnot
                )
        else:
            pruned = emit_pruned_qrom_tree(
                builder, selection, active_targets, work_table, use_tree_dp_cnot=use_tree_dp_cnot
            )

        for op, s, d in post_ops:
            if op == "CX":
                builder.cx(active_targets[s], active_targets[d])
            elif op == "X":
                builder.x(active_targets[s])
        return cse_saved, pruned

    # SelectSwap modes: clean_1swap (Method 1B) or clean_2swap (Method 1C)
    ell = lam.bit_length() - 1
    assert (1 << ell) == lam
    sel_lo = selection[:ell]
    sel_hi = selection[ell:]
    M = (A + lam - 1) // lam
    L_bits = lam * w

    # Pack M block entries of width lam * w bits:
    # lane j (0..lam-1), bit b (0..w-1) sits at position j*w + b
    block_table = [0] * M
    for m in range(M):
        val = 0
        base = m * lam
        for j in range(lam):
            idx = base + j
            if idx < A:
                val |= active_table[idx] << (j * w)
        block_table[m] = val

    cse_saved = 0
    post_ops = []
    if use_cse:
        block_table, post_ops, cse_saved = greedy_column_xor_cse(
            block_table, L_bits, allow_bit_invert=(mode == "clean_1swap")
        )

    # Choose optimal Gray-code prefix width on sel_hi (works even for non-power-of-2 M!)
    g_bits_hi = (
        _choose_best_gray_prefix_bits(block_table, len(sel_hi))
        if (use_gray_hi and len(sel_hi) >= 2)
        else 0
    )

    if mode == "clean_1swap":
        # Allocate lambda clean ancilla lanes
        lane_flat = list(builder.alloc_qubits(L_bits))
        builder.reset(lane_flat)
        lanes = [lane_flat[j * w : (j + 1) * w] for j in range(lam)]

        if g_bits_hi >= 2:
            g_table = _gray_prefix_table(block_table, len(sel_hi), g_bits_hi)
            emit_gray_encode(builder, sel_hi[:g_bits_hi])
            pruned = emit_pruned_qrom_tree(
                builder, sel_hi, lane_flat, g_table, use_tree_dp_cnot=use_tree_dp_cnot
            )
            emit_gray_decode(builder, sel_hi[:g_bits_hi])
        else:
            pruned = emit_pruned_qrom_tree(
                builder, sel_hi, lane_flat, block_table, use_tree_dp_cnot=use_tree_dp_cnot
            )

        # Undo CSE on clean lanes ONCE before SwapWithZero (0 Toffolis!)
        for op, s, d in post_ops:
            if op == "CX":
                builder.cx(lane_flat[s], lane_flat[d])
            elif op == "X":
                builder.x(lane_flat[s])

        # Forward SwapWithZero moves lane a_lo -> lane 0
        emit_swap_with_zero(builder, sel_lo, lanes)
        # XOR lane 0 into active_targets
        builder.cx(lanes[0], active_targets)

        # Measurement-based uncomputation of ALL lambda lanes!
        meas_bits = list(builder.alloc_bits(L_bits))
        builder.hmr(lane_flat, meas_bits)
        builder.free(lane_flat)

        # Compute exact classical phase kickback table phi[a] for a in [0, A)
        perms = swap_with_zero_lane_perm(ell)
        phase_bits = list(builder.alloc_bits(A))
        builder.bit_store(phase_bits, False)

        # Emit classical BIT_INVERT parity accumulation grouped by measured bit
        for slot in range(lam):
            for b in range(w):
                mb = meas_bits[slot * w + b]
                bit_b = 1 << b
                # Collect addresses a where slot holds a '1' at bit b
                active_addrs = [
                    a
                    for a in range(A)
                    if (
                        (src := ((a >> ell) << ell) + perms[a & (lam - 1)][slot]) < A
                        and (active_table[src] & bit_b)
                    )
                ]
                if active_addrs:
                    builder.push_condition(mb)
                    builder.x(km.array([phase_bits[a] for a in active_addrs]))
                    builder.pop_condition()
        builder.free(meas_bits)

        emit_berry_phase_unlookup(builder, selection, phase_bits, A, uncompute_h)
        builder.free(phase_bits)
        return cse_saved, pruned

    if mode == "clean_2swap":
        # Allocate ONLY (lambda - 1) clean ancilla lanes; slot 0 is `active_targets`!
        anc_len = (lam - 1) * w
        anc_flat = list(builder.alloc_qubits(anc_len))
        builder.reset(anc_flat)
        lanes = [list(active_targets)] + [
            anc_flat[j * w : (j + 1) * w] for j in range(lam - 1)
        ]
        lane_flat = [q for lane in lanes for q in lane]

        # Step 1: Inverse SwapWithZero moves active_targets (z) into slot a_lo
        emit_swap_with_zero_inv(builder, sel_lo, lanes)

        # Step 2: Pre-conjugate CSE (CX only; X not used for clean_2swap)
        for op, s, d in reversed(post_ops):
            if op == "CX":
                builder.cx(lane_flat[s], lane_flat[d])

        if g_bits_hi >= 2:
            g_table = _gray_prefix_table(block_table, len(sel_hi), g_bits_hi)
            emit_gray_encode(builder, sel_hi[:g_bits_hi])
            pruned = emit_pruned_qrom_tree(
                builder, sel_hi, lane_flat, g_table, use_tree_dp_cnot=use_tree_dp_cnot
            )
            emit_gray_decode(builder, sel_hi[:g_bits_hi])
        else:
            pruned = emit_pruned_qrom_tree(
                builder, sel_hi, lane_flat, block_table, use_tree_dp_cnot=use_tree_dp_cnot
            )

        for op, s, d in post_ops:
            if op == "CX":
                builder.cx(lane_flat[s], lane_flat[d])

        # Step 3: Forward SwapWithZero moves slot a_lo (z ^ T[a]) back to slot 0 (active_targets)!
        # Slots 1..lam-1 now depend ONLY on a (ZERO dependence on z)!
        emit_swap_with_zero(builder, sel_lo, lanes)

        # Step 4: HMR ONLY the (lambda - 1) ancilla lanes and FREE them immediately!
        meas_bits = list(builder.alloc_bits(anc_len))
        builder.hmr(anc_flat, meas_bits)
        builder.free(anc_flat)

        # Step 5: Accumulate exact classical phase parity over slots 1..lam-1
        perms = swap_with_zero_lane_perm(ell)
        phase_bits = list(builder.alloc_bits(A))
        builder.bit_store(phase_bits, False)

        for slot in range(1, lam):
            for b in range(w):
                mb = meas_bits[(slot - 1) * w + b]
                bit_b = 1 << b
                active_addrs = [
                    a
                    for a in range(A)
                    if (
                        (src := ((a >> ell) << ell) + perms[a & (lam - 1)][slot]) < A
                        and (active_table[src] & bit_b)
                    )
                ]
                if active_addrs:
                    builder.push_condition(mb)
                    builder.x(km.array([phase_bits[a] for a in active_addrs]))
                    builder.pop_condition()
        builder.free(meas_bits)

        emit_berry_phase_unlookup(builder, selection, phase_bits, A, uncompute_h)
        builder.free(phase_bits)
        return cse_saved, pruned

    raise ValueError(f"Unknown SelectSwap mode: {mode}")


# ---------------------------------------------------------------------------
# Public Single-Batch Compiler: `Angles_k` -> (km.Circuit, BatchCompileMeta)
# ---------------------------------------------------------------------------


def compile_angles_batch(
    delta_table: Sequence[int] | np.ndarray,
    *,
    n_sel: int,
    J: int,
    beta: int,
    k: int,
    variant: VariantName,
    max_qubits: int = 128,
) -> tuple[km.Circuit, BatchCompileMeta]:
    """
    Compile a single `Angles_k` XOR oracle circuit into a `kickmix.Circuit` with named
    registers `"selection"` (width `n_sel`) and `"word_0" .. "word_{J-1}"` (width `beta`),
    strictly satisfying `Q <= max_qubits` (128) and ZERO `Z_POW`.
    """
    table = _to_int_list(delta_table)
    A = len(table)
    W_total = J * beta

    builder = km.CircuitBuilder()
    builder.set_max_qubits(max_qubits)
    sel_reg = builder.create_quantum_register(n_sel, "selection")
    word_regs = [builder.create_quantum_register(beta, f"word_{j}") for j in range(J)]
    selection = list(sel_reg)
    all_targets = [q for reg in word_regs for q in reg]

    mode = "unary"
    lam = 1
    uncompute_h = 0
    W_active = W_total
    W_rank = W_total
    use_gray = False
    cse_saved = 0
    pruned_subtrees = 0

    if variant == "v0_unary_qrom":
        # Standard Babbush unary-iteration QROM baseline (no constant folding, no SelectSwap)
        with builder.unary_iteration(sel_reg, range(A)) as it:
            for a, match_q in it:
                val = table[a]
                if val == 0:
                    continue
                v = val
                while v:
                    lsb = v & -v
                    b = lsb.bit_length() - 1
                    builder.cx(match_q, all_targets[b])
                    v ^= lsb

    elif variant == "v1_selectswap_128cap":
        # Strip trivial constant-0 and constant-1 columns, then run auto-tuned SelectSwap QROAM
        mat = _extract_bit_matrix(table, W_total)
        active_cols: list[int] = []
        for b in range(W_total):
            s = int(np.sum(mat[:, b]))
            if s == 0:
                continue
            elif s == A:
                builder.x(all_targets[b])
            else:
                active_cols.append(b)
        W_active = len(active_cols)
        W_rank = W_active
        active_targets = [all_targets[b] for b in active_cols]
        active_table = _pack_bit_matrix(mat[:, active_cols]) if W_active > 0 else [0] * A

        mode, lam, uncompute_h, _ = _choose_best_qroam_plan(
            A, n_sel, W_total, W_active, max_qubits=max_qubits
        )
        cse_saved, pruned_subtrees = _emit_selectswap_core(
            builder,
            selection,
            active_targets,
            active_table,
            mode=mode,
            lam=lam,
            uncompute_h=uncompute_h,
            use_tree_dp_cnot=False,
            use_cse=False,
            use_gray_hi=False,
        )

    elif variant in ("v2_gray_bitplane_cse", "v3_sign_magnitude_pruned"):
        # Step 1: Exact F2 affine column-space basis compression (0 Toffolis, 0 ancillas!)
        red = f2_affine_column_basis_reduce(table, W_total)
        for b in red.const_ones:
            builder.x(all_targets[b])

        # Count non-constant columns before rank reduction
        mat = _extract_bit_matrix(table, W_total)
        W_active = sum(1 for b in range(W_total) if 0 < int(np.sum(mat[:, b])) < A)
        W_rank = len(red.pivot_cols)

        # Pre-conjugate dependent columns via CX(pivot, dep)
        for p, d in red.dep_cx_pairs:
            builder.cx(all_targets[p], all_targets[d])

        pivot_targets = [all_targets[p] for p in red.pivot_cols]
        mode, lam, uncompute_h, _ = _choose_best_qroam_plan(
            A, n_sel, W_total, W_rank, max_qubits=max_qubits
        )
        use_gray = True
        cse_saved, pruned_subtrees = _emit_selectswap_core(
            builder,
            selection,
            pivot_targets,
            red.reduced_table,
            mode=mode,
            lam=lam,
            uncompute_h=uncompute_h,
            use_tree_dp_cnot=True,
            use_cse=True,
            use_gray_hi=True,
        )

        # Post-conjugate dependent columns via CX(pivot, dep) -> exact XOR on arbitrary |z>!
        for p, d in red.dep_cx_pairs:
            builder.cx(all_targets[p], all_targets[d])

    else:
        raise ValueError(f"Unknown compiler variant: {variant}")

    circuit = builder.finish_circuit()
    stats = circuit.operation_statistics()
    if circuit.num_qubits > max_qubits:
        raise RuntimeError(
            f"Compiled circuit Angles_{k} ({variant}) exceeded max_qubits={max_qubits}: "
            f"got {circuit.num_qubits}"
        )
    if stats["Z_POW"] != 0:
        raise RuntimeError(f"Compiled circuit Angles_{k} ({variant}) contains Z_POW gates!")

    meta = BatchCompileMeta(
        k=k,
        variant=variant,
        mode=mode,
        lam=lam,
        uncompute_h=uncompute_h,
        W_total=W_total,
        W_active=W_active,
        W_rank=W_rank,
        use_gray=use_gray,
        cse_cnots_saved=cse_saved,
        pruned_subtrees=pruned_subtrees,
        num_qubits=circuit.num_qubits,
        num_bits=circuit.num_bits,
        num_toffoli=int(stats.num_toffoli_like),
        num_ccx=int(stats["CCX"]),
        num_cswap=int(stats["CSWAP"]),
        num_cx=int(stats["CX"]),
        num_z_pow=int(stats["Z_POW"]),
        num_ops=int(stats.num_instructions),
        reaction_depth=0,
    )
    return circuit, meta


# ---------------------------------------------------------------------------
# Optimization 3: Physics-Aware Adaptive Precision & Sparsity Pruning
# ---------------------------------------------------------------------------


@dataclass
class PrunedAnglePlan:
    edges: list[tuple[int, int]]
    beta: int
    edge_bitwidths: list[int]      # effective active precision b_t <= beta per edge
    angle_words: np.ndarray        # (A, N-1) quantized & pruned words
    zero_snapped_count: int
    lsb_bits_dropped_total: int
    eps_1: float
    eps_2: float
    lambda_eff: float


def optimize_pruned_angles(
    instance: FeMoCoInstance,
    *,
    beta: int,
    J: int,
    eps_budget: float = 0.0190,
    edges: Sequence[tuple[int, int]] | None = None,
    use_balanced_tree: bool = True,
) -> PrunedAnglePlan:
    """
    Optimization 3 (`v3_sign_magnitude_pruned`) physics-aware angle quantization:
      1. Uses a balanced binary Givens tree (depth ceil(log2 N) = 7 vs 75 for path tree!),
         cutting Givens rounding error accumulation by ~2x AND making ALL internal edges
         automatically satisfy theta in [0, pi] (MSB = 0!). (If `edges` is explicitly
         supplied as a path tree, applies exact Z2 sign-gauge canonicalization making MSB=0
         on all N-1 edges.)
      2. Runs quantization-aware coordinate refinement on the N one-body vectors (cancelling
         downstream tree rounding error to push lower beta cleanly inside eps_1 <= 0.020 Ha!).
      3. Greedily truncates LSBs on slot-aligned edge groups and individual low-amplitude
         leaf edges + snaps tiny quantized angles to exact 0, ALWAYS verifying exact
         decoded (eps_1, eps_2) <= eps_budget (< 0.020 Ha with safety margin) and
         Lambda > 49.0, E_gap > 3.914898!

    Why slot-aligned LSB truncation + balanced tree matters:
      - Lower global beta shrinks persistent qubits J*beta AND Givens adders AND W_active!
      - Internal edges drop MSB (= 0) while leaf edges sit at depth 6-7 with tiny amplitude
        and drop 2-4 LSBs, shrinking W_active across EVERY batch Delta^[k] and unlocking
        higher SelectSwap lane count lambda inside the Q <= 128 cap!
    """
    N = instance.N
    if edges is not None:
        tree_edges = list(edges)
    elif use_balanced_tree:
        tree_edges = build_balanced_tree(N)
    else:
        tree_edges = build_path_tree(N)

    is_path = tree_edges == build_path_tree(N)
    ideal_vecs = get_all_ideal_vectors(instance)
    if is_path:
        ideal_vecs = canonicalize_vector_signs_for_path(ideal_vecs)
        half_turn_mask = [True] * (N - 1)
    else:
        half_turn_mask = get_internal_edge_mask(N, tree_edges)

    angles_rad = extract_givens_angles(N, tree_edges, ideal_vecs)
    q_words = quantize_angles(angles_rad, beta, clamp_half_turn=half_turn_mask)

    # Quantization-aware error-compensated refinement on the N one-body eigenvectors
    q_words[:N] = refine_quantized_angles_for_vectors(
        N, tree_edges, ideal_vecs[:N], q_words[:N], beta,
        clamp_half_turn_mask=half_turn_mask, n_passes=2,
    )
    n_edges = N - 1

    # Precompute reference h1_prime once so we can fast-reject eps_1 violations in <1ms
    # without paying for the full O(L N^4) two-body contraction!
    from femoco_model import compute_h1_prime, compute_one_body_frobenius_error, reconstruct_X_tensors

    X_base = reconstruct_X_tensors(instance.u_two_body, instance.w)
    h1p_ref = compute_h1_prime(
        instance.h1, instance.S0, instance.beta1_0, instance.eta, instance.W, X_base
    )

    def _eval_words(words: np.ndarray) -> tuple[bool, float, float, float]:
        # Fast gate: check 1-body Frobenius residual first (0.4ms vs ~150ms for 2-body!)
        dec_1b = tree_majorana_coefficients(N, tree_edges, decode_angles(words[:N], beta))
        e1_fast, _ = compute_one_body_frobenius_error(h1p_ref, dec_1b)
        if e1_fast > eps_budget + 0.0015:
            return False, e1_fast, float("inf"), float("inf")
        dec_th = decode_angles(words, beta)
        dec_u = tree_majorana_coefficients(N, tree_edges, dec_th)
        phys = evaluate_dfthc_physics(instance, dec_u)
        ok = phys.passes_physics and phys.eps_1 <= eps_budget and phys.eps_2 <= eps_budget
        return ok, phys.eps_1, phys.eps_2, phys.lambda_eff

    ok, cur_e1, cur_e2, cur_leff = _eval_words(q_words)
    if not ok:
        raise ValueError(
            f"Base quantization at beta={beta} exceeds eps_budget={eps_budget}: "
            f"eps_1={cur_e1:.5f}, eps_2={cur_e2:.5f}"
        )

    dropped_lsb = [0] * n_edges
    max_drop = max(0, beta - 4)

    def _round_cols(arr: np.ndarray, cols: Sequence[int], drop_next: int) -> np.ndarray:
        cand = arr.copy()
        step = 1 << drop_next
        half = 1 << (drop_next - 1)
        for t in cols:
            max_v = ((1 << (beta - 1)) - step) if half_turn_mask[t] else ((1 << beta) - step)
            rounded = ((cand[:, t] + half) // step) * step
            cand[:, t] = np.minimum(rounded, max_v)
        return cand

    # Pass A: Slot-wide LSB bit-plane pruning (keeps bit d == 0 across ALL Delta^[k] batches!)
    for d in range(min(3, max_drop)):
        any_slot_dropped = False
        for slot in range(J):
            slot_edges = [t for t in range(slot, n_edges, J) if dropped_lsb[t] == d]
            if not slot_edges:
                continue
            cand = _round_cols(q_words, slot_edges, d + 1)
            ok_c, e1_c, e2_c, leff_c = _eval_words(cand)
            if ok_c:
                q_words = cand
                cur_e1, cur_e2, cur_leff = e1_c, e2_c, leff_c
                for t in slot_edges:
                    dropped_lsb[t] = d + 1
                any_slot_dropped = True
        if not any_slot_dropped:
            break

    # Pass B: Fast depth-grouped LSB pruning on low-amplitude deeper tree tiers!
    depths = [0] * N
    edge_depth = [0] * n_edges
    for t, (p, q) in enumerate(tree_edges):
        depths[q] = depths[p] + 1
        edge_depth[t] = depths[q]
    unique_depths = sorted(set(edge_depth), reverse=True)
    if len(unique_depths) > 4:
        q_size = max(1, n_edges // 4)
        tiers = [
            list(range(max(0, n_edges - (i + 1) * q_size), n_edges - i * q_size))
            for i in range(4)
        ]
    else:
        tiers = [[t for t in range(n_edges) if edge_depth[t] == dp] for dp in unique_depths]

    for tier_edges in tiers:
        if not tier_edges:
            continue
        for _ in range(3):
            cand = q_words.copy()
            changed = False
            for t in tier_edges:
                d = dropped_lsb[t]
                if d < max_drop:
                    step = 1 << (d + 1)
                    half = 1 << d
                    max_v = ((1 << (beta - 1)) - step) if half_turn_mask[t] else ((1 << beta) - step)
                    cand[:, t] = np.minimum(((cand[:, t] + half) // step) * step, max_v)
                    changed = True
            if not changed:
                break
            ok_c, e1_c, e2_c, leff_c = _eval_words(cand)
            if ok_c:
                q_words = cand
                cur_e1, cur_e2, cur_leff = e1_c, e2_c, leff_c
                for t in tier_edges:
                    if dropped_lsb[t] < max_drop:
                        dropped_lsb[t] += 1
            else:
                break

    # Pass C: Small-angle zero-snapping (increases sparsity & zero subtrees)
    zero_snapped = 0
    for thresh_ulps in (1, 2, 4):
        cand = q_words.copy()
        small_mask = (cand > 0) & (cand <= thresh_ulps)
        n_cand = int(np.sum(small_mask))
        if n_cand == 0:
            continue
        cand[small_mask] = 0
        ok_c, e1_c, e2_c, leff_c = _eval_words(cand)
        if ok_c:
            zero_snapped += n_cand
            q_words = cand
            cur_e1, cur_e2, cur_leff = e1_c, e2_c, leff_c
        else:
            break

    msb_saved_list = [1 if m else 0 for m in half_turn_mask]
    edge_bitwidths = [
        max(1, beta - msb_saved_list[t] - dropped_lsb[t]) for t in range(n_edges)
    ]

    return PrunedAnglePlan(
        edges=tree_edges,
        beta=beta,
        edge_bitwidths=edge_bitwidths,
        angle_words=q_words,
        zero_snapped_count=zero_snapped,
        lsb_bits_dropped_total=sum(dropped_lsb) + sum(msb_saved_list),
        eps_1=cur_e1,
        eps_2=cur_e2,
        lambda_eff=cur_leff,
    )


# ---------------------------------------------------------------------------
# Full Family Compiler (All K `Angles_k` Circuits + `.kmb` Disk Export)
# ---------------------------------------------------------------------------


@dataclass
class CompiledFamily:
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
    edges: list[tuple[int, int]]
    edge_bitwidths: list[int]
    circuits: list[km.Circuit]
    batch_metas: list[BatchCompileMeta]
    expected_batch_words: list[np.ndarray]  # raw theta^[k], shape (A, J)
    kmb_paths: list[Path] = field(default_factory=list)
    pruned_plan: PrunedAnglePlan | None = None


def compile_angles_family(
    instance: FeMoCoInstance,
    *,
    J: int,
    beta: int,
    variant: VariantName,
    edges: Sequence[tuple[int, int]] | None = None,
    max_qubits: int = 128,
    eps_budget: float = 0.0190,
    use_balanced_tree: bool = True,
    out_dir: str | Path | None = None,
) -> CompiledFamily:
    """
    Compile the entire family of K = ceil((N-1)/J) `Angles_k` circuits for `instance`.
    Optionally exports binary `.kmb` files to `out_dir/Angles_0.kmb .. Angles_{K-1}.kmb`.
    """
    N = instance.N
    pruned_plan: PrunedAnglePlan | None = None

    if variant == "v3_sign_magnitude_pruned":
        pruned_plan = optimize_pruned_angles(
            instance,
            beta=beta,
            J=J,
            eps_budget=eps_budget,
            edges=edges,
            use_balanced_tree=use_balanced_tree,
        )
        tree_edges = pruned_plan.edges
        angle_words = pruned_plan.angle_words
        edge_bitwidths = pruned_plan.edge_bitwidths
    else:
        tree_edges = list(edges) if edges is not None else build_path_tree(N)
        ideal_vecs = get_all_ideal_vectors(instance)
        angles_rad = extract_givens_angles(N, tree_edges, ideal_vecs)
        angle_words = quantize_angles(angles_rad, beta, clamp_half_turn=False)
        edge_bitwidths = [beta] * (N - 1)

    delta_tables, raw_batches = build_delta_angle_batches(angle_words, J=J, beta=beta)
    K = len(delta_tables)
    n_sel = instance.selection_bits

    circuits: list[km.Circuit] = []
    metas: list[BatchCompileMeta] = []
    for k in range(K):
        c, meta = compile_angles_batch(
            delta_tables[k],
            n_sel=n_sel,
            J=J,
            beta=beta,
            k=k,
            variant=variant,
            max_qubits=max_qubits,
        )
        circuits.append(c)
        metas.append(meta)

    kmb_paths: list[Path] = []
    if out_dir is not None:
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        for k, c in enumerate(circuits):
            fp = out_path / f"Angles_{k}.kmb"
            c.to_file(fp, format="kmb")
            kmb_paths.append(fp)

    return CompiledFamily(
        variant=variant,
        instance_name=instance.name,
        N=N,
        R=instance.R,
        B=instance.B,
        C=instance.C,
        A=instance.num_addresses,
        n_sel=n_sel,
        J=J,
        beta=beta,
        K=K,
        edges=tree_edges,
        edge_bitwidths=edge_bitwidths,
        circuits=circuits,
        batch_metas=metas,
        expected_batch_words=raw_batches,
        kmb_paths=kmb_paths,
        pruned_plan=pruned_plan,
    )
