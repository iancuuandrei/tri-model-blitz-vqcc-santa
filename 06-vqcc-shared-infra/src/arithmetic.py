"""Reversible fault-tolerant arithmetic primitives using Gidney measurement-based uncomputation.

All primitives compile strictly to {X, CNOT, CCX, AND, AND_DAG, T, TDG, PHASE, ALLOC, FREE}.
"""

from __future__ import annotations

import math
from typing import List, Optional, Sequence

from src.circuit_ir import CircuitBuilder


def cswap(b: CircuitBuilder, ctrl: int, q1: int, q2: int) -> None:
    """Controlled SWAP using 1 CCX + 2 CNOTs (1 Toffoli, 0 ancillas)."""
    b.cnot(q2, q1)
    b.ccx(ctrl, q1, q2)
    b.cnot(q2, q1)


def controlled_left_rotate_1(b: CircuitBuilder, ctrl: int, reg: Sequence[int]) -> None:
    """If ctrl==1, cyclically rotate reg left by 1: reg[i] -> reg[(i+1) % L].

    Uses L - 1 CSWAPs (= L - 1 Toffolis), 0 ancillas.
    """
    n = len(reg)
    for i in range(n - 1, 0, -1):
        cswap(b, ctrl, reg[i - 1], reg[i])


def controlled_shift_left_into_zeros(
    b: CircuitBuilder,
    ctrl: int,
    reg: Sequence[int],
    live_width: int,
    shift: int,
) -> None:
    """If ctrl==1, shift reg[0:live_width] left by `shift` into zeroed upper bits reg[live_width:live_width+shift].

    Exact cost: `live_width` CSWAPs (= `live_width` Toffolis), 0 ancillas.
    Precondition: reg[live_width : live_width + shift] == 0 whenever ctrl == 1.
    """
    for i in range(live_width - 1, -1, -1):
        cswap(b, ctrl, reg[i], reg[i + shift])


def add_inplace(b: CircuitBuilder, a: Sequence[int], dst: Sequence[int]) -> None:
    """Gidney (2018) in-place ripple-carry adder: dst = (dst + a) mod 2^len(dst).

    Requires len(a) <= len(dst).
    Cost: len(dst) - 1 Toffolis (`AND` + `AND_DAG`), len(dst) - 1 temporary ancillas.
    """
    m = len(a)
    n = len(dst)
    if m == 0 or n == 0:
        return
    if m > n:
        a = a[:n]
        m = n
    if n == 1:
        b.cnot(a[0], dst[0])
        return

    c = b.alloc_reg(n - 1)
    # Forward carry chain
    b.and_gate(a[0], dst[0], c[0])
    for i in range(1, n - 1):
        if i < m:
            b.cnot(c[i - 1], a[i])
            b.cnot(c[i - 1], dst[i])
            b.and_gate(a[i], dst[i], c[i])
            b.cnot(c[i - 1], c[i])
        else:
            b.and_gate(c[i - 1], dst[i], c[i])

    # MSB sum bit
    b.cnot(c[n - 2], dst[n - 1])
    if n - 1 < m:
        b.cnot(a[n - 1], dst[n - 1])

    # Backward measurement-based carry uncomputation (0 Toffolis)
    for i in range(n - 2, 0, -1):
        if i < m:
            b.cnot(c[i - 1], c[i])
            b.and_dag(a[i], dst[i], c[i])
            b.cnot(c[i - 1], a[i])
            b.cnot(a[i], dst[i])
        else:
            b.and_dag(c[i - 1], dst[i], c[i])
            b.cnot(c[i - 1], dst[i])

    b.and_dag(a[0], dst[0], c[0])
    b.cnot(a[0], dst[0])
    b.free_reg(c)


def sub_inplace(b: CircuitBuilder, a: Sequence[int], dst: Sequence[int]) -> None:
    """In-place subtraction: dst = (dst - a) mod 2^len(dst). Cost: len(dst) - 1 Toffolis."""
    if len(a) == 0 or len(dst) == 0:
        return
    b.x_reg_all(dst)
    add_inplace(b, a, dst)
    b.x_reg_all(dst)


def add_const_inplace(b: CircuitBuilder, const: int, dst: Sequence[int]) -> None:
    """In-place addition of classical constant: dst = (dst + const) mod 2^len(dst).

    Skips trailing zero bits of const.
    Cost: max(0, len(dst) - k0 - 2) Toffolis, where k0 is the lowest set bit of const.
    """
    n = len(dst)
    if n == 0:
        return
    cval = const & ((1 << n) - 1)
    if cval == 0:
        return

    k0 = (cval & -cval).bit_length() - 1
    if k0 == n - 1:
        b.x(dst[n - 1])
        return

    d = dst[k0:]
    v = cval >> k0
    rem = len(d)
    if rem == 2:
        b.cnot(d[0], d[1])
        if (v >> 1) & 1:
            b.x(d[1])
        b.x(d[0])
        return

    carries = b.alloc_reg(rem - 2)
    # Forward carries (bit 0 carry-out is d[0] itself since v_0 == 1)
    for i in range(1, rem - 1):
        prev = d[0] if i == 1 else carries[i - 2]
        if (v >> i) & 1:
            b.x(prev)
            b.x(d[i])
            b.and_gate(prev, d[i], carries[i - 1])
            b.x(prev)
            b.x(d[i])
            b.x(carries[i - 1])
        else:
            b.and_gate(prev, d[i], carries[i - 1])

    # MSB
    b.cnot(carries[rem - 3], d[rem - 1])
    if (v >> (rem - 1)) & 1:
        b.x(d[rem - 1])

    # Backward uncomputation (0 Toffolis)
    for i in range(rem - 2, 0, -1):
        prev = d[0] if i == 1 else carries[i - 2]
        if (v >> i) & 1:
            b.x(carries[i - 1])
            b.x(prev)
            b.x(d[i])
            b.and_dag(prev, d[i], carries[i - 1])
            b.x(prev)
            b.x(d[i])
            b.cnot(prev, d[i])
            b.x(d[i])
        else:
            b.and_dag(prev, d[i], carries[i - 1])
            b.cnot(prev, d[i])

    b.x(d[0])
    b.free_reg(carries)


def c_add_inplace_buffered(
    b: CircuitBuilder,
    ctrl: int,
    a: Sequence[int],
    dst: Sequence[int],
    subtract: bool = False,
) -> None:
    """Controlled in-place add/sub via temporary AND buffer (textbook / Google ref style).

    Cost: m + (n - 1) Toffolis, m + (n - 1) temporary ancillas (where m = min(len(a), len(dst))).
    """
    n = len(dst)
    if n == 0 or len(a) == 0:
        return
    a_slice = a[:n]
    m = len(a_slice)
    if n == 1:
        b.ccx(ctrl, a_slice[0], dst[0])
        return

    t = b.alloc_reg(m)
    for j in range(m):
        b.and_gate(ctrl, a_slice[j], t[j])
    if subtract:
        sub_inplace(b, t, dst)
    else:
        add_inplace(b, t, dst)
    for j in range(m - 1, -1, -1):
        b.and_dag(ctrl, a_slice[j], t[j])
    b.free_reg(t)


def c_add_inplace_low_space(
    b: CircuitBuilder,
    ctrl: int,
    a: Sequence[int],
    dst: Sequence[int],
    subtract: bool = False,
) -> None:
    """Gidney direct controlled adder with gated carry-out into upper tail (only <= n ancillas!).

    Cost:
      - When m == n: 2*n - 1 Toffolis, n - 1 ancillas (half the ancillas of buffered, same Toffolis).
      - When 1 <= m < n: m + n Toffolis (only +1 over buffered!), at most n ancillas
        (gates the carry-out of bit m-1 with `ctrl` once, then runs a 1-Toffoli/bit uncontrolled
        increment on the upper tail dst[m:n] instead of paying 2 Toffolis/bit!).
    """
    n = len(dst)
    if n == 0 or len(a) == 0:
        return
    a_slice = a[:n]
    m = len(a_slice)
    if n == 1:
        b.ccx(ctrl, a_slice[0], dst[0])
        return

    if subtract:
        b.x_reg_all(dst)

    if m == 1:
        # Gate single bit a[0] with ctrl once, then uncontrolled 1-bit add into dst (n Toffolis, n ancillas)
        g = b.alloc()
        b.and_gate(ctrl, a_slice[0], g)
        add_inplace(b, [g], dst)
        b.and_dag(ctrl, a_slice[0], g)
        b.free(g)
        if subtract:
            b.x_reg_all(dst)
        return

    if m < n:
        # Compute carries c_lo[0..m-1] over the m overlapping bits, gate c_lo[m-1] with ctrl,
        # and propagate the gated carry into dst[m:n] at 1 Toffoli/bit!
        c_lo = b.alloc_reg(m)
        b.and_gate(a_slice[0], dst[0], c_lo[0])
        for i in range(1, m):
            b.cnot(c_lo[i - 1], a_slice[i])
            b.cnot(c_lo[i - 1], dst[i])
            b.and_gate(a_slice[i], dst[i], c_lo[i])
            b.cnot(c_lo[i - 1], c_lo[i])

        if n - m == 1:
            b.ccx(ctrl, c_lo[m - 1], dst[m])
        else:
            g = b.alloc()
            b.and_gate(ctrl, c_lo[m - 1], g)
            add_inplace(b, [g], dst[m:])
            b.and_dag(ctrl, c_lo[m - 1], g)
            b.free(g)

        for i in range(m - 1, 0, -1):
            b.cnot(c_lo[i - 1], c_lo[i])
            b.and_dag(a_slice[i], dst[i], c_lo[i])
            b.cnot(c_lo[i - 1], dst[i])
            b.ccx(ctrl, a_slice[i], dst[i])
            b.cnot(c_lo[i - 1], a_slice[i])

        b.and_dag(a_slice[0], dst[0], c_lo[0])
        b.ccx(ctrl, a_slice[0], dst[0])
        b.free_reg(c_lo)
        if subtract:
            b.x_reg_all(dst)
        return

    # Full-width case m == n: 2*n - 1 Toffolis, n - 1 ancillas
    c = b.alloc_reg(n - 1)
    b.and_gate(a_slice[0], dst[0], c[0])
    for i in range(1, n - 1):
        b.cnot(c[i - 1], a_slice[i])
        b.cnot(c[i - 1], dst[i])
        b.and_gate(a_slice[i], dst[i], c[i])
        b.cnot(c[i - 1], c[i])

    # MSB controlled update
    b.cnot(c[n - 2], a_slice[n - 1])
    b.ccx(ctrl, a_slice[n - 1], dst[n - 1])
    b.cnot(c[n - 2], a_slice[n - 1])

    # Backward uncompute carries + controlled sum update
    for i in range(n - 2, 0, -1):
        b.cnot(c[i - 1], c[i])
        b.and_dag(a_slice[i], dst[i], c[i])
        b.cnot(c[i - 1], dst[i])
        b.ccx(ctrl, a_slice[i], dst[i])
        b.cnot(c[i - 1], a_slice[i])

    b.and_dag(a_slice[0], dst[0], c[0])
    b.ccx(ctrl, a_slice[0], dst[0])
    b.free_reg(c)

    if subtract:
        b.x_reg_all(dst)


def c_add_inplace(
    b: CircuitBuilder,
    ctrl: int,
    a: Sequence[int],
    dst: Sequence[int],
    subtract: bool = False,
    low_space: bool = False,
    peak_budget: Optional[int] = None,
) -> None:
    """Dispatch controlled in-place addition/subtraction.

    When `peak_budget` is provided, automatically chooses the cheaper Toffoli buffered adder
    (`m + n - 1` Toffolis) whenever `b.num_live + m + n - 1 <= peak_budget`, and switches to
    Gidney's low-space direct controlled adder (`n - 1` ancillas) only when needed to stay
    within `peak_budget`!
    """
    n = len(dst)
    m = min(len(a), n)
    if n == 0 or m == 0:
        return
    if peak_budget is not None:
        if b.num_live + m + n - 1 <= peak_budget:
            c_add_inplace_buffered(b, ctrl, a, dst, subtract=subtract)
        else:
            c_add_inplace_low_space(b, ctrl, a, dst, subtract=subtract)
    elif low_space:
        c_add_inplace_low_space(b, ctrl, a, dst, subtract=subtract)
    else:
        c_add_inplace_buffered(b, ctrl, a, dst, subtract=subtract)


def add_truncated_product(
    b: CircuitBuilder,
    x: Sequence[int],
    y: Sequence[int],
    dst: Sequence[int],
    x_lsb: int,
    y_lsb: int,
    dst_lsb: int,
    subtract: bool = False,
    signed_x: bool = False,
    low_space: bool = False,
    peak_budget: Optional[int] = None,
) -> None:
    """Accumulate column-truncated product: dst +/-= T(x * y) mod 2^(dst_lsb + len(dst)).

    Bit weights:
      - x[i] has weight 2^(x_lsb + i) (or -2^(x_lsb + len(x) - 1) if signed_x and i == len(x)-1)
      - y[j] has weight 2^(y_lsb + j) (unsigned)
      - dst[k] has weight 2^(dst_lsb + k)

    Every partial product bit with weight < dst_lsb is dropped (truncated);
    every bit with weight >= dst_lsb + len(dst) wraps modulo 2^(dst_lsb + len(dst)).
    """
    n_dst = len(dst)
    n_x = len(x)
    n_y = len(y)
    for i in range(n_x):
        w_x = x_lsb + i
        # bit j of y lands at k = w_x + y_lsb + j - dst_lsb
        offset = w_x + y_lsb - dst_lsb
        j_start = max(0, -offset)
        j_end = min(n_y, n_dst - offset)
        if j_start >= j_end:
            continue
        k_start = offset + j_start
        y_slice = y[j_start:j_end]
        dst_slice = dst[k_start:]
        row_sub = (not subtract) if (signed_x and i == n_x - 1) else subtract
        use_ls = low_space and (len(y_slice) >= 2)
        c_add_inplace(
            b,
            x[i],
            y_slice,
            dst_slice,
            subtract=row_sub,
            low_space=use_ls,
            peak_budget=peak_budget,
        )


def square_truncated(
    b: CircuitBuilder,
    y: Sequence[int],
    dst: Sequence[int],
    y_lsb: int,
    dst_lsb: int,
    dst_is_zero: bool = True,
    low_space: bool = False,
    peak_budget: Optional[int] = None,
) -> None:
    """Compute column-truncated square: dst += T(y^2) mod 2^(dst_lsb + len(dst)).

    Exploits y^2 = sum_i y_i * 2^(2*(y_lsb+i)) + sum_{i<j} y_i*y_j * 2^(2*y_lsb + i + j + 1).
    Diagonal terms cost 0 Toffolis (pure CNOT when dst starts at 0).
    """
    n_y = len(y)
    n_dst = len(dst)

    # Diagonal bits y_i^2 = y_i at weight 2*(y_lsb + i)
    if dst_is_zero:
        for i in range(n_y):
            k = 2 * (y_lsb + i) - dst_lsb
            if 0 <= k < n_dst:
                b.cnot(y[i], dst[k])
    else:
        for i in range(n_y):
            k = 2 * (y_lsb + i) - dst_lsb
            if 0 <= k < n_dst:
                c_add_inplace(b, y[i], [y[i]], dst[k:], low_space=low_space, peak_budget=peak_budget)

    # Doubled cross terms: 2 * y_i * sum_{j > i} y_j * 2^(2*y_lsb + i + j)
    for i in range(n_y - 1):
        # For j in range(i+1, n_y): weight is 2*y_lsb + i + j + 1
        # Let j' = j - (i+1), weight = 2*y_lsb + 2*i + 2 + j'
        offset = 2 * (y_lsb + i) + 2 - dst_lsb
        rem_y = y[i + 1 :]
        j_start = max(0, -offset)
        j_end = min(len(rem_y), n_dst - offset)
        if j_start >= j_end:
            continue
        k_start = offset + j_start
        c_add_inplace(
            b,
            y[i],
            rem_y[j_start:j_end],
            dst[k_start:],
            subtract=False,
            low_space=low_space and (j_end - j_start >= 2),
            peak_budget=peak_budget,
        )


def _xor_const_into_targets(
    b: CircuitBuilder,
    ctrl: Optional[int],
    targets: Sequence[int],
    val: int,
) -> None:
    if val == 0:
        return
    if ctrl is None:
        for bit_idx, q in enumerate(targets):
            if (val >> bit_idx) & 1:
                b.x(q)
    else:
        for bit_idx, q in enumerate(targets):
            if (val >> bit_idx) & 1:
                b.cnot(ctrl, q)


def qrom_unary_lookup(
    b: CircuitBuilder,
    addr: Sequence[int],
    table: Sequence[Optional[int]],
    targets: Sequence[int],
    ctrl: Optional[int] = None,
) -> None:
    """Babbush et al. (2018) / Gidney unary-iteration QROM: targets ^= table[addr].

    - `addr` is LSB-first (addr[0] is 2^0, addr[-1] is MSB).
    - `table` has length <= 2^len(addr); `None` entries are treated as don't-cares and pruned.
    - Identical subtrees are automatically merged (variable-spaced QROM pruning!).
    - Cost for M distinct entries: at most M - 2 Toffolis (0 for root, 1 AND + 1 CNOT + 1 AND_DAG per internal split)
      and at most len(addr) - 1 temporary ancilla qubits!
    """
    n_addr = len(addr)
    full_len = 1 << n_addr
    padded: List[Optional[int]] = list(table) + [None] * (full_len - len(table))

    def _recurse(bit_pos: int, cur_ctrl: Optional[int], lo: int, hi: int) -> None:
        # Collect non-None values in [lo, hi)
        vals = [padded[i] for i in range(lo, hi) if padded[i] is not None]
        if not vals:
            return
        # Variable-spaced pruning: if all active entries in subtree are identical!
        first = vals[0]
        if all(v == first for v in vals):
            assert first is not None
            _xor_const_into_targets(b, cur_ctrl, targets, first)
            return
        assert bit_pos >= 0
        mid = (lo + hi) >> 1
        left_active = any(padded[i] is not None for i in range(lo, mid))
        right_active = any(padded[i] is not None for i in range(mid, hi))
        q_bit = addr[bit_pos]

        if left_active and not right_active:
            if cur_ctrl is None:
                b.x(q_bit)
                _recurse(bit_pos - 1, q_bit, lo, mid)
                b.x(q_bit)
            else:
                child = b.alloc()
                b.x(q_bit)
                b.and_gate(cur_ctrl, q_bit, child)
                b.x(q_bit)
                _recurse(bit_pos - 1, child, lo, mid)
                b.x(q_bit)
                b.and_dag(cur_ctrl, q_bit, child)
                b.x(q_bit)
                b.free(child)
        elif right_active and not left_active:
            if cur_ctrl is None:
                _recurse(bit_pos - 1, q_bit, mid, hi)
            else:
                child = b.alloc()
                b.and_gate(cur_ctrl, q_bit, child)
                _recurse(bit_pos - 1, child, mid, hi)
                b.and_dag(cur_ctrl, q_bit, child)
                b.free(child)
        else:
            # Both branches active: Babbush-Gidney CNOT trick (1 Toffoli for BOTH branches!)
            if cur_ctrl is None:
                b.x(q_bit)
                _recurse(bit_pos - 1, q_bit, lo, mid)
                b.x(q_bit)
                _recurse(bit_pos - 1, q_bit, mid, hi)
            else:
                child = b.alloc()
                b.x(q_bit)
                b.and_gate(cur_ctrl, q_bit, child)
                b.x(q_bit)
                _recurse(bit_pos - 1, child, lo, mid)
                # Flip child from (cur_ctrl & ~q_bit) to (cur_ctrl & q_bit) with 0 Toffolis!
                b.cnot(cur_ctrl, child)
                _recurse(bit_pos - 1, child, mid, hi)
                b.and_dag(cur_ctrl, q_bit, child)
                b.free(child)

    _recurse(n_addr - 1, ctrl, 0, full_len)


def compute_all_zeros_and(b: CircuitBuilder, bits: Sequence[int], out: int) -> None:
    """Compute out = AND_{q in bits} (~q) cleanly into zero-initialized qubit `out`.

    Cost: len(bits) - 1 Toffolis (uses `AND` + `AND_DAG` on intermediate tree).
    Special case len(bits) == 1: 0 Toffolis (`X`, `CNOT`, `X`).
    """
    k = len(bits)
    if k == 0:
        b.x(out)
        return
    if k == 1:
        b.x(bits[0])
        b.cnot(bits[0], out)
        b.x(bits[0])
        return
    if k == 2:
        b.x(bits[0])
        b.x(bits[1])
        b.and_gate(bits[0], bits[1], out)
        b.x(bits[0])
        b.x(bits[1])
        return

    # Balanced or chain AND tree of ~bits, immediately uncomputing intermediate nodes
    for q in bits:
        b.x(q)
    temps = b.alloc_reg(k - 2)
    b.and_gate(bits[0], bits[1], temps[0])
    for i in range(2, k - 1):
        b.and_gate(temps[i - 2], bits[i], temps[i - 1])
    b.and_gate(temps[k - 3], bits[k - 1], out)
    for i in range(k - 2, 1, -1):
        b.and_dag(temps[i - 2], bits[i], temps[i - 1])
    b.and_dag(bits[0], bits[1], temps[0])
    b.free_reg(temps)
    for q in bits:
        b.x(q)


def uncompute_all_zeros_and(b: CircuitBuilder, bits: Sequence[int], out: int) -> None:
    """Uncompute out = AND_{q in bits} (~q) back to 0 using measurement-based AND_DAG on `out`.

    Cost: max(0, len(bits) - 2) Toffolis (recomputes intermediate chain, frees `out` at 0 Toffolis!).
    """
    k = len(bits)
    if k == 0:
        b.x(out)
        return
    if k == 1:
        b.x(bits[0])
        b.cnot(bits[0], out)
        b.x(bits[0])
        return
    if k == 2:
        b.x(bits[0])
        b.x(bits[1])
        b.and_dag(bits[0], bits[1], out)
        b.x(bits[0])
        b.x(bits[1])
        return

    for q in bits:
        b.x(q)
    temps = b.alloc_reg(k - 2)
    b.and_gate(bits[0], bits[1], temps[0])
    for i in range(2, k - 1):
        b.and_gate(temps[i - 2], bits[i], temps[i - 1])
    b.and_dag(temps[k - 3], bits[k - 1], out)
    for i in range(k - 2, 1, -1):
        b.and_dag(temps[i - 2], bits[i], temps[i - 1])
    b.and_dag(bits[0], bits[1], temps[0])
    b.free_reg(temps)
    for q in bits:
        b.x(q)


def apply_phase_kickback(
    b: CircuitBuilder,
    reg: Sequence[int],
    lsb_weight_exp: int,
    scale: float = 1.0,
) -> None:
    """Apply diagonal phase exp(2*pi*i * scale * sum_j reg[j] * 2^(lsb_weight_exp + j)).

    Skips integer weights (>= 1 turn when scale==1), uses Clifford PHASE for 1/2 & 1/4 turns,
    exact T/TDG for 1/8 & 7/8 turns, and finer PHASE rotations for smaller weights.
    """
    for j, q in enumerate(reg):
        angle_turns = scale * math.ldexp(1.0, lsb_weight_exp + j)
        b.phase(q, angle_turns)
