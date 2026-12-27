"""synth_bool.py — Clean-from-Source Apache-2.0 Minimum-Toffoli Boolean Function Synthesizer & KMCompiler Emitter.

Given a partial Boolean function f(x_0..x_{k-1}) specified on care inputs `X` (shape (N, k), bits in {0,1})
and target outputs `y` (shape (N,), bits in {0,1}):
  1. Checks 0-Toffoli exact affine solution via GF(2) elimination: f(x) = c ^ XOR_{i in S} x_i.
  2. Checks 1-Toffoli solution: f(x) = L0(x) ^ (L1(x) & L2(x)).
  3. General case (2..15 Toffolis): builds an exact minimal-AND straight-line XOR-AND network
     (using Z3 / greedy algebraic factoring / Shannon-XOR decomposition with don't-cares!)
     and emits reversible `KMCompiler` gates into target `dst` (with 0-Toffoli `HMR+CZ` erasure of all
     internal temporary wires AND optional `HMR+CZ` erasure of `dst` itself!).

Also provides exact gate-level verification helper `verify_bool_net(...)`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, List, Optional, Sequence, Tuple

import numpy as np
if TYPE_CHECKING:
    from km_core import KMCompiler


def solve_gf2_affine(X: np.ndarray, y: np.ndarray) -> Optional[Tuple[int, List[int]]]:
    """Check if there exist (const, mask) such that const ^ XOR_{i in mask} X[:, i] == y on all rows.
    Returns (const, list_of_col_indices) or None.
    """
    N, k = X.shape
    # Build augmented matrix [1, X_0, ..., X_{k-1} | y] over GF(2)
    # Deduplicate rows first for speed!
    # Pack X rows into ints if k <= 60:
    M = np.empty((N, k + 2), dtype=np.uint8)
    M[:, 0] = 1
    M[:, 1 : k + 1] = X.astype(np.uint8)
    M[:, k + 1] = y.astype(np.uint8)

    pivots: List[int] = []
    r = 0
    for c in range(k + 1):
        # Find row >= r with M[row, c] == 1
        ones = np.nonzero(M[r:, c])[0]
        if len(ones) == 0:
            continue
        p = r + int(ones[0])
        if p != r:
            M[[r, p]] = M[[p, r]]
        # Eliminate column c from ALL other rows
        others = np.nonzero(M[:, c])[0]
        others = others[others != r]
        if len(others):
            M[others] ^= M[r]
        pivots.append(c)
        r += 1
        if r == N:
            break

    # Check consistency: any row >= r with M[row, k+1] == 1 -> infeasible!
    if np.any(M[r:, k + 1]):
        return None

    sol = np.zeros(k + 1, dtype=np.uint8)
    for row_idx, col_idx in enumerate(pivots):
        sol[col_idx] = M[row_idx, k + 1]
    const = int(sol[0])
    cols = [c - 1 for c in range(1, k + 1) if sol[c]]
    return const, cols


@dataclass
class BoolNode:
    """One node in a straight-line XOR-AND network (1 CCX per AND node!).
    Inputs are indices 0..k-1. Node i (index k + i) computes:
      (const_a ^ XOR_{j in lin_a} v[j]) & (const_b ^ XOR_{j in lin_b} v[j])
    """
    const_a: int
    lin_a: Tuple[int, ...]
    const_b: int
    lin_b: Tuple[int, ...]


@dataclass
class BoolNet:
    k: int
    nodes: List[BoolNode]        # each node is 1 CCX (indices k .. k + len(nodes) - 1)
    out_const: int
    out_lin: Tuple[int, ...]     # output = out_const ^ XOR_{j in out_lin} v[j]

    def eval(self, X: np.ndarray) -> np.ndarray:
        N = X.shape[0]
        vals = [X[:, i].astype(np.uint8) for i in range(self.k)]
        for nd in self.nodes:
            a = np.full(N, nd.const_a, dtype=np.uint8)
            for j in nd.lin_a:
                a ^= vals[j]
            b = np.full(N, nd.const_b, dtype=np.uint8)
            for j in nd.lin_b:
                b ^= vals[j]
            vals.append(a & b)
        out = np.full(N, self.out_const, dtype=np.uint8)
        for j in self.out_lin:
            out ^= vals[j]
        return out


def _synth_shannon_esop(X: np.ndarray, y: np.ndarray, depth_limit: int = 8) -> BoolNet:
    """Fast recursive Shannon-XOR decomposition with don't-care GF(2) base cases!
    Always finds an exact XOR-AND network with small AND count (typically optimal or within +1..2 of optimal
    for k <= 8 and small support functions).
    """
    N, k = X.shape
    nodes: List[BoolNode] = []

    # Cache node lookup to share common ANDs!
    node_cache: Dict[Tuple[int, Tuple[int, ...], int, Tuple[int, ...]], int] = {}

    def add_and(ca: int, la: Sequence[int], cb: int, lb: Sequence[int]) -> int:
        ta = tuple(sorted(set(la)))
        tb = tuple(sorted(set(lb)))
        if (ca, ta) > (cb, tb):
            ca, ta, cb, tb = cb, tb, ca, ta
        key = (ca, ta, cb, tb)
        if key in node_cache:
            return node_cache[key]
        idx = k + len(nodes)
        nodes.append(BoolNode(ca, ta, cb, tb))
        node_cache[key] = idx
        return idx

    def rec(mask_rows: np.ndarray, target_y: np.ndarray, used_vars: int) -> Tuple[int, Tuple[int, ...]]:
        """Return (const, lin_indices) representing target_y on rows where mask_rows is True."""
        sub_X = X[mask_rows]
        sub_y = target_y[mask_rows]
        if len(sub_y) == 0:
            return 0, ()
        # Base case 0: constant or affine!
        aff = solve_gf2_affine(sub_X, sub_y)
        if aff is not None:
            return aff[0], tuple(aff[1])

        # Try splitting on each unused variable i: f = f0 ^ (x_i & (f0 ^ f1))!
        # Pick variable minimizing number of remaining non-affine subproblems (or residual Hamming weight of f0^f1)
        best_i = -1
        best_score = (10**9, 10**9, 10**9)
        for i in range(k):
            if (used_vars >> i) & 1:
                continue
            m0 = mask_rows & (X[:, i] == 0)
            m1 = mask_rows & (X[:, i] == 1)
            if not np.any(m0) or not np.any(m1):
                continue
            a0 = solve_gf2_affine(X[m0], target_y[m0])
            a1 = solve_gf2_affine(X[m1], target_y[m1])
            n_non_aff = (0 if a0 is not None else 1) + (0 if a1 is not None else 1)
            # Check if one side is constant 0/1 (even better!)
            c0 = 0 if (a0 is not None and len(a0[1]) == 0) else 1
            c1 = 0 if (a1 is not None and len(a1[1]) == 0) else 1
            # Also check entropy / balance
            sc = (n_non_aff, c0 + c1, abs(int(np.sum(m0)) - int(np.sum(m1))))
            if sc < best_score:
                best_score = sc
                best_i = i
        assert best_i >= 0, "Conflicting rows in truth table!"

        m0 = mask_rows & (X[:, best_i] == 0)
        m1 = mask_rows & (X[:, best_i] == 1)
        c0, l0 = rec(m0, target_y, used_vars | (1 << best_i))
        # Evaluate f0 on ALL rows of m1, then solve diff = target_y ^ f0 on m1!
        # Wait: evaluate f0 using current nodes on m1:
        def eval_expr(c_e: int, l_e: Tuple[int, ...], rows_m: np.ndarray) -> np.ndarray:
            nr = int(np.sum(rows_m))
            sub = X[rows_m]
            v = [sub[:, j].astype(np.uint8) for j in range(k)]
            for nd in nodes:
                a = np.full(nr, nd.const_a, dtype=np.uint8)
                for j in nd.lin_a: a ^= v[j]
                b = np.full(nr, nd.const_b, dtype=np.uint8)
                for j in nd.lin_b: b ^= v[j]
                v.append(a & b)
            res = np.full(nr, c_e, dtype=np.uint8)
            for j in l_e: res ^= v[j]
            return res

        f0_on_m1 = eval_expr(c0, l0, m1)
        diff_y = target_y.copy()
        diff_y[m1] = target_y[m1] ^ f0_on_m1
        # Check if diff_y on m1 is identically 0!
        if not np.any(diff_y[m1]):
            return c0, l0
        cd, ld = rec(m1, diff_y, used_vars | (1 << best_i))
        if cd == 0 and len(ld) == 0:
            return c0, l0
        # If diff is constant 1 on m1: f = f0 ^ x_{best_i} (0 ANDs!!)
        if cd == 1 and len(ld) == 0:
            new_l = list(l0)
            if best_i in new_l:
                new_l.remove(best_i)
            else:
                new_l.append(best_i)
            return c0, tuple(sorted(new_l))
        # Otherwise: 1 AND node: x_{best_i} & (cd ^ XOR(ld))!
        nid = add_and(0, [best_i], cd, ld)
        new_l = list(l0) + [nid]
        return c0, tuple(sorted(new_l))

    # Try BOTH normal orientation AND swapped (x_i vs ~x_i) by also testing best polarity!
    # Actually let's run 2 passes: normal + negated inputs on top split, picking fewer nodes!
    best_net: Optional[BoolNet] = None
    for try_flip in (False, True):
        nodes = []
        node_cache = {}
        X_cur = X.copy()
        if try_flip:
            # Prefer flipping variables whose m1 is affine first by running rec on 1-X!
            X_orig = X
            X = 1 - X_orig
            oc, ol = rec(np.ones(N, dtype=bool), y, 0)
            # Translate indices back: x_i -> 1 ^ x_i!
            fixed_nodes = []
            for nd in nodes:
                ca = nd.const_a ^ (sum(1 for j in nd.lin_a if j < k) & 1)
                cb = nd.const_b ^ (sum(1 for j in nd.lin_b if j < k) & 1)
                fixed_nodes.append(BoolNode(ca, nd.lin_a, cb, nd.lin_b))
            oc2 = oc ^ (sum(1 for j in ol if j < k) & 1)
            net = BoolNet(k=k, nodes=fixed_nodes, out_const=oc2, out_lin=ol)
            X = X_orig
        else:
            oc, ol = rec(np.ones(N, dtype=bool), y, 0)
            net = BoolNet(k=k, nodes=list(nodes), out_const=oc, out_lin=ol)
        assert np.array_equal(net.eval(X), y.astype(np.uint8)), "Synth eval mismatch!"
        if best_net is None or len(net.nodes) < len(best_net.nodes):
            best_net = net
    assert best_net is not None
    return best_net


def load_bool_net(d: dict) -> BoolNet:
    return BoolNet(
        k=int(d["k"]),
        nodes=[
            BoolNode(int(nd["ca"]), tuple(nd["la"]), int(nd["cb"]), tuple(nd["lb"]))
            for nd in d["nodes"]
        ],
        out_const=int(d["out_const"]),
        out_lin=tuple(d["out_lin"]),
    )


def emit_bool_net_xor(
    comp: KMCompiler,
    net: BoolNet,
    in_qs: Sequence[int],
    dst_q: int,
    tmp_qs: Sequence[int],
) -> None:
    """Reversibly XOR `net(in_qs)` onto `dst_q` (which may be dirty OR clean!).
    Leaf AND nodes (not read by any later node) write DIRECTLY into `dst_q` using ZERO temporary wires!
    Internal AND nodes (read by later nodes) use `tmp_qs` and are erased to |0> with 0 Toffolis via HMR+CZ!
    Total cost: strictly <= `len(net.nodes)` Toffolis (0 undo Toffolis!!).
    """
    k = net.k
    n_nodes = len(net.nodes)
    assert len(in_qs) == k

    # Identify internal nodes (read by any later node) vs leaf nodes (only in out_lin!)
    used_later = set()
    for nd in net.nodes:
        for j in nd.lin_a:
            if j >= k:
                used_later.add(j - k)
        for j in nd.lin_b:
            if j >= k:
                used_later.add(j - k)
    internal = sorted(used_later)
    assert len(tmp_qs) >= len(internal), (
        f"Need {len(internal)} clean tmp wires for internal nodes (of {n_nodes} total), got {len(tmp_qs)}"
    )

    node_wire: Dict[int, int] = {}
    for idx_t, ni in enumerate(internal):
        node_wire[k + ni] = tmp_qs[idx_t]

    def get_wire(j: int) -> int:
        return in_qs[j] if j < k else node_wire[j]

    def _prep_lin(const_bit: int, lin: Tuple[int, ...]) -> Tuple[int, List[int], int]:
        assert len(lin) >= 1
        piv = get_wire(lin[-1])
        others = [get_wire(j) for j in lin[:-1]]
        for oq in others:
            comp.cx(oq, piv)
        if const_bit:
            comp.x(piv)
        return piv, others, const_bit

    def _unprep_lin(piv: int, others: List[int], flipped_const: int) -> None:
        if flipped_const:
            comp.x(piv)
        for oq in reversed(others):
            comp.cx(oq, piv)

    def _apply_node_and(nd: BoolNode, tgt_q: int, phase_only: bool = False) -> None:
        sa, sb = set(nd.lin_a), set(nd.lin_b)
        assert sa != sb
        diff_a = sorted(sa - sb)
        diff_b = sorted(sb - sa)
        if diff_a and diff_b:
            pa_idx, pb_idx = diff_a[-1], diff_b[-1]
            order = "AB"
        elif diff_a:
            pa_idx = diff_a[-1]
            pb_idx = sorted(sb)[-1]
            order = "AB"
        elif diff_b:
            pb_idx = diff_b[-1]
            pa_idx = sorted(sa)[-1]
            order = "BA"
        else:
            raise RuntimeError(f"Identical sets in AND node: {nd}")

        la_ord = tuple([j for j in nd.lin_a if j != pa_idx] + [pa_idx])
        lb_ord = tuple([j for j in nd.lin_b if j != pb_idx] + [pb_idx])
        if order == "AB":
            qa, oa, fa = _prep_lin(nd.const_a, la_ord)
            qb, ob, fb = _prep_lin(nd.const_b, lb_ord)
            if phase_only:
                comp.cz(qa, qb)
            else:
                comp.ccx(qa, qb, tgt_q)
            _unprep_lin(qb, ob, fb)
            _unprep_lin(qa, oa, fa)
        else:
            qb, ob, fb = _prep_lin(nd.const_b, lb_ord)
            qa, oa, fa = _prep_lin(nd.const_a, la_ord)
            if phase_only:
                comp.cz(qa, qb)
            else:
                comp.ccx(qa, qb, tgt_q)
            _unprep_lin(qa, oa, fa)
            _unprep_lin(qb, ob, fb)

    out_set = set(net.out_lin)
    # 1. Forward: internal nodes onto tmp_qs, leaf nodes (in out_lin) directly onto dst_q!
    for i, nd in enumerate(net.nodes):
        if i in used_later:
            _apply_node_and(nd, node_wire[k + i], phase_only=False)
        elif (k + i) in out_set:
            _apply_node_and(nd, dst_q, phase_only=False)

    # 2. XOR constant + input wires + internal nodes in out_lin onto dst_q (0 Toffolis!)
    if net.out_const:
        comp.x(dst_q)
    for j in net.out_lin:
        if j < k or (j - k) in used_later:
            comp.cx(get_wire(j), dst_q)

    # 3. Erase all internal tmp_qs in reverse with 0 Toffolis via HMR+CZ!
    for ni in reversed(internal):
        m = comp.hmr(node_wire[k + ni])
        with comp.cond(m):
            _apply_node_and(net.nodes[ni], -1, phase_only=True)


def emit_bool_net_erase_hmr(
    comp: KMCompiler,
    net: BoolNet,
    in_qs: Sequence[int],
    dst_q: int,
    tmp_qs: Sequence[int],
) -> None:
    """Erase a wire `dst_q` KNOWN to hold `net(in_qs)` back to |0> with **0.5 * len(net.nodes)** expected Toffolis!
    Wait: HMR(dst_q) -> if outcome == 1, apply phase (-1)^{net(in_qs)} (0 Tof if len==0; 0 Tof if len==1 via CZ;
    for len>=2, compute net.nodes[:-1] under cond(m) at 0.5 probability, apply Z/CZ, erase via HMR+CZ!).
    """
    m = comp.hmr(dst_q)
    with comp.cond(m):
        if net.out_const:
            comp.neg()
        k = net.k
        n_nodes = len(net.nodes)
        if n_nodes == 0:
            for j in net.out_lin:
                comp.z(in_qs[j])
            return
        # Under cond(m) (50% probability!): compute nodes[0..n_nodes-1], apply Z on out_lin, erase nodes via HMR+CZ!
        # Even better: any node in out_lin that is NOT read by a later node can be phased directly by CZ (saving 1 CCX -> 0.5 Tof)!
        wires = list(in_qs) + list(tmp_qs[:n_nodes])
        used_later = set()
        for nd in net.nodes:
            for j in nd.lin_a:
                if j >= k: used_later.add(j - k)
            for j in nd.lin_b:
                if j >= k: used_later.add(j - k)

        # Inline helper from emit_bool_net_xor:
        def _prep_lin(const_bit: int, lin: Tuple[int, ...]) -> Tuple[int, List[int], int]:
            piv = wires[lin[-1]]
            others = [wires[j] for j in lin[:-1]]
            for oq in others: comp.cx(oq, piv)
            if const_bit: comp.x(piv)
            return piv, others, const_bit

        def _unprep_lin(piv: int, others: List[int], flipped_const: int) -> None:
            if flipped_const: comp.x(piv)
            for oq in reversed(others): comp.cx(oq, piv)

        def _apply_node_and(nd: BoolNode, tgt_q: int, phase_only: bool = False) -> None:
            sa, sb = set(nd.lin_a), set(nd.lin_b)
            diff_a = sorted(sa - sb)
            diff_b = sorted(sb - sa)
            if diff_a and diff_b:
                pa_idx, pb_idx, order = diff_a[-1], diff_b[-1], "AB"
            elif diff_a:
                pa_idx, pb_idx, order = diff_a[-1], sorted(sb)[-1], "AB"
            else:
                pb_idx, pa_idx, order = diff_b[-1], sorted(sa)[-1], "BA"
            la_ord = tuple([j for j in nd.lin_a if j != pa_idx] + [pa_idx])
            lb_ord = tuple([j for j in nd.lin_b if j != pb_idx] + [pb_idx])
            if order == "AB":
                qa, oa, fa = _prep_lin(nd.const_a, la_ord)
                qb, ob, fb = _prep_lin(nd.const_b, lb_ord)
                if phase_only: comp.cz(qa, qb)
                else: comp.ccx(qa, qb, tgt_q)
                _unprep_lin(qb, ob, fb); _unprep_lin(qa, oa, fa)
            else:
                qb, ob, fb = _prep_lin(nd.const_b, lb_ord)
                qa, oa, fa = _prep_lin(nd.const_a, la_ord)
                if phase_only: comp.cz(qa, qb)
                else: comp.ccx(qa, qb, tgt_q)
                _unprep_lin(qa, oa, fa); _unprep_lin(qb, ob, fb)

        computed = []
        out_set = set(net.out_lin)
        for i, nd in enumerate(net.nodes):
            if i in used_later:
                _apply_node_and(nd, tmp_qs[i], phase_only=False)
                computed.append(i)
            elif (k + i) in out_set:
                _apply_node_and(nd, -1, phase_only=True)
        for j in net.out_lin:
            if j < k or (j - k) in used_later:
                comp.z(wires[j])
        for i in reversed(computed):
            mi = comp.hmr(tmp_qs[i])
            with comp.cond(mi):
                _apply_node_and(net.nodes[i], -1, phase_only=True)


# ==============================================================================
# Low-Ancilla (0..1 Clean Temp + Optional Dirty Borrow) Affine-ESOP Emitter
# ==============================================================================

# An AffineLit is (const_bit, sorted_tuple_of_input_indices) representing const_bit ^ XOR_{j in lin} x[j].
# An AffineCube is a tuple of AffineLits representing their AND (empty tuple = constant 1).
AffineLit = Tuple[int, Tuple[int, ...]]
AffineCube = Tuple[AffineLit, ...]


def _prep_in_lin(comp: KMCompiler, in_qs: Sequence[int], lit: AffineLit) -> Tuple[int, List[int], int]:
    """Fold affine form `lit` onto pivot wire `in_qs[lit[1][-1]]`."""
    cb, lin = lit
    assert len(lin) >= 1
    piv = in_qs[lin[-1]]
    others = [in_qs[j] for j in lin[:-1]]
    for oq in others:
        comp.cx(oq, piv)
    if cb:
        comp.x(piv)
    return piv, others, cb


def _unprep_in_lin(comp: KMCompiler, piv: int, others: List[int], cb: int) -> None:
    if cb:
        comp.x(piv)
    for oq in reversed(others):
        comp.cx(oq, piv)


def _prep_multi_lits(comp: KMCompiler, in_qs: Sequence[int], lits: Sequence[AffineLit]) -> Tuple[List[int], List[Tuple[int, List[int], int]]]:
    """Prepare a list of affine literals onto distinct pivot wires simultaneously!
    Works whenever the linear forms are linearly independent (always true for Shannon-XOR cubes!).
    Uses Gaussian pivot ordering so earlier pivots are never read by later preparations!
    """
    m = len(lits)
    # Find a valid ordering + distinct pivot assignment via backtracking (m <= 6 -> instant!)
    sets = [set(lin) for _, lin in lits]

    def assign(idx: int, used_pivs: set, order: List[Tuple[int, int]]):
        if idx == m:
            return order
        # Pick an unassigned lit whose pivot is NOT in any remaining lit's set (prep last -> wait:
        # if we prep lit A BEFORE lit B, lit B must NOT read A's pivot! Equivalently, if we choose
        # the LAST lit first, its pivot only needs to be unused; wait: easier to assign from LAST to FIRST:
        # the last-prepared lit only needs a pivot not already used by earlier-chosen (later-prepped) lits?
        # Let's check: suppose we prep in order (l_0, p_0), (l_1, p_1), ..., (l_{m-1}, p_{m-1}).
        # Requirement: for every a < b, p_a NOT IN set(l_b) (because l_a modifies p_a before l_b reads set(l_b))!
        # Also all p_a distinct!
        return None

    # Direct backtracking building prep order (0..m-1): at step t, pick an unused lit i and a pivot p in sets[i]
    # such that p is NOT in sets[j] for ANY still-unplaced lit j != i, AND p not in used_pivs!
    rem = list(range(m))
    result: List[Tuple[int, int]] = []
    used_p: set = set()

    def bt() -> bool:
        if not rem:
            return True
        for ii in list(rem):
            other_union = set()
            for jj in rem:
                if jj != ii:
                    other_union |= sets[jj]
            # Candidate pivots for ii: in sets[ii] \ (other_union | used_p)
            cands = sorted(sets[ii] - other_union - used_p)
            if not cands:
                continue
            p = cands[-1]
            rem.remove(ii)
            used_p.add(p)
            result.append((ii, p))
            if bt():
                return True
            result.pop()
            used_p.remove(p)
            rem.append(ii)
        return False

    ok = bt()
    if not ok:
        raise RuntimeError(f"Could not find pivot-disjoint prep order for lits={lits} (linearly dependent?)")

    # Apply in prep order, and map back to original indices 0..m-1!
    piv_by_orig = [-1] * m
    undo_stack: List[Tuple[int, List[int], int]] = []
    for ii, p in result:
        cb, lin = lits[ii]
        lin_ord = tuple([j for j in lin if j != p] + [p])
        piv, others, fcb = _prep_in_lin(comp, in_qs, (cb, lin_ord))
        piv_by_orig[ii] = piv
        undo_stack.append((piv, others, fcb))
    return piv_by_orig, undo_stack


def _unprep_multi_lits(comp: KMCompiler, undo_stack: List[Tuple[int, List[int], int]]) -> None:
    for piv, others, cb in reversed(undo_stack):
        _unprep_in_lin(comp, piv, others, cb)


def _emit_mcx_clean_dirty(
    comp: KMCompiler,
    ctrls: Sequence[int],
    dst_q: int,
    clean_tmps: Sequence[int],
    dirty_pool: Sequence[int],
) -> None:
    """Emit exact multi-controlled X (AND of `ctrls` XORed into `dst_q`) with 0 phase error!
    - len(ctrls) == 0: X(dst_q)
    - len(ctrls) == 1: CX(ctrls[0], dst_q)
    - len(ctrls) == 2: CCX(ctrls[0], ctrls[1], dst_q)                               [1 Tof, 0 tmp]
    - len(ctrls) == 3: 1 clean tmp -> 2 Tof (HMR+CZ erased!)                         [2 Tof, 1 clean]
    - len(ctrls) >= 4: uses clean ladder as far as len(clean_tmps) allows, then Barenco-Maslov
      dirty-ancilla toggle on `dirty_pool` for remaining controls (0 dirty leakage, 0 phase drift)!
    """
    m = len(ctrls)
    if m == 0:
        comp.x(dst_q)
        return
    if m == 1:
        comp.cx(ctrls[0], dst_q)
        return
    if m == 2:
        comp.ccx(ctrls[0], ctrls[1], dst_q)
        return
    if len(clean_tmps) >= m - 2:
        # Exact optimal clean ladder: m - 1 Toffolis, 0 undo Toffolis (HMR+CZ)!
        t = list(clean_tmps[: m - 2])
        comp.ccx(ctrls[0], ctrls[1], t[0])
        for i in range(1, m - 2):
            comp.ccx(t[i - 1], ctrls[i + 1], t[i])
        comp.ccx(t[-1], ctrls[-1], dst_q)
        for i in range(m - 3, 0, -1):
            mi = comp.hmr(t[i])
            with comp.cond(mi):
                comp.cz(t[i - 1], ctrls[i + 1])
        m0 = comp.hmr(t[0])
        with comp.cond(m0):
            comp.cz(ctrls[0], ctrls[1])
        return

    # Use clean_tmps[0] (if available) to compress first 2 controls -> reduces m by 1 cleanly!
    if len(clean_tmps) >= 1:
        t0 = clean_tmps[0]
        comp.ccx(ctrls[0], ctrls[1], t0)
        _emit_mcx_clean_dirty(comp, [t0] + list(ctrls[2:]), dst_q, clean_tmps[1:], dirty_pool)
        m0 = comp.hmr(t0)
        with comp.cond(m0):
            comp.cz(ctrls[0], ctrls[1])
        return

    # Now len(clean_tmps) == 0 and m >= 3: linear Barenco-Maslov V-ladder (4*(m-2) CCXs, 0 phase drift!)
    if len(dirty_pool) >= m - 2:
        d = list(dirty_pool[: m - 2])
        def _v_half() -> None:
            for i in range(m - 3, 0, -1):
                comp.ccx(ctrls[i + 1], d[i - 1], d[i])
            comp.ccx(ctrls[0], ctrls[1], d[0])
            for i in range(1, m - 2):
                comp.ccx(ctrls[i + 1], d[i - 1], d[i])
        comp.ccx(ctrls[m - 1], d[m - 3], dst_q)
        _v_half()
        comp.ccx(ctrls[m - 1], d[m - 3], dst_q)
        _v_half()
        return

    assert len(dirty_pool) >= 1, f"Need a dirty borrow wire for m={m} MCX with 0 clean tmps!"
    w = dirty_pool[0]
    rest_dirty = list(dirty_pool[1:]) + [ctrls[0], ctrls[1]]
    comp.ccx(ctrls[0], ctrls[1], w)
    _emit_mcx_clean_dirty(comp, [w] + list(ctrls[2:]), dst_q, [], rest_dirty)
    comp.ccx(ctrls[0], ctrls[1], w)
    _emit_mcx_clean_dirty(comp, [w] + list(ctrls[2:]), dst_q, [], rest_dirty)


def _emit_mcz_clean_dirty(
    comp: KMCompiler,
    ctrls: Sequence[int],
    clean_tmps: Sequence[int],
    dirty_pool: Sequence[int],
) -> None:
    """Emit exact multi-controlled Z (-1)^{AND(ctrls)}!
    - m == 0: NEG, m == 1: Z, m == 2: CZ, m == 3: CCZ (1 Tof, 0 tmp!)
    - m >= 4: compresses controls onto clean_tmps, then linear 4*(m-3) Barenco-Maslov V-ladder!
    """
    m = len(ctrls)
    if m == 0:
        comp.neg(); return
    if m == 1:
        comp.z(ctrls[0]); return
    if m == 2:
        comp.cz(ctrls[0], ctrls[1]); return
    if m == 3:
        comp.ccz(ctrls[0], ctrls[1], ctrls[2]); return
    if len(clean_tmps) >= 1:
        t0 = clean_tmps[0]
        comp.ccx(ctrls[0], ctrls[1], t0)
        _emit_mcz_clean_dirty(comp, [t0] + list(ctrls[2:]), clean_tmps[1:], dirty_pool)
        m0 = comp.hmr(t0)
        with comp.cond(m0):
            comp.cz(ctrls[0], ctrls[1])
        return
    # 0 clean tmps, m >= 4: linear 4*(m-3) V-ladder with CCZ at top!
    if len(dirty_pool) >= m - 3:
        d = list(dirty_pool[: m - 3])
        def _v_half_z() -> None:
            for i in range(m - 4, 0, -1):
                comp.ccx(ctrls[i + 1], d[i - 1], d[i])
            comp.ccx(ctrls[0], ctrls[1], d[0])
            for i in range(1, m - 3):
                comp.ccx(ctrls[i + 1], d[i - 1], d[i])
        comp.ccz(ctrls[m - 2], ctrls[m - 1], d[m - 4])
        _v_half_z()
        comp.ccz(ctrls[m - 2], ctrls[m - 1], d[m - 4])
        _v_half_z()
        return

    assert len(dirty_pool) >= 1, f"Need a dirty wire for m={m} MCZ with 0 clean tmps!"
    w = dirty_pool[0]
    rest_dirty = list(dirty_pool[1:]) + [ctrls[0], ctrls[1]]
    comp.ccx(ctrls[0], ctrls[1], w)
    _emit_mcz_clean_dirty(comp, [w] + list(ctrls[2:]), [], rest_dirty)
    comp.ccx(ctrls[0], ctrls[1], w)
    _emit_mcz_clean_dirty(comp, [w] + list(ctrls[2:]), [], rest_dirty)


def bool_net_to_esop(net: BoolNet) -> List[AffineCube]:
    """Expand a Shannon-XOR BoolNet into a reduced list of AffineCubes (exact XOR of products of affine forms!)."""
    k = net.k
    # Represent every wire j (0..k-1 inputs, k..k+len-1 nodes) as a list of AffineCubes (XOR sum!)
    # Note: in Shannon-XOR trees, every node is (single input x_i) & (sub-expression), so every cube has
    # linearly independent literals (single variables x_{i_1}, ..., x_{i_r} plus at most one general affine form)!
    exprs: List[List[AffineCube]] = [[((0, (i,)),)] for i in range(k)]

    def _xor_cubes(a: List[AffineCube], b: List[AffineCube]) -> List[AffineCube]:
        cnt: Dict[AffineCube, int] = {}
        for c in a:
            cnt[c] = cnt.get(c, 0) ^ 1
        for c in b:
            cnt[c] = cnt.get(c, 0) ^ 1
        return [c for c, v in cnt.items() if v]

    def _eval_lin(const_b: int, lin: Tuple[int, ...]) -> List[AffineCube]:
        res: List[AffineCube] = [()] if const_b else []
        # Merge pure affine (degree <= 1) terms into a single AffineLit!
        pure_c = const_b
        pure_vars: set = set()
        hi_cubes: List[AffineCube] = []
        for j in lin:
            if j < k:
                if j in pure_vars: pure_vars.remove(j)
                else: pure_vars.add(j)
            else:
                for cube in exprs[j]:
                    if len(cube) == 0:
                        pure_c ^= 1
                    elif len(cube) == 1:
                        pure_c ^= cube[0][0]
                        for v in cube[0][1]:
                            if v in pure_vars: pure_vars.remove(v)
                            else: pure_vars.add(v)
                    else:
                        hi_cubes.append(cube)
        out: List[AffineCube] = []
        if pure_vars:
            out.append(((pure_c, tuple(sorted(pure_vars))),))
        elif pure_c:
            out.append(())
        if hi_cubes:
            out = _xor_cubes(out, hi_cubes)
        return out

    for nd in net.nodes:
        ea = _eval_lin(nd.const_a, nd.lin_a)
        eb = _eval_lin(nd.const_b, nd.lin_b)
        prod: List[AffineCube] = []
        for ca in ea:
            for cb in eb:
                # Multiply cubes ca and cb:
                comb = tuple(sorted(set(ca + cb)))
                prod = _xor_cubes(prod, [comb])
        exprs.append(prod)

    return _eval_lin(net.out_const, net.out_lin)


def _is_single_side_dag(net: BoolNet) -> bool:
    """Return True iff every node in `net.nodes` has internal node refs (j >= k) on at most ONE side."""
    k = net.k
    for nd in net.nodes:
        ha = any(j >= k for j in nd.lin_a)
        hb = any(j >= k for j in nd.lin_b)
        if ha and hb:
            return False
    return True


def _sub_nodes_of(net: BoolNet, root_ni: int) -> List[int]:
    """Sorted list of all node indices (0-based) reachable from `root_ni` (inclusive)."""
    k = net.k
    vis: set = set()

    def dfs(ni: int) -> None:
        if ni in vis:
            return
        vis.add(ni)
        nd = net.nodes[ni]
        for j in nd.lin_a + nd.lin_b:
            if j >= k:
                dfs(j - k)

    dfs(root_ni)
    return sorted(vis)


def _extract_subnet(net: BoolNet, root_ni: int) -> BoolNet:
    """Extract compact BoolNet computing node `root_ni` (keeping original input indexing 0..k-1)."""
    k = net.k
    sub = _sub_nodes_of(net, root_ni)
    nmap = {old_ni: new_ni for new_ni, old_ni in enumerate(sub)}
    new_nodes = []
    for old_ni in sub:
        nd = net.nodes[old_ni]
        la = tuple(j if j < k else (k + nmap[j - k]) for j in nd.lin_a)
        lb = tuple(j if j < k else (k + nmap[j - k]) for j in nd.lin_b)
        new_nodes.append(BoolNode(nd.const_a, la, nd.const_b, lb))
    return BoolNet(k=k, nodes=new_nodes, out_const=0, out_lin=(k + nmap[root_ni],))


def _apply_leaf_and_in(
    comp: KMCompiler,
    in_qs: Sequence[int],
    ca: int,
    la: Tuple[int, ...],
    cb: int,
    lb: Tuple[int, ...],
    tgt_q: int,
    phase_only: bool = False,
) -> None:
    """Apply 1-CCX (or 0-Tof CZ if phase_only) leaf AND of two primary-input affine forms."""
    sa, sb = set(la), set(lb)
    diff_a = sorted(sa - sb)
    diff_b = sorted(sb - sa)
    if diff_a and diff_b:
        pa_idx, pb_idx, order = diff_a[-1], diff_b[-1], "AB"
    elif diff_a:
        pa_idx, pb_idx, order = diff_a[-1], sorted(sb)[-1], "AB"
    elif diff_b:
        pb_idx, pa_idx, order = diff_b[-1], sorted(sa)[-1], "BA"
    else:
        # Identical sets: A & A = A (or 0 if ca != cb)!
        if ca == cb:
            if phase_only:
                if ca: comp.neg()
                for j in la: comp.z(in_qs[j])
            else:
                if ca: comp.x(tgt_q)
                for j in la: comp.cx(in_qs[j], tgt_q)
        return
    la_ord = tuple([j for j in la if j != pa_idx] + [pa_idx])
    lb_ord = tuple([j for j in lb if j != pb_idx] + [pb_idx])
    if order == "AB":
        qa, oa, fa = _prep_in_lin(comp, in_qs, (ca, la_ord))
        qb, ob, fb = _prep_in_lin(comp, in_qs, (cb, lb_ord))
        if phase_only:
            comp.cz(qa, qb)
        else:
            comp.ccx(qa, qb, tgt_q)
        _unprep_in_lin(comp, qb, ob, fb)
        _unprep_in_lin(comp, qa, oa, fa)
    else:
        qb, ob, fb = _prep_in_lin(comp, in_qs, (cb, lb_ord))
        qa, oa, fa = _prep_in_lin(comp, in_qs, (ca, la_ord))
        if phase_only:
            comp.cz(qa, qb)
        else:
            comp.ccx(qa, qb, tgt_q)
        _unprep_in_lin(comp, qa, oa, fa)
        _unprep_in_lin(comp, qb, ob, fb)


def _reduce_affine_cube(
    cube: Tuple[Tuple[int, Tuple[int, ...]], ...],
) -> Optional[Tuple[Tuple[int, Tuple[int, ...]], ...]]:
    """Reduce a product of affine literals `prod_i (cb_i ^ XOR_{j in lin_i} x_j)` via GF(2) RREF!
    Returns None if the system `L_i(x) == 1` is inconsistent (product is identically 0!).
    Otherwise returns an equivalent RREF cube where EVERY row has a unique pivot column appearing in NO other row!
    """
    if not cube:
        return ()
    # Each literal (cb, lin) == 1  <=>  XOR_{j in lin} x_j == (1 ^ cb)
    rows: List[Tuple[int, int]] = []  # (bitmask_of_vars, rhs_bit)
    for cb, lin in cube:
        mask = 0
        for j in lin:
            mask ^= (1 << j)
        rhs = (cb ^ 1) & 1
        rows.append((mask, rhs))

    # GF(2) RREF:
    rref: List[Tuple[int, int, int]] = []  # (piv_col, mask, rhs)
    for mask, rhs in rows:
        for p, pm, pr in rref:
            if (mask >> p) & 1:
                mask ^= pm
                rhs ^= pr
        if mask == 0:
            if rhs == 1:
                return None  # inconsistent -> identically 0!
            continue  # redundant equation 0 == 0
        # Pick highest set bit as pivot:
        p = mask.bit_length() - 1
        # Eliminate bit p from all existing rref rows!
        new_rref = []
        for ep, em, er in rref:
            if (em >> p) & 1:
                em ^= mask
                er ^= rhs
            new_rref.append((ep, em, er))
        new_rref.append((p, mask, rhs))
        rref = new_rref

    # Convert back to ((cb, lin_with_piv_last), ...):
    out: List[Tuple[int, Tuple[int, ...]]] = []
    for p, mask, rhs in rref:
        others = [j for j in range(mask.bit_length()) if j != p and ((mask >> j) & 1)]
        out.append(((rhs ^ 1) & 1, tuple(others + [p])))
    return tuple(out)


def _emit_esop_mcx(
    comp: KMCompiler,
    net: BoolNet,
    in_qs: Sequence[int],
    dst_q: int,
    clean_tmps: Sequence[int],
    dirty_pool: Sequence[int],
) -> None:
    cubes = bool_net_to_esop(net)
    all_q = list(dirty_pool) + [q for q in range(comp.num_qubits) if q not in dirty_pool]
    for raw_cube in cubes:
        cube = _reduce_affine_cube(raw_cube)
        if cube is None:
            continue
        if len(cube) == 0:
            comp.x(dst_q)
        elif len(cube) == 1:
            cb, lin = cube[0]
            if cb: comp.x(dst_q)
            for j in lin: comp.cx(in_qs[j], dst_q)
        else:
            pivs, ustack = _prep_multi_lits(comp, in_qs, cube)
            ex = set(pivs) | {dst_q} | set(clean_tmps)
            dpool = [q for q in all_q if q not in ex]
            _emit_mcx_clean_dirty(comp, pivs, dst_q, clean_tmps, dpool)
            _unprep_multi_lits(comp, ustack)


def _emit_esop_mcz(
    comp: KMCompiler,
    net: BoolNet,
    in_qs: Sequence[int],
    clean_tmps: Sequence[int],
    dirty_pool: Sequence[int],
) -> None:
    cubes = bool_net_to_esop(net)
    all_q = list(dirty_pool) + [q for q in range(comp.num_qubits) if q not in dirty_pool]
    for raw_cube in cubes:
        cube = _reduce_affine_cube(raw_cube)
        if cube is None:
            continue
        if len(cube) == 0:
            comp.neg()
        elif len(cube) == 1:
            cb, lin = cube[0]
            if cb: comp.neg()
            for j in lin: comp.z(in_qs[j])
        else:
            pivs, ustack = _prep_multi_lits(comp, in_qs, cube)
            ex = set(pivs) | set(clean_tmps)
            dpool = [q for q in all_q if q not in ex]
            _emit_mcz_clean_dirty(comp, pivs, clean_tmps, dpool)
            _unprep_multi_lits(comp, ustack)


def _pebble_phase_direct(
    comp: KMCompiler,
    net: BoolNet,
    in_qs: Sequence[int],
    tmp_qs: Sequence[int],
) -> None:
    """Apply exact phase (-1)^{net(in_qs)} when `len(internal_nodes) <= len(tmp_qs)` (1 CCX per internal node, 0 for leaves!)."""
    k = net.k
    if net.out_const:
        comp.neg()
    used_later = sorted({j - k for nd in net.nodes for j in nd.lin_a + nd.lin_b if j >= k})
    assert len(tmp_qs) >= len(used_later)
    node_wire = {k + ni: tmp_qs[idx] for idx, ni in enumerate(used_later)}
    used_set = set(used_later)
    out_set = set(net.out_lin)

    def get_wire(j: int) -> int:
        return in_qs[j] if j < k else node_wire[j]

    def _prep_lin(const_bit: int, lin: Tuple[int, ...]) -> Tuple[int, List[int], int]:
        piv = get_wire(lin[-1])
        others = [get_wire(j) for j in lin[:-1]]
        for oq in others: comp.cx(oq, piv)
        if const_bit: comp.x(piv)
        return piv, others, const_bit

    def _unprep_lin(piv: int, others: List[int], fc: int) -> None:
        if fc: comp.x(piv)
        for oq in reversed(others): comp.cx(oq, piv)

    def _apply_nd(nd: BoolNode, tgt_q: int, phase_only: bool) -> None:
        sa, sb = set(nd.lin_a), set(nd.lin_b)
        diff_a, diff_b = sorted(sa - sb), sorted(sb - sa)
        if diff_a and diff_b:
            pa_idx, pb_idx, order = diff_a[-1], diff_b[-1], "AB"
        elif diff_a:
            pa_idx, pb_idx, order = diff_a[-1], sorted(sb)[-1], "AB"
        else:
            pb_idx, pa_idx, order = diff_b[-1], sorted(sa)[-1], "BA"
        la_ord = tuple([j for j in nd.lin_a if j != pa_idx] + [pa_idx])
        lb_ord = tuple([j for j in nd.lin_b if j != pb_idx] + [pb_idx])
        if order == "AB":
            qa, oa, fa = _prep_lin(nd.const_a, la_ord)
            qb, ob, fb = _prep_lin(nd.const_b, lb_ord)
            if phase_only: comp.cz(qa, qb)
            else: comp.ccx(qa, qb, tgt_q)
            _unprep_lin(qb, ob, fb); _unprep_lin(qa, oa, fa)
        else:
            qb, ob, fb = _prep_lin(nd.const_b, lb_ord)
            qa, oa, fa = _prep_lin(nd.const_a, la_ord)
            if phase_only: comp.cz(qa, qb)
            else: comp.ccx(qa, qb, tgt_q)
            _unprep_lin(qa, oa, fa); _unprep_lin(qb, ob, fb)

    for i, nd in enumerate(net.nodes):
        if i in used_set:
            _apply_nd(nd, node_wire[k + i], phase_only=False)
        elif (k + i) in out_set:
            _apply_nd(nd, -1, phase_only=True)
    for j in net.out_lin:
        if j < k or (j - k) in used_set:
            comp.z(get_wire(j))
    for ni in reversed(used_later):
        m = comp.hmr(node_wire[k + ni])
        with comp.cond(m):
            _apply_nd(net.nodes[ni], -1, phase_only=True)


def _extract_multi_subnet(net: BoolNet, roots: Sequence[int], out_const: int, out_in_lin: Sequence[int]) -> BoolNet:
    """Extract compact BoolNet computing `out_const ^ XOR(out_in_lin) ^ XOR_{r in roots} v[r]`."""
    k = net.k
    vis: set = set()
    for r in roots:
        vis.update(_sub_nodes_of(net, r))
    sub = sorted(vis)
    nmap = {old_ni: new_ni for new_ni, old_ni in enumerate(sub)}
    new_nodes = []
    for old_ni in sub:
        nd = net.nodes[old_ni]
        la = tuple(j if j < k else (k + nmap[j - k]) for j in nd.lin_a)
        lb = tuple(j if j < k else (k + nmap[j - k]) for j in nd.lin_b)
        new_nodes.append(BoolNode(nd.const_a, la, nd.const_b, lb))
    out_lin = tuple(sorted(list(out_in_lin) + [k + nmap[r] for r in roots]))
    return BoolNet(k=k, nodes=new_nodes, out_const=out_const, out_lin=out_lin)


def _pebble_node_xor(
    comp: KMCompiler,
    net: BoolNet,
    ni: int,
    in_qs: Sequence[int],
    tgt_q: int,
    avail_clean: Sequence[int],
    dirty_pool: Sequence[int],
    tgt_is_zero: bool = False,
) -> None:
    """Recursively XOR node `ni` of single-side DAG `net` onto `tgt_q`, returning ALL `avail_clean` to |0>!
    When `tgt_is_zero=True`, `tgt_q` is guaranteed |0> on entry and is reused as an extra clean ping-pong
    wire while computing the child sum onto `w0 = avail_clean[0]` (eliminating 4x ESOP blowup on 2 wires!).
    """
    k = net.k
    nd = net.nodes[ni]
    # Split into primary-input side (ca, la_in) and child-bearing side (cb, lb_in, ch_nodes)
    ha = any(j >= k for j in nd.lin_a)
    if ha:
        ca, la_in = nd.const_b, nd.lin_b
        cb = nd.const_a
        lb_in = tuple(j for j in nd.lin_a if j < k)
        ch = [j - k for j in nd.lin_a if j >= k]
    else:
        ca, la_in = nd.const_a, nd.lin_a
        cb = nd.const_b
        lb_in = tuple(j for j in nd.lin_b if j < k)
        ch = [j - k for j in nd.lin_b if j >= k]

    if not ch:
        _apply_leaf_and_in(comp, in_qs, ca, la_in, cb, lb_in, tgt_q, phase_only=False)
        return

    if len(la_in) == 0:
        if ca == 0:
            return
        if cb:
            comp.x(tgt_q)
        for j in lb_in:
            comp.cx(in_qs[j], tgt_q)
        for idx_c, c in enumerate(ch):
            _pebble_node_xor(comp, net, c, in_qs, tgt_q, avail_clean, dirty_pool, tgt_is_zero=(tgt_is_zero and idx_c == 0 and cb == 0 and len(lb_in) == 0))
        return

    sub = _sub_nodes_of(net, ni)
    if len(sub) - 1 <= len(avail_clean):
        subnet = _extract_subnet(net, ni)
        emit_bool_net_xor(comp, subnet, in_qs, tgt_q, avail_clean)
        return
    subnet_ni = _extract_subnet(net, ni)
    sched_ni = _plan_dag_live_schedule(subnet_ni, len(avail_clean))
    if sched_ni is not None:
        _emit_dag_live_ops(comp, subnet_ni, in_qs, tgt_q, avail_clean, sched_ni, phase_only=False)
        return

    if len(avail_clean) >= 1:
        w0 = avail_clean[0]
        rest = list(avail_clean[1:])
        sub_clean = ([tgt_q] if tgt_is_zero else []) + rest
        # First try scheduling the ENTIRE combined child sum S_ni onto w0 using sub_clean (avoids duplicate subtrees!)
        s_net = _extract_multi_subnet(net, ch, cb, lb_in)
        s_sched = _plan_dag_live_schedule(s_net, len(sub_clean))
        if s_sched is not None:
            _emit_dag_live_ops(comp, s_net, in_qs, w0, sub_clean, s_sched, phase_only=False)
        else:
            # Sort children heaviest-first so the heaviest child runs while w0 is STILL |0> (recursive ping-pong!)
            ch_ord = sorted(ch, key=lambda c: len(_sub_nodes_of(net, c)), reverse=True)
            for idx_c, c in enumerate(ch_ord):
                _pebble_node_xor(comp, net, c, in_qs, w0, sub_clean, dirty_pool, tgt_is_zero=(idx_c == 0))
            if cb:
                comp.x(w0)
            for j in lb_in:
                comp.cx(in_qs[j], w0)
        # 2. CCX(L_a(in_qs), w0, tgt_q) (1 Tof!)
        qa, oa, fa = _prep_in_lin(comp, in_qs, (ca, la_in))
        comp.ccx(qa, w0, tgt_q)
        _unprep_in_lin(comp, qa, oa, fa)
        # 3. Erase w0 via HMR + 0.5x conditional phase (w0 itself is now clean!)
        m = comp.hmr(w0)
        ph_clean = [w0] + rest
        with comp.cond(m):
            ph_sched = _plan_dag_live_schedule(s_net, len(ph_clean))
            if ph_sched is not None:
                _emit_dag_live_ops(comp, s_net, in_qs, -1, ph_clean, ph_sched, phase_only=True)
            else:
                if cb:
                    comp.neg()
                for j in lb_in:
                    comp.z(in_qs[j])
                for c in sorted(ch, key=lambda cc: len(_sub_nodes_of(net, cc)), reverse=True):
                    _pebble_node_phase(comp, net, c, in_qs, ph_clean, dirty_pool)
        return

    # len(avail_clean) == 0 and ch non-empty: compare dirty toggle (if disjoint d0 exists) vs ESOP MCX!
    sub_in_idx = set(la_in) | set(lb_in)
    for sni in sub:
        snd = net.nodes[sni]
        for j in snd.lin_a + snd.lin_b:
            if j < k:
                sub_in_idx.add(j)
    sub_in_qs = {in_qs[j] for j in sub_in_idx} | {tgt_q}
    all_q = list(dirty_pool) + [q for q in range(comp.num_qubits) if q not in dirty_pool]
    cands_d = [q for q in all_q if q not in sub_in_qs]

    # Estimate ESOP vs toggle cost cleanly:
    subnet = _extract_subnet(net, ni)
    cubes = bool_net_to_esop(subnet)
    esop_est = sum((1.0 if len(c) == 2 else 4.0 * (len(c) - 2)) for c in cubes if len(c) >= 2)
    # Only use toggle when depth <= 2 (all children are leaves -> toggle = 2 + 2*len(ch), strictly exact & super cheap!)
    all_ch_leaves = all(not any(j >= k for j in net.nodes[c].lin_a + net.nodes[c].lin_b) for c in ch)
    tog_est = (2.0 + 2.0 * len(ch)) if all_ch_leaves else 1e9
    if cands_d and tog_est < esop_est:
        d0 = cands_d[0]
        def _xor_S_into_d0() -> None:
            if cb: comp.x(d0)
            for j in lb_in: comp.cx(in_qs[j], d0)
            for c in ch:
                _pebble_node_xor(comp, net, c, in_qs, d0, [], dirty_pool)
        qa, oa, fa = _prep_in_lin(comp, in_qs, (ca, la_in))
        comp.ccx(qa, d0, tgt_q)
        _unprep_in_lin(comp, qa, oa, fa)
        _xor_S_into_d0()
        qa, oa, fa = _prep_in_lin(comp, in_qs, (ca, la_in))
        comp.ccx(qa, d0, tgt_q)
        _unprep_in_lin(comp, qa, oa, fa)
        _xor_S_into_d0()
    else:
        _emit_esop_mcx(comp, subnet, in_qs, tgt_q, [], dirty_pool)


def _pebble_node_phase(
    comp: KMCompiler,
    net: BoolNet,
    ni: int,
    in_qs: Sequence[int],
    avail_clean: Sequence[int],
    dirty_pool: Sequence[int],
) -> None:
    """Recursively apply phase (-1)^{v[ni]} for single-side DAG `net`, returning ALL `avail_clean` to |0>!"""
    k = net.k
    nd = net.nodes[ni]
    ha = any(j >= k for j in nd.lin_a)
    if ha:
        ca, la_in = nd.const_b, nd.lin_b
        cb = nd.const_a
        lb_in = tuple(j for j in nd.lin_a if j < k)
        ch = [j - k for j in nd.lin_a if j >= k]
    else:
        ca, la_in = nd.const_a, nd.lin_a
        cb = nd.const_b
        lb_in = tuple(j for j in nd.lin_b if j < k)
        ch = [j - k for j in nd.lin_b if j >= k]

    if not ch:
        _apply_leaf_and_in(comp, in_qs, ca, la_in, cb, lb_in, -1, phase_only=True)
        return

    if len(la_in) == 0:
        if ca == 0:
            return
        if cb:
            comp.neg()
        for j in lb_in:
            comp.z(in_qs[j])
        for c in ch:
            _pebble_node_phase(comp, net, c, in_qs, avail_clean, dirty_pool)
        return

    sub = _sub_nodes_of(net, ni)
    if len(sub) - 1 <= len(avail_clean):
        subnet = _extract_subnet(net, ni)
        _pebble_phase_direct(comp, subnet, in_qs, avail_clean)
        return
    subnet_ni = _extract_subnet(net, ni)
    sched_ni = _plan_dag_live_schedule(subnet_ni, len(avail_clean))
    if sched_ni is not None:
        _emit_dag_live_ops(comp, subnet_ni, in_qs, -1, avail_clean, sched_ni, phase_only=True)
        return

    if len(avail_clean) >= 1:
        w0 = avail_clean[0]
        rest = list(avail_clean[1:])
        s_net = _extract_multi_subnet(net, ch, cb, lb_in)
        s_sched = _plan_dag_live_schedule(s_net, len(rest))
        if s_sched is not None:
            _emit_dag_live_ops(comp, s_net, in_qs, w0, rest, s_sched, phase_only=False)
        else:
            ch_ord = sorted(ch, key=lambda c: len(_sub_nodes_of(net, c)), reverse=True)
            for idx_c, c in enumerate(ch_ord):
                _pebble_node_xor(comp, net, c, in_qs, w0, rest, dirty_pool, tgt_is_zero=(idx_c == 0))
            if cb:
                comp.x(w0)
            for j in lb_in:
                comp.cx(in_qs[j], w0)
        qa, oa, fa = _prep_in_lin(comp, in_qs, (ca, la_in))
        comp.cz(qa, w0)
        _unprep_in_lin(comp, qa, oa, fa)
        m = comp.hmr(w0)
        ph_clean = [w0] + rest
        with comp.cond(m):
            ph_sched = _plan_dag_live_schedule(s_net, len(ph_clean))
            if ph_sched is not None:
                _emit_dag_live_ops(comp, s_net, in_qs, -1, ph_clean, ph_sched, phase_only=True)
            else:
                if cb:
                    comp.neg()
                for j in lb_in:
                    comp.z(in_qs[j])
                for c in sorted(ch, key=lambda cc: len(_sub_nodes_of(net, cc)), reverse=True):
                    _pebble_node_phase(comp, net, c, in_qs, ph_clean, dirty_pool)
        return

    subnet = _extract_subnet(net, ni)
    _emit_esop_mcz(comp, subnet, in_qs, [], dirty_pool)


def _plan_dag_live_schedule(net: BoolNet, max_wires: int) -> Optional[List[Tuple[str, int, int]]]:
    """Try to schedule all nodes of `net` using at most `max_wires` clean scratch wires,
    with strictly 0-Toffoli HMR+CZ erasures (children erased before parents!).
    Returns list of ops:
      ('L', ni, -1)  : leaf node ni -> write directly into dst_q (or CZ in phase mode)
      ('C', ni, slot): internal node ni -> compute onto clean_tmps[slot] (+ CX/Z if in out_lin)
      ('E', ni, slot): erase dead internal node ni on clean_tmps[slot] via 0-Tof HMR+CZ
    or None if the DAG requires more than `max_wires` simultaneous live wires.
    """
    k = net.k
    m = len(net.nodes)
    if m == 0:
        return []
    deps = [
        {j - k for j in (nd.lin_a + nd.lin_b) if j >= k}
        for nd in net.nodes
    ]
    children: List[set] = [set() for _ in range(m)]
    for i, ds in enumerate(deps):
        for p in ds:
            children[p].add(i)
    is_leaf = [len(children[i]) == 0 for i in range(m)]

    # Greedy topological scheduler preferring nodes that unlock immediate erasures & stay within active component!
    done = [False] * m
    live: Dict[int, int] = {}       # ni -> slot
    free_slots = list(range(max_wires))
    ops: List[Tuple[str, int, int]] = []

    def try_erases() -> None:
        changed = True
        while changed:
            changed = False
            for p in list(live.keys()):
                # p can be erased iff ALL its children are done AND NONE of its children are currently live!
                if all(done[c] and (c not in live) for c in children[p]):
                    slot = live.pop(p)
                    free_slots.append(slot)
                    free_slots.sort()
                    ops.append(("E", p, slot))
                    changed = True

    out_set = set(net.out_lin)
    for _ in range(m):
        ready = [i for i in range(m) if not done[i] and all(done[p] for p in deps[i])]
        assert ready
        # Wait: ensure every parent of ready node is STILL live (guaranteed by try_erases condition!)
        # Score candidates:
        #   1. Leaves first (cost 0 wires, may immediately trigger erasures!)
        #   2. Nodes that finish the last pending child of some currently-live node (frees wires!)
        #   3. Nodes with more already-live deps (stays inside current component!)
        #   4. Smaller subtree / index tie-break
        def score(ni: int):
            leaf_rank = 0 if is_leaf[ni] else 1
            # How many live parents would have all their children done if we run ni?
            unblocks = sum(
                1 for p in deps[ni]
                if p in live and all((c == ni or done[c]) for c in children[p])
            )
            return (leaf_rank, -unblocks, -len(deps[ni]), len(children[ni]), ni)

        pick = min(ready, key=score)
        done[pick] = True
        if is_leaf[pick]:
            if (k + pick) in out_set:
                ops.append(("L", pick, -1))
        else:
            if not free_slots:
                return None
            slot = free_slots.pop(0)
            live[pick] = slot
            ops.append(("C", pick, slot))
        try_erases()

    if live:
        return None
    return ops


def _emit_dag_live_ops(
    comp: KMCompiler,
    net: BoolNet,
    in_qs: Sequence[int],
    dst_q: int,
    clean_tmps: Sequence[int],
    ops: List[Tuple[str, int, int]],
    phase_only: bool = False,
) -> None:
    """Execute a verified schedule from `_plan_dag_live_schedule` (1.0 Tof/node fwd, 0.0 Tof erasures!)."""
    k = net.k
    out_set = set(net.out_lin)
    node_wire: Dict[int, int] = {}

    def get_wire(j: int) -> int:
        return in_qs[j] if j < k else node_wire[j]

    def _prep_lin(const_bit: int, lin: Tuple[int, ...]) -> Tuple[int, List[int], int]:
        piv = get_wire(lin[-1])
        others = [get_wire(j) for j in lin[:-1]]
        for oq in others:
            comp.cx(oq, piv)
        if const_bit:
            comp.x(piv)
        return piv, others, const_bit

    def _unprep_lin(piv: int, others: List[int], fc: int) -> None:
        if fc:
            comp.x(piv)
        for oq in reversed(others):
            comp.cx(oq, piv)

    def _apply_nd(nd: BoolNode, tgt_q: int, ph: bool) -> None:
        sa, sb = set(nd.lin_a), set(nd.lin_b)
        if not sa:
            if nd.const_a == 0:
                return
            if ph:
                if nd.const_b: comp.neg()
                for j in nd.lin_b: comp.z(get_wire(j))
            else:
                if nd.const_b: comp.x(tgt_q)
                for j in nd.lin_b: comp.cx(get_wire(j), tgt_q)
            return
        if not sb:
            if nd.const_b == 0:
                return
            if ph:
                if nd.const_a: comp.neg()
                for j in nd.lin_a: comp.z(get_wire(j))
            else:
                if nd.const_a: comp.x(tgt_q)
                for j in nd.lin_a: comp.cx(get_wire(j), tgt_q)
            return
        diff_a, diff_b = sorted(sa - sb), sorted(sb - sa)
        if diff_a and diff_b:
            pa_idx, pb_idx, order = diff_a[-1], diff_b[-1], "AB"
        elif diff_a:
            pa_idx, pb_idx, order = diff_a[-1], sorted(sb)[-1], "AB"
        elif diff_b:
            pb_idx, pa_idx, order = diff_b[-1], sorted(sa)[-1], "BA"
        else:
            if nd.const_a == nd.const_b:
                if ph:
                    if nd.const_a: comp.neg()
                    for j in nd.lin_a: comp.z(get_wire(j))
                else:
                    if nd.const_a: comp.x(tgt_q)
                    for j in nd.lin_a: comp.cx(get_wire(j), tgt_q)
            return
        la_ord = tuple([j for j in nd.lin_a if j != pa_idx] + [pa_idx])
        lb_ord = tuple([j for j in nd.lin_b if j != pb_idx] + [pb_idx])
        if order == "AB":
            qa, oa, fa = _prep_lin(nd.const_a, la_ord)
            qb, ob, fb = _prep_lin(nd.const_b, lb_ord)
            if ph: comp.cz(qa, qb)
            else: comp.ccx(qa, qb, tgt_q)
            _unprep_lin(qb, ob, fb); _unprep_lin(qa, oa, fa)
        else:
            qb, ob, fb = _prep_lin(nd.const_b, lb_ord)
            qa, oa, fa = _prep_lin(nd.const_a, la_ord)
            if ph: comp.cz(qa, qb)
            else: comp.ccx(qa, qb, tgt_q)
            _unprep_lin(qa, oa, fa); _unprep_lin(qb, ob, fb)

    for kind, ni, slot in ops:
        nd = net.nodes[ni]
        if kind == "L":
            _apply_nd(nd, -1 if phase_only else dst_q, ph=phase_only)
        elif kind == "C":
            w = clean_tmps[slot]
            _apply_nd(nd, w, ph=False)
            node_wire[k + ni] = w
            if (k + ni) in out_set:
                if phase_only: comp.z(w)
                else: comp.cx(w, dst_q)
        elif kind == "E":
            w = node_wire.pop(k + ni)
            m = comp.hmr(w)
            with comp.cond(m):
                _apply_nd(nd, -1, ph=True)
        else:
            raise ValueError(kind)

    if phase_only:
        if net.out_const:
            comp.neg()
        for j in net.out_lin:
            if j < k:
                comp.z(in_qs[j])
    else:
        if net.out_const:
            comp.x(dst_q)
        for j in net.out_lin:
            if j < k:
                comp.cx(in_qs[j], dst_q)


def emit_bool_net_phase_low_anc(
    comp: KMCompiler,
    net: BoolNet,
    in_qs: Sequence[int],
    clean_tmps: Sequence[int],
    dirty_pool: Sequence[int] = (),
) -> None:
    """Apply exact phase (-1)^{net(in_qs)} using eager liveness DAG scheduling or recursive tree pebbling."""
    k = net.k
    used_later = {j - k for nd in net.nodes for j in nd.lin_a + nd.lin_b if j >= k}
    if len(used_later) <= len(clean_tmps):
        _pebble_phase_direct(comp, net, in_qs, clean_tmps)
        return
    sched = _plan_dag_live_schedule(net, len(clean_tmps))
    if sched is not None:
        _emit_dag_live_ops(comp, net, in_qs, -1, clean_tmps, sched, phase_only=True)
        return
    if _is_single_side_dag(net):
        if net.out_const:
            comp.neg()
        for j in net.out_lin:
            if j < k:
                comp.z(in_qs[j])
            else:
                _pebble_node_phase(comp, net, j - k, in_qs, clean_tmps, dirty_pool)
        return
    _emit_esop_mcz(comp, net, in_qs, clean_tmps, dirty_pool)


def emit_bool_net_low_anc(
    comp: KMCompiler,
    net: BoolNet,
    in_qs: Sequence[int],
    dst_q: int,
    clean_tmps: Sequence[int],
    dirty_pool: Sequence[int] = (),
    dst_is_zero: bool = False,
) -> None:
    """Universal low-ancilla reversible emitter for ANY BoolNet:
    - First tries exact 0-Toffoli-erasure eager liveness DAG schedule (1.0 Tof/AND!).
    - Else if single-side DAG: uses recursive ping-pong tree pebbling (with eager liveness on sub-DAGs!).
    - Otherwise: converts to exact Affine-ESOP and emits via `_emit_mcx_clean_dirty`.
    """
    k = net.k
    used_later = {j - k for nd in net.nodes for j in nd.lin_a + nd.lin_b if j >= k}
    if len(used_later) <= len(clean_tmps):
        emit_bool_net_xor(comp, net, in_qs, dst_q, clean_tmps)
        return
    sched = _plan_dag_live_schedule(net, len(clean_tmps))
    if sched is not None:
        _emit_dag_live_ops(comp, net, in_qs, dst_q, clean_tmps, sched, phase_only=False)
        return
    if _is_single_side_dag(net):
        node_outs = sorted([j - k for j in net.out_lin if j >= k], key=lambda ni: len(_sub_nodes_of(net, ni)), reverse=True)
        in_outs = [j for j in net.out_lin if j < k]
        for idx_n, ni in enumerate(node_outs):
            _pebble_node_xor(comp, net, ni, in_qs, dst_q, clean_tmps, dirty_pool, tgt_is_zero=(dst_is_zero and idx_n == 0))
        if net.out_const:
            comp.x(dst_q)
        for j in in_outs:
            comp.cx(in_qs[j], dst_q)
        return
    _emit_esop_mcx(comp, net, in_qs, dst_q, clean_tmps, dirty_pool)


def emit_bool_net_erase_low_anc(
    comp: KMCompiler,
    net: BoolNet,
    in_qs: Sequence[int],
    dst_q: int,
    clean_tmps: Sequence[int],
    dirty_pool: Sequence[int] = (),
) -> None:
    """Erase `dst_q` known to hold `net(in_qs)` via HMR + recursive tree-pebbled phase (0.5x Tof!)."""
    m = comp.hmr(dst_q)
    # After HMR(dst_q), dst_q ITSELF is clean |0> and joins clean_tmps inside cond(m)!
    ctmps = [dst_q] + list(clean_tmps)
    with comp.cond(m):
        emit_bool_net_phase_low_anc(comp, net, in_qs, ctmps, dirty_pool)


def emit_gated_clf_pebble_xor(
    comp: KMCompiler,
    net: BoolNet,
    in_qs: Sequence[int],
    gate_qs: Sequence[int],
    dst_q: int,
    clean_tmps: Sequence[int],
    dirty_pool: Sequence[int] = (),
    dst_is_zero: bool = False,
) -> None:
    """Compute `dst_q ^= AND(gate_qs) & net(in_qs)` (for len(gate_qs) == 3, e.g. s3 == 7) using direct DAG evaluation!
    - len(clean_tmps) >= 3: t0=g0&g1, t1=t0&g2, t2=net (on rest), CCX(t1, t2, dst), HMR-erase t2, t1, t0!
    - len(clean_tmps) == 1 and dst_is_zero: compute net onto t0 using [dst_q] as clean scratch (leaves dst_q=|0>!),
      then 4-ctrl MCX([g0, g1, g2, t0], dst_q), then HMR-erase t0 using [t0]! (~35 Tof instead of 165 Tof!)
    """
    assert len(gate_qs) == 3
    g0, g1, g2 = gate_qs
    all_q = list(dirty_pool) + [q for q in range(comp.num_qubits) if q not in dirty_pool]

    if len(clean_tmps) >= 3:
        t0, t1, t2 = clean_tmps[0], clean_tmps[1], clean_tmps[2]
        rest = list(clean_tmps[3:])
        comp.ccx(g0, g1, t0)
        comp.ccx(t0, g2, t1)
        emit_bool_net_low_anc(comp, net, in_qs, t2, rest, dirty_pool, dst_is_zero=True)
        comp.ccx(t1, t2, dst_q)
        emit_bool_net_erase_low_anc(comp, net, in_qs, t2, rest, dirty_pool)
        m1 = comp.hmr(t1)
        with comp.cond(m1):
            comp.cz(t0, g2)
        m0 = comp.hmr(t0)
        with comp.cond(m0):
            comp.cz(g0, g1)
        return

    if len(clean_tmps) >= 2:
        t0, t1 = clean_tmps[0], clean_tmps[1]
        scr_net = ([dst_q] if dst_is_zero else []) + [t1]
        emit_bool_net_low_anc(comp, net, in_qs, t0, scr_net, dirty_pool, dst_is_zero=True)
        comp.ccx(g0, g1, t1)
        ex = {t0, t1, g2, dst_q}
        dpool = [q for q in all_q if q not in ex]
        _emit_mcx_clean_dirty(comp, [t1, g2, t0], dst_q, [], dpool)
        m1 = comp.hmr(t1)
        with comp.cond(m1):
            comp.cz(g0, g1)
        emit_bool_net_erase_low_anc(comp, net, in_qs, t0, [t1], dirty_pool)
        return

    if len(clean_tmps) == 1:
        t0 = clean_tmps[0]
        scr_net = [dst_q] if dst_is_zero else []
        emit_bool_net_low_anc(comp, net, in_qs, t0, scr_net, dirty_pool, dst_is_zero=True)
        ex = {g0, g1, g2, t0, dst_q}
        dpool = [q for q in all_q if q not in ex]
        _emit_mcx_clean_dirty(comp, [g0, g1, g2, t0], dst_q, [], dpool)
        emit_bool_net_erase_low_anc(comp, net, in_qs, t0, [], dirty_pool)
        return

    raise RuntimeError("emit_gated_clf_pebble_xor requires at least 1 clean tmp wire")


def emit_gated_clf_pebble_erase_hmr(
    comp: KMCompiler,
    net: BoolNet,
    in_qs: Sequence[int],
    gate_qs: Sequence[int],
    dst_q: int,
    clean_tmps: Sequence[int],
    dirty_pool: Sequence[int] = (),
) -> None:
    """Erase `dst_q` known to hold `AND(gate_qs) & net(in_qs)` via HMR + 0.5x pebbled DAG phase!"""
    assert len(gate_qs) == 3
    g0, g1, g2 = gate_qs
    all_q = list(dirty_pool) + [q for q in range(comp.num_qubits) if q not in dirty_pool]
    m = comp.hmr(dst_q)
    ctmps = [dst_q] + list(clean_tmps)  # now len(ctmps) >= 1!
    with comp.cond(m):
        if len(ctmps) >= 3:
            t0, t1, t2 = ctmps[0], ctmps[1], ctmps[2]
            rest = ctmps[3:]
            comp.ccx(g0, g1, t0)
            comp.ccx(t0, g2, t1)
            emit_bool_net_low_anc(comp, net, in_qs, t2, rest, dirty_pool)
            comp.cz(t1, t2)
            emit_bool_net_erase_low_anc(comp, net, in_qs, t2, rest, dirty_pool)
            m1 = comp.hmr(t1)
            with comp.cond(m1):
                comp.cz(t0, g2)
            m0 = comp.hmr(t0)
            with comp.cond(m0):
                comp.cz(g0, g1)
        elif len(ctmps) == 2:
            t0, t1 = ctmps[0], ctmps[1]
            emit_bool_net_low_anc(comp, net, in_qs, t0, [t1], dirty_pool)
            comp.ccx(g0, g1, t1)
            comp.ccz(t1, g2, t0)
            m1 = comp.hmr(t1)
            with comp.cond(m1):
                comp.cz(g0, g1)
            emit_bool_net_erase_low_anc(comp, net, in_qs, t0, [t1], dirty_pool)
        else:
            t0 = ctmps[0]
            emit_bool_net_low_anc(comp, net, in_qs, t0, [], dirty_pool)
            ex = {g0, g1, g2, t0}
            dpool = [q for q in all_q if q not in ex]
            _emit_mcz_clean_dirty(comp, [g0, g1, g2, t0], [], dpool)
            emit_bool_net_erase_low_anc(comp, net, in_qs, t0, [], dirty_pool)
