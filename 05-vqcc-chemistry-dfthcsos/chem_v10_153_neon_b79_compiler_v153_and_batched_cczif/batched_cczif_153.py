# SPDX-License-Identifier: Apache-2.0
"""V10-TITAN #153 Batched k-Qubit Shared-Factor CCZ_IF Engine & ns-General Gate Emitter.

Integrates `#152`'s verified Batched `k`-Qubit Shared-Factor `CCZ_IF` Merging (`1 - 2^{-k}`)
directly into terminal HMR phase erasure (`combo_hmr_batched_cczif`):
  - Whenever `k >= 2` stuck terminal wires share a common quadratic factor `U1 & U2` over
    still-live wires (with per-wire linear factors `L_1, ..., L_k` over still-live wires),
    all `k` wires are HMR-measured (`b_1..b_k`), a single classical OR bit `b_any = OR(b_i)`
    is computed at 0 CCX (`BIT_STORE0`/`BIT_STORE1`), `q_tmp = XOR_{i: b_i=1} L_i` is built
    at 0 CCX via `PUSH_CONDITION if b_i`, ONE `CCZ(U1, U2, q_tmp)` is applied if `b_any`,
    and `q_tmp` is cleared back to `|0>`!
  - Exact expected Toffoli cost = `1 - 2^{-k}` (`0.500` for k=1, `0.750` for k=2, `0.875` for k=3,
    `0.9375` for k=4) — STRICTLY BEATING both unbatched `0.5 * k` AND a `1.000`-CCX quadratic bridge!
"""
from __future__ import annotations

import itertools
import numpy as np

from guard153 import setup_apache_paths

setup_apache_paths()
import compile_table as d
from native import ONE, dot, each, ix

# -----------------------------------------------------------------------------
# Generalized ns-aware gate emitter (`ns = 10` for A<=1024, `ns = 11` for A>1024)
# -----------------------------------------------------------------------------

def linear_153(U: int, t: int) -> list[tuple]:
    assert not ((U >> t) & 1), f"linear_153 target q{t} appears in control mask {U:#x}"
    return [("X", t) if q == 128 else ("CX", q, t) for q in each(U)]


def broadcast_153(U: int, out_word_mask: int, ns: int = 11) -> list[tuple]:
    return [op for t in each(out_word_mask << ns) for op in linear_153(U, t)]


class Emit153:
    """Clean-room gate emitter supporting arbitrary `ns in {10, 11}`, `j`, and Batched `CCZ_IF`."""

    def __init__(self, ns: int = 11, j: int = 5):
        self.ns = ns
        self.j = j
        self.public = ns + 7 * j
        self.ops: list[tuple] = []
        self.nb = 0
        self.free: set[int] = set(range(self.public, 128))
        self.stats: dict[str, int] = {}

    def alloc(self) -> int:
        q = min(self.free)
        self.free.remove(q)
        return q

    def lin(self, U: int, out_word_mask: int) -> None:
        self.ops.extend(broadcast_153(U, out_word_mask, self.ns))

    def gate(self, U: int, V: int, targets: int, category: str) -> None:
        assert not ((U | V) & targets) and targets
        u = U & (ONE - 1)
        v = V & (ONE - 1)
        if not u or not v or u == v:
            w = V if U == ONE else (U if (V == ONE or U == V) else 0)
            for t in each(targets):
                self.ops.extend(linear_153(w, t))
            return
        if not (u & ~v):
            U, V, u, v = V, U, v, u
        a, b, t = ix(u & ~v), ix(v), ix(targets)
        pre = [("CX", t, i) for i in each(targets ^ (1 << t))]
        pre += linear_153(U ^ (1 << a), a) + linear_153(V ^ (1 << b), b)
        self.ops.extend(pre)
        self.ops.append(("CCX", a, b, t))
        self.ops.extend(reversed(pre))
        self.stats[category] = self.stats.get(category, 0) + 1

    def measure(self, q: int, terms: list[tuple]) -> None:
        assert q >= self.public and q not in self.free
        self.free.add(q)
        self.ops.append(("HMR", q, self.nb))
        for t in terms:
            assert q not in t
            self.ops.append((("NEG", "Z", "CZ", "CCZ")[len(t)], *t, self.nb))
        self.nb += 1

    def undo(self, q: int, U: int, V: int) -> None:
        terms: set[tuple] = set()
        for a in each(U):
            for b in each(V):
                t = tuple(sorted({a, b} - {128}))
                terms ^= {t}
        self.measure(q, sorted(terms))

    def scratch(self, U: int, V: int, category: str) -> int:
        t = self.alloc()
        self.gate(U, V, 1 << t, category)
        return t


# -----------------------------------------------------------------------------
# 2-Wire Linear Conjugation Synthesis (for Batched CCZ(U1, U2, q_tmp) if b_any!)
# -----------------------------------------------------------------------------

def synthesize_2wire_linear(U1: int, U2: int) -> tuple[list[tuple], tuple[int, int]] | None:
    """Synthesize minimal CX/X ops on live wires putting U1 onto q0 and U2 onto q1 (q0 != q1).

    Never touches any qubit outside `supp(U1) | supp(U2)` (so `q_tmp` is strictly untouched!).
    """
    c1 = bool(U1 & ONE)
    c2 = bool(U2 & ONE)
    l1 = U1 & (ONE - 1)
    l2 = U2 & (ONE - 1)
    if l1 == 0 or l2 == 0 or l1 == l2:
        return None
    diff1 = l1 & ~l2
    diff2 = l2 & ~l1
    if diff1:
        q0 = ix(diff1)
        q1 = ix(l2)
    elif diff2:
        q0 = ix(l1)
        q1 = ix(diff2)
    else:
        return None
    assert q0 != q1
    ops: list[tuple] = []
    # Note: either (l1 >> q1)&1 == 0 or (l2 >> q0)&1 == 0 (never both 1!), so 2x2 is triangular!
    if (l1 >> q1) & 1:
        ops.append(("CX", q1, q0))
    if (l2 >> q0) & 1:
        ops.append(("CX", q0, q1))
    for u in each(l1 & ~((1 << q0) | (1 << q1))):
        ops.append(("CX", u, q0))
    for u in each(l2 & ~((1 << q0) | (1 << q1))):
        ops.append(("CX", u, q1))
    if c1:
        ops.append(("X", q0))
    if c2:
        ops.append(("X", q1))

    # Exact symbolic sanity check
    supp = sorted({q for q in each(l1 | l2)})
    expr = {q: 1 << q for q in supp}
    cbit = {q: 0 for q in supp}
    for op in ops:
        if op[0] == "CX":
            expr[op[2]] ^= expr[op[1]]
            cbit[op[2]] ^= cbit[op[1]]
        else:
            cbit[op[1]] ^= 1
    assert expr[q0] == l1 and bool(cbit[q0]) == c1
    assert expr[q1] == l2 and bool(cbit[q1]) == c2
    return ops, (q0, q1)


# -----------------------------------------------------------------------------
# Batched Shared-Factor CCZ_IF Terminal Solver (`combo_hmr_batched_cczif`)
# -----------------------------------------------------------------------------

def _run_zero_ccx_closure(
    live: dict[int, int],
    q: dict[int, int],
    pending: list[int],
    S: dict[int, tuple[int, int]],
    terms: list[tuple],
    max_rank: int,
    shift: int,
) -> tuple[list[tuple], list[tuple]]:
    """Greedily drain ALL 0-CCX quadratic steps from `pending` into `live` (in-place)."""
    mask_terms = (1 << shift) - 1
    cx_ev: list[tuple] = []
    hmr_ev: list[tuple] = []
    while pending:
        R = S.copy()
        hit_w = None
        hit_tag = None
        for w_i in pending:
            res = d._add(R, q[w_i], 1 << (shift + w_i))
            if res is not None:
                hit_w = w_i
                hit_tag = res
                break
        if hit_w is None:
            break
        cx_mask = (hit_tag >> shift) ^ (1 << hit_w)
        for j in each(cx_mask):
            q[hit_w] ^= q[j]
            cx_ev.append(("C", j, hit_w))
        live[hit_w] = q[hit_w]
        pending.remove(hit_w)
        repair_mask = hit_tag & mask_terms
        hmr_ev.append(("M", hit_w, [terms[idx] for idx in each(repair_mask)]))
        d._extend_quad_basis(S, terms, live, hit_w, max_rank)
    return cx_ev, hmr_ev


def _can_finish_zero_ccx(
    live_in: dict[int, int],
    q_in: dict[int, int],
    pending_in: list[int],
    S_in: dict[int, tuple[int, int]],
    terms_in: list[tuple],
    max_rank: int,
    shift: int,
) -> tuple[list[tuple], list[tuple]] | None:
    """Test whether remaining `pending_in` completely drains at 0 CCX."""
    if not pending_in:
        return [], []
    live = live_in.copy()
    q = q_in.copy()
    pending = list(pending_in)
    S = S_in.copy()
    terms = list(terms_in)
    cx_ev, hmr_ev = _run_zero_ccx_closure(live, q, pending, S, terms, max_rank, shift)
    if not pending:
        return cx_ev, hmr_ev
    return None


def _collect_shared_pair_batch(
    live: dict[int, int],
    q: dict[int, int],
    pending: list[int],
    S: dict[int, tuple[int, int]],
    terms: list[tuple],
    U1_mask: int,
    U2_mask: int,
    vp: int,
    shift: int,
    max_k: int = 6,
) -> list[tuple[int, list[tuple], list[tuple], int]]:
    """Find up to `max_k` independent wires in `pending` erasable using ONE shared quadratic
    factor `vp = dot(U1_mask, live) & dot(U2_mask, live)` multiplied by `L_i` over `live`!

    Returns list of `(hit_w, cx_ops_for_w, quad_terms, L_mask_over_live)` (strictly using ONLY
    wires in `live` so ALL `k` wires can be measured together and repaired with ONE batched CCZ!).
    """
    mask_terms = (1 << shift) - 1
    live_nc = [qw for qw in live if qw != 128]
    c_shift = shift + 256  # bits [c_shift + idx] record which live_nc[idx] enters L_i!
    p_mask = (1 << 256) - 1

    R_aug = S.copy()
    for idx, qw in enumerate(live_nc):
        cub = vp & live[qw]
        if cub:
            d._add(R_aug, cub, 1 << (c_shift + idx))

    q_tmp = q.copy()
    pend_rem = list(pending)
    picked = []
    while pend_rem and len(picked) < max_k:
        R_cur = R_aug.copy()
        hit_w = None
        hit_res = None
        for w_i in pend_rem:
            res = d._add(R_cur, q_tmp[w_i], 1 << (shift + w_i))
            if res is not None:
                hit_w = w_i
                hit_res = res
                break
        if hit_w is None:
            break
        p_bits = (hit_res >> shift) & p_mask
        cx_ops = []
        for j in each(p_bits ^ (1 << hit_w)):
            q_tmp[hit_w] ^= q_tmp[j]
            cx_ops.append(("C", j, hit_w))
        quad_terms = [terms[idx] for idx in each(hit_res & mask_terms)]
        cub_bits = hit_res >> c_shift
        L_mask = 0
        for idx in each(cub_bits):
            L_mask |= 1 << live_nc[idx]
        if L_mask == 0:
            # Pure quadratic (shouldn't happen after 0-CCX drain, but handle cleanly!)
            break
        pend_rem.remove(hit_w)
        picked.append((hit_w, cx_ops, quad_terms, L_mask))
    return picked


def combo_hmr_batched_cczif(
    base_state: dict[int, int],
    full_state: dict[int, int],
    max_rank: int,
    max_cost: float = 4.0,
    max_pair_tries: int = 2400,
    seed: int = 153,
    enable_batching: bool = True,
) -> tuple[list[tuple], float] | None:
    """Exact terminal HMR phase erasure with `#152` Batched `k`-Qubit Shared-Factor `CCZ_IF`!

    Returns `(events, extra_expected_toffoli_cost)` or `None` if unsolvable within `max_cost`.
    Guarantees:
      - `0.0` cost when 0-CCX quadratic schedule exists (zero overhead!)
      - `0.500` cost if 1 cubic unlocks 0-CCX finish
      - `1 - 2^{-k} in {0.750, 0.875, 0.9375}` if `k >= 2` wires sharing `(U1, U2)` unlock 0-CCX finish
        (STRICTLY beating both `0.5*k` unbatched CCZ_IF AND `1.000` quadratic bridge!)
    """
    live = base_state.copy()
    q = full_state.copy()
    pending = [w for w in q if w not in base_state]
    if not pending:
        return [], 0.0

    S: dict[int, tuple[int, int]] = {}
    terms: list[tuple] = []
    for w_i in live:
        d._extend_quad_basis(S, terms, live, w_i, max_rank)

    shift = max(8192, max_rank + 128)
    cx_events, hmr_events = _run_zero_ccx_closure(live, q, pending, S, terms, max_rank, shift)
    if not pending:
        return cx_events + hmr_events[::-1], 0.0
    if max_cost < 0.5:
        return None

    rng = np.random.default_rng(seed)
    cost_used = 0.0

    while pending:
        if cost_used + 0.5 > max_cost + 1e-9:
            return None

        live_nc = [qw for qw in live if qw != 128]
        if len(live_nc) < 3:
            return None

        # Build candidate shared quadratic pairs (U1, U2, val) over live_nc
        cand_pairs: list[tuple[int, int, int]] = []
        raw_pairs = list(itertools.combinations(live_nc, 2))
        if len(raw_pairs) > max_pair_tries // 2:
            sel_idx = rng.choice(len(raw_pairs), size=max_pair_tries // 2, replace=False)
            raw_pairs = [raw_pairs[int(i)] for i in sel_idx]
        for u, v in raw_pairs:
            cand_pairs.append((1 << u, 1 << v, live[u] & live[v]))

        # Also add random sparse linear pairs (U1, U2) for conjugated shared factors!
        nl = len(live_nc)
        l_vals = [live[qw] for qw in live_nc]
        l_bits = [1 << qw for qw in live_nc]
        n_rand = max(32, max_pair_tries - len(cand_pairs))
        for _ in range(n_rand):
            k1 = int(rng.integers(1, min(5, nl) + 1))
            k2 = int(rng.integers(1, min(5, nl) + 1))
            idx1 = rng.choice(nl, size=k1, replace=False)
            idx2 = rng.choice(nl, size=k2, replace=False)
            u1, v1, u2, v2 = 0, 0, 0, 0
            for i in idx1:
                u1 ^= l_bits[int(i)]
                v1 ^= l_vals[int(i)]
            for i in idx2:
                u2 ^= l_bits[int(i)]
                v2 ^= l_vals[int(i)]
            if u1 and u2 and u1 != u2:
                cand_pairs.append((u1, u2, v1 & v2))

        best_finish = None  # (total_step_cost, picked_list, U1, U2, fin_cx, fin_hmr)
        best_progress = None  # (score_key, picked_list, U1, U2, next_state)
        max_k_try = 5 if enable_batching else 1

        for U1_m, U2_m, vp in cand_pairs:
            if vp == 0:
                continue
            picked = _collect_shared_pair_batch(
                live, q, pending, S, terms, U1_m, U2_m, vp, shift, max_k=max_k_try
            )
            if not picked:
                continue
            if synthesize_2wire_linear(U1_m, U2_m) is None:
                continue

            # Test prefixes k_use = 1 .. len(picked)!
            # Always test k_use = 1 (0.500 CCX) and k_use = len(picked) (1 - 2^{-k} CCX), plus intermediate!
            k_cands = list(range(1, len(picked) + 1))
            for k_use in k_cands:
                step_cost = 1.0 - (2.0 ** (-k_use))
                if best_finish is not None and step_cost >= best_finish[0] - 1e-9:
                    continue
                if cost_used + step_cost > max_cost + 1e-9:
                    continue

                # Simulate adding picked[:k_use] to live & running 0-CCX closure!
                sub_p = picked[:k_use]
                live2 = live.copy()
                q2 = q.copy()
                pend2 = list(pending)
                S2 = S.copy()
                terms2 = list(terms)
                for hw, cx_ops, _, _ in sub_p:
                    for _, src, dst in cx_ops:
                        q2[dst] ^= q2[src]
                    live2[hw] = q2[hw]
                    pend2.remove(hw)
                for hw, _, _, _ in sub_p:
                    d._extend_quad_basis(S2, terms2, live2, hw, max_rank)

                fin = _can_finish_zero_ccx(live2, q2, pend2, S2, terms2, max_rank, shift)
                if fin is not None:
                    best_finish = (step_cost, sub_p, U1_m, U2_m, fin[0], fin[1])
                    if k_use == 1:
                        break  # 0.500 is the global minimum possible!
                else:
                    # Measure remaining pending count after 0-CCX drain to pick best multi-step advance
                    cx_d, hmr_d = _run_zero_ccx_closure(live2, q2, pend2, S2, terms2, max_rank, shift)
                    rem_n = len(pend2)
                    # Prefer fewest remaining pending, then lowest step_cost
                    skey = (rem_n, step_cost, -len(S2))
                    if best_progress is None or skey < best_progress[0]:
                        best_progress = (skey, step_cost, sub_p, U1_m, U2_m, live2, q2, pend2, S2, terms2, cx_d, hmr_d)
            if best_finish is not None and best_finish[0] <= 0.5 + 1e-9:
                break

        if best_finish is not None:
            step_cost, sub_p, U1_m, U2_m, fin_cx, fin_hmr = best_finish
            for hw, cx_ops, _, _ in sub_p:
                cx_events.extend(cx_ops)
            batch_items = [(hw, q_t, L_m) for hw, _, q_t, L_m in sub_p]
            hmr_events.append(("M_BATCH", batch_items, (U1_m, U2_m)))
            cx_events.extend(fin_cx)
            hmr_events.extend(fin_hmr)
            cost_used += step_cost
            return cx_events + hmr_events[::-1], cost_used

        if best_progress is None:
            return None

        _, step_cost, sub_p, U1_m, U2_m, live2, q2, pend2, S2, terms2, cx_d, hmr_d = best_progress
        for hw, cx_ops, _, _ in sub_p:
            cx_events.extend(cx_ops)
        batch_items = [(hw, q_t, L_m) for hw, _, q_t, L_m in sub_p]
        hmr_events.append(("M_BATCH", batch_items, (U1_m, U2_m)))
        cx_events.extend(cx_d)
        hmr_events.extend(hmr_d)
        live, q, pending, S, terms = live2, q2, pend2, S2, terms2
        cost_used += step_cost

    return cx_events + hmr_events[::-1], cost_used


def emit_hmr_events_v153(e: Emit153, events: list[tuple]) -> None:
    """Emit standard, conjugated, and `#152` Batched `k`-Qubit Shared-Factor `CCZ_IF` events."""
    for ev in events:
        tag = ev[0]
        if tag == "C":
            e.ops.append(("CX", ev[1], ev[2]))
        elif tag == "M":
            e.measure(ev[1], [tuple(q for q in z if q != 128) for z in ev[2]])
        elif tag == "M_CONJ":
            q_w, quad_terms, conj_list = ev[1], ev[2], ev[3]
            assert q_w >= e.public and q_w not in e.free
            e.free.add(q_w)
            b_id = e.nb
            e.ops.append(("HMR", q_w, b_id))
            for t in quad_terms:
                tt = tuple(x for x in t if x != 128)
                assert q_w not in tt
                e.ops.append((("NEG", "Z", "CZ", "CCZ")[len(tt)], *tt, b_id))
            for c_ops, (a, b, c) in conj_list:
                e.ops.extend(c_ops)
                e.ops.append(("CCZ", a, b, c, b_id))
                e.ops.extend(reversed(c_ops))
            e.nb += 1
        elif tag == "M_BATCH":
            batch_items, (U1_m, U2_m) = ev[1], ev[2]
            b_ids: list[int] = []
            L_masks: list[int] = []
            # 1) Measure all k wires in the batch and emit their 0-CCX quadratic phase repairs
            for q_w, quad_terms, L_m in batch_items:
                assert q_w >= e.public and q_w not in e.free
                e.free.add(q_w)
                b_id = e.nb
                e.nb += 1
                e.ops.append(("HMR", q_w, b_id))
                for t in quad_terms:
                    tt = tuple(x for x in t if x != 128)
                    assert q_w not in tt
                    e.ops.append((("NEG", "Z", "CZ", "CCZ")[len(tt)], *tt, b_id))
                b_ids.append(b_id)
                L_masks.append(L_m)

            # 2) Pick clean |0> scratch wire q_tmp (strictly disjoint from all live wires in U1, U2, L_i!)
            q_tmp = min(e.free)
            syn2 = synthesize_2wire_linear(U1_m, U2_m)
            assert syn2 is not None, "Failed 2-wire linear synthesis for batched CCZ_IF!"
            c2_ops, (qu, qv) = syn2
            assert q_tmp not in (qu, qv) and not (((U1_m | U2_m) >> q_tmp) & 1)
            for L_m in L_masks:
                assert not ((L_m >> q_tmp) & 1)

            if len(batch_items) == 1:
                # k == 1: single unbatched CCZ_IF (exact 0.500 CCX, zero BIT_STORE overhead!)
                b0 = b_ids[0]
                ops_L = linear_153(L_masks[0], q_tmp)
                e.ops.extend(ops_L)
                e.ops.extend(c2_ops)
                e.ops.append(("CCZ", qu, qv, q_tmp, b0))
                e.ops.extend(reversed(c2_ops))
                e.ops.extend(reversed(ops_L))
            else:
                # k >= 2: Batched k-Qubit Shared-Factor CCZ_IF (`1 - 2^{-k}` expected Toffolis!)
                b_any = e.nb
                e.nb += 1
                e.ops.append(("BIT_STORE0", b_any))
                for b_id in b_ids:
                    e.ops.append(("BIT_STORE1", b_any, b_id))
                # Accumulate q_tmp = XOR_{i: b_i=1} L_i (0 CCX!)
                for b_id, L_m in zip(b_ids, L_masks):
                    ops_L = linear_153(L_m, q_tmp)
                    if ops_L:
                        e.ops.append(("PUSH_CONDITION", b_id))
                        e.ops.extend(ops_L)
                        e.ops.append(("POP_CONDITION",))
                # Apply ONE CCZ(U1, U2, q_tmp) if b_any!
                e.ops.extend(c2_ops)
                e.ops.append(("PUSH_CONDITION", b_any))
                e.ops.append(("CCZ", qu, qv, q_tmp))
                e.ops.append(("POP_CONDITION",))
                e.ops.extend(reversed(c2_ops))
                # Restore q_tmp -> |0> (0 CCX!)
                for b_id, L_m in zip(b_ids, L_masks):
                    ops_L = linear_153(L_m, q_tmp)
                    if ops_L:
                        e.ops.append(("PUSH_CONDITION", b_id))
                        e.ops.extend(ops_L)
                        e.ops.append(("POP_CONDITION",))
        else:
            raise ValueError(f"Unknown HMR event tag: {tag}")
