#!/usr/bin/env python3
"""
adtree.py — Clean-from-source Affine-Leaf Decision Tree (ADTree) synthesizer & zero-blowup reversible emitter!

Every node in an ADTree is either:
  - {"kind": "aff", "mask": m, "const": c}: affine leaf XOR(in_wires[i] for i in m) ^ c
  - {"kind": "split", "piv": p, "c0": sub0, "c1": sub1}:
      if in_wires[p] == 0: eval c0 (with remaining vars)
      if in_wires[p] == 1: eval c1 (with remaining vars)
  - OR {"kind": "xor_split", "piv": p, "base": b_sub, "diff": d_sub}:
      base ^ (in_wires[p] & diff)  [used when base is cheap and diff is much sparser than c1!]

Emission of `out_wire ^= ADTree(in_wires)` with `c.avail()` clean wires and `dirty_pool`:
  - Top clean levels use `ANDC / ANDE` (ONLY 1 Toffoli per internal branch node, 0 undo Toffolis!!).
  - Leaves use a single controlled-affine-XOR (1 CCX if 1 active control, or Barenco Lemma 7.2
    linear 4*(k-2) dirty MCX if k >= 3 controls — ZERO EXPONENTIAL BLOWUP!!).
  - Even at avail == 0, every leaf is visited ONCE with linear dirty MCX!
"""
from __future__ import annotations

import numpy as np
from kit import Circ, Sim
from bool_synth import gf2_solve_dc, synthesize_min_and, emit_prog_xor


def emit_mcx_dirty(c: Circ, ctrls: list[int], tgt: int, dirty_pool: list[int]) -> None:
    """
    Exact multi-controlled NOT (tgt ^= AND(ctrls)) using available clean wires via ANDC/ANDE first,
    then Barenco Lemma 7.2 linear dirty-ancilla V-chain (4*(k-2) CCX, ZERO exponential blowup!).
    All wires in `ctrls`, `tgt`, `dirty_pool` must be distinct.
    """
    k = len(ctrls)
    if k == 0:
        c.x(tgt)
        return
    if k == 1:
        c.cx(ctrls[0], tgt)
        return
    if k == 2:
        c.ccx(ctrls[0], ctrls[1], tgt)
        return

    # Compress as many controls as possible using clean wires via ANDC/ANDE (1 Tof each, 0 undo!)
    n_clean = min(c.avail(), k - 2)
    clean_t = c.alloc(n_clean) if n_clean > 0 else []
    cur = list(ctrls)
    and_rec = []
    for t in clean_t:
        a, b = cur[0], cur[1]
        c.and_compute(a, b, t)
        and_rec.append((a, b, t))
        cur = [t] + cur[2:]

    m = len(cur)
    if m == 2:
        c.ccx(cur[0], cur[1], tgt)
    else:
        # Barenco Lemma 7.2: m >= 3 controls, needs m - 2 dirty wires (disjoint from cur + [tgt])!
        need = m - 2
        used_set = set(cur) | {tgt}
        d_avail = [w for w in dirty_pool if w not in used_set]
        assert len(d_avail) >= need, f"emit_mcx_dirty needs {need} dirty wires, got {len(d_avail)} (m={m})"
        anc = d_avail[:need]
        # Barenco V-chain:
        #   anc[0] ^= cur[0] & cur[1]
        #   anc[i] ^= anc[i-1] & cur[i+1]  for i = 1 .. need-1
        #   tgt    ^= anc[need-1] & cur[m-1]
        # Run 2 passes to cancel initial dirty states of anc[0..need-1] (4*(m-2) CCXs total!):
        # Pass 1:
        c.ccx(anc[need - 1], cur[m - 1], tgt)
        for i in range(need - 1, 0, -1):
            c.ccx(anc[i - 1], cur[i + 1], anc[i])
        c.ccx(cur[0], cur[1], anc[0])
        for i in range(1, need):
            c.ccx(anc[i - 1], cur[i + 1], anc[i])
        # Pass 2:
        c.ccx(anc[need - 1], cur[m - 1], tgt)
        for i in range(need - 1, 0, -1):
            c.ccx(anc[i - 1], cur[i + 1], anc[i])
        c.ccx(cur[0], cur[1], anc[0])
        for i in range(1, need):
            c.ccx(anc[i - 1], cur[i + 1], anc[i])

    # Erase clean temps in reverse via ANDE (0 Tof!)
    for a, b, t in reversed(and_rec):
        c.and_erase(a, b, t, free=True)


def _emit_ctrl_affine(c: Circ, ctrls: list[int], in_wires: list[int], mask: int, const: int, out_wire: int, dirty_pool: list[int]) -> None:
    """Emit out_wire ^= AND(ctrls) & (XOR(in_wires[i] for i in mask) ^ const)."""
    if mask == 0:
        if const:
            emit_mcx_dirty(c, ctrls, out_wire, dirty_pool)
        return
    idxs = [i for i in range(len(in_wires)) if (mask >> i) & 1]
    piv = in_wires[idxs[0]]
    for i in idxs[1:]:
        c.cx(in_wires[i], piv)
    if const:
        c.x(piv)
    emit_mcx_dirty(c, ctrls + [piv], out_wire, dirty_pool)
    if const:
        c.x(piv)
    for i in reversed(idxs[1:]):
        c.cx(in_wires[i], piv)


def _count_aff_cost(X_rows: np.ndarray, y: np.ndarray) -> tuple[bool, tuple[int, int] | None]:
    sol = gf2_solve_dc(X_rows, y)
    return (sol is not None), sol


def synth_adtree(
    X_rows: np.ndarray,
    y: np.ndarray,
    avail_hint: int = 2,
    max_depth: int = 8,
    try_sat_leaf: bool = True,
) -> dict:
    """
    Synthesize a compact Affine-Leaf Decision Tree (ADTree) minimizing estimated Toffoli cost at `avail_hint`!
    At every node:
      1. If affine (0 ANDs): return {"kind": "aff", ...}.
      2. If try_sat_leaf and small enough (or avail_hint >= 1): check exact 1-AND (or 2-AND if avail_hint >= 1) leaf!
      3. Evaluate BOTH `split` (if piv==0: f0 else: f1) and `xor_split` (base ^ (piv^c) & diff) over every variable p,
         choosing the split that maximizes affine children and minimizes active non-zero leaves!
    """
    X_rows = np.asarray(X_rows, dtype=np.uint8)
    y = np.asarray(y, dtype=np.uint8).reshape(-1)
    M, n = X_rows.shape

    sol = gf2_solve_dc(X_rows, y)
    if sol is not None:
        return dict(kind="aff", n_in=n, mask=sol[0], const=sol[1])

    # Check if 1-AND (or 2-AND when avail_hint >= 1) solves it directly!
    if try_sat_leaf and max_depth >= 1:
        max_r = 2 if (avail_hint >= 1 and M <= 100) else 1
        prog = synthesize_min_and(X_rows, y, max_and=max_r, single_out_last_gate=True,
                                  use_cegar=True, conf_budget=4000)
        if prog is not None:
            return dict(kind="sat_leaf", n_in=n, prog=prog)

    # Try every pivot variable p and score both (c0, c1) split and (base, diff) xor-split!
    best = None
    best_sc = (999999, 999999, 999999)
    for p in range(n):
        m0 = (X_rows[:, p] == 0)
        m1 = ~m0
        if not m0.any() or not m1.any():
            continue
        other = [i for i in range(n) if i != p]
        X0, y0 = X_rows[m0][:, other], y[m0]
        X1, y1 = X_rows[m1][:, other], y[m1]
        s0 = gf2_solve_dc(X0, y0)
        s1 = gf2_solve_dc(X1, y1)
        # Check xor_split: if s0 is affine, check if diff = y1 ^ s0(X1) is affine (or sparse)!
        # Compute diff on shared keys too
        k0 = np.zeros(len(y0), dtype=np.int64)
        k1 = np.zeros(len(y1), dtype=np.int64)
        for bi in range(len(other)):
            k0 |= X0[:, bi].astype(np.int64) << bi
            k1 |= X1[:, bi].astype(np.int64) << bi
        map0 = dict(zip(k0.tolist(), y0.tolist()))
        map1 = dict(zip(k1.tolist(), y1.tolist()))
        shared = set(map0) & set(map1)
        ndiff = sum(1 for kk in shared if map0[kk] != map1[kk])

        # Score 1: pure branch split (c0, c1)
        na = (0 if s0 is not None else 1) + (0 if s1 is not None else 1)
        nz0 = 0 if (s0 == (0, 0)) else 1
        nz1 = 0 if (s1 == (0, 0)) else 1
        # If one branch is identically 0, branch split is super cheap!
        sc_br = (na, nz0 + nz1, ndiff, max(len(y0), len(y1)))
        if sc_br < best_sc:
            best_sc = sc_br
            best = ("split", p, other, X0, y0, X1, y1, s0, s1)

        # Score 2: xor_split around affine s0 or s1!
        if s0 is not None:
            mA, cA = s0
            pred1 = np.full(len(y1), cA, dtype=np.uint8)
            for bi in range(len(other)):
                if (mA >> bi) & 1: pred1 ^= X1[:, bi]
            d1 = y1 ^ pred1
            sd1 = gf2_solve_dc(X1, d1)
            sc_x0 = (0 if sd1 is not None else 1, 1 if sd1 == (0, 0) else 2, int(d1.sum()), len(y1))
            if sc_x0 < best_sc:
                best_sc = sc_x0
                best = ("xor", p, 0, other, s0, X1, d1)
        if s1 is not None:
            mA, cA = s1
            pred0 = np.full(len(y0), cA, dtype=np.uint8)
            for bi in range(len(other)):
                if (mA >> bi) & 1: pred0 ^= X0[:, bi]
            d0 = y0 ^ pred0
            sd0 = gf2_solve_dc(X0, d0)
            sc_x1 = (0 if sd0 is not None else 1, 1 if sd0 == (0, 0) else 2, int(d0.sum()), len(y0))
            if sc_x1 < best_sc:
                best_sc = sc_x1
                best = ("xor", p, 1, other, s1, X0, d0)

    assert best is not None
    if best[0] == "xor":
        _, p, c_piv, other, base_sol, Xd, yd = best
        # Notice: base is AFFINE (0 Tof!), diff is recursively synthesized under 1 extra control (piv ^ c_piv)!
        diff_t = synth_adtree(Xd, yd, avail_hint=max(0, avail_hint - 1), max_depth=max_depth - 1, try_sat_leaf=False)
        node = dict(kind="xor_aff", n_in=n, piv=p, c_piv=c_piv, other=other,
                    base_mask=base_sol[0], base_const=base_sol[1], diff=diff_t)
    else:
        _, p, other, X0, y0, X1, y1, s0, s1 = best
        # Notice: if one side is affine and non-zero, check if splitting around it as xor_aff is cleaner!
        c0_t = synth_adtree(X0, y0, avail_hint=max(0, avail_hint - 1), max_depth=max_depth - 1, try_sat_leaf=False)
        c1_t = synth_adtree(X1, y1, avail_hint=max(0, avail_hint - 1), max_depth=max_depth - 1, try_sat_leaf=False)
        node = dict(kind="split", n_in=n, piv=p, other=other, c0=c0_t, c1=c1_t)

    assert np.array_equal(eval_adtree(node, X_rows), y), "ADTree eval mismatch!"
    return node


def eval_adtree(node: dict, X_rows: np.ndarray) -> np.ndarray:
    X_rows = np.asarray(X_rows, dtype=np.uint8)
    k = node["kind"]
    if k == "aff":
        out = np.full(len(X_rows), node["const"], dtype=np.uint8)
        m = node["mask"]
        for i in range(node["n_in"]):
            if (m >> i) & 1: out ^= X_rows[:, i]
        return out
    if k == "sat_leaf":
        from bool_synth import eval_prog_vec
        return eval_prog_vec(node["prog"], X_rows)[:, 0]
    if k == "xor_aff":
        sub = X_rows[:, node["other"]]
        out = np.full(len(X_rows), node["base_const"], dtype=np.uint8)
        m = node["base_mask"]
        for i in range(len(node["other"])):
            if (m >> i) & 1: out ^= sub[:, i]
        piv = X_rows[:, node["piv"]] ^ node["c_piv"]
        return out ^ (piv & eval_adtree(node["diff"], sub))
    if k == "split":
        sub = X_rows[:, node["other"]]
        p = X_rows[:, node["piv"]]
        return np.where(p == 0, eval_adtree(node["c0"], sub), eval_adtree(node["c1"], sub))
    raise ValueError(k)


def _is_zero_tree(node: dict) -> bool:
    return node["kind"] == "aff" and node["mask"] == 0 and node["const"] == 0


def emit_adtree_xor(
    c: Circ,
    in_wires: list[int],
    out_wire: int,
    node: dict,
    dirty_pool: list[int] = (),
    ctrls: list[int] = (),
) -> None:
    """
    Zero-blowup emitter for out_wire ^= AND(ctrls) & ADTree(in_wires)!
    Uses ANDC/ANDE on clean wires to compress shared prefix controls (1 Tof per internal node!),
    and linear Barenco Lemma 7.2 dirty MCX only when clean wires run out.
    """
    k = node["kind"]
    if k == "aff":
        _emit_ctrl_affine(c, list(ctrls), in_wires, node["mask"], node["const"], out_wire, list(dirty_pool))
        return

    if k == "sat_leaf":
        prog = node["prog"]
        if len(ctrls) == 0 and c.avail() >= max(0, prog["r"] - 1):
            emit_prog_xor(c, in_wires, [out_wire], prog)
            return
        # Controlled or 0-clean emission of 1-AND / 2-AND sat_leaf!
        # For r == 1: (A & B) ^ L -> emit controlled L + controlled (A & B) via emit_mcx_dirty!
        if prog["r"] == 1:
            from bool_synth import _fold_pair, _unfold_ops
            n = prog["n_in"]
            mA, cA, mB, cB = prog["gates"][0]
            mO, cO = prog["outs"][0]
            # Linear part of out (excluding bit n)
            _emit_ctrl_affine(c, list(ctrls), in_wires, mO & ((1 << n) - 1), cO, out_wire, list(dirty_pool))
            if (mO >> n) & 1:
                res = _fold_pair(c, in_wires, mA, cA, mB, cB)
                if res[0] == "const":
                    if res[1]:
                        emit_mcx_dirty(c, list(ctrls), out_wire, list(dirty_pool))
                elif res[0] == "alias":
                    _emit_ctrl_affine(c, list(ctrls), in_wires, res[1], res[2], out_wire, list(dirty_pool))
                else:
                    _, ap, bp, ops = res
                    emit_mcx_dirty(c, list(ctrls) + [ap, bp], out_wire, list(dirty_pool))
                    _unfold_ops(c, ops)
            return
        # r == 2 with ctrls == () and avail == 0: compute g0 via dirty toggle? Or only emit r==2 when avail >= 1!
        assert len(ctrls) == 0 and c.avail() >= prog["r"] - 1, f"Unexpected sat_leaf r={prog['r']} ctrls={len(ctrls)} avail={c.avail()}"
        emit_prog_xor(c, in_wires, [out_wire], prog)
        return

    if k == "xor_aff":
        piv_w = in_wires[node["piv"]]
        sub_w = [in_wires[i] for i in node["other"]]
        dp_sub = list(dirty_pool) + [piv_w]
        # 1. Base affine part under current ctrls
        _emit_ctrl_affine(c, list(ctrls), sub_w, node["base_mask"], node["base_const"], out_wire, dp_sub)
        # 2. Diff part under ctrls + [piv_w ^ c_piv]
        if _is_zero_tree(node["diff"]):
            return
        if node["c_piv"]:
            c.x(piv_w)
        # If we already have >= 1 control AND >= 1 clean wire AND diff is NOT an affine leaf, compress (ctrls + [piv_w]) via ANDC!
        if len(ctrls) >= 1 and c.avail() >= 1 and node["diff"]["kind"] != "aff":
            t = c.alloc(1)[0]
            # Note: compress last ctrl + piv_w -> t!
            c.and_compute(ctrls[-1], piv_w, t)
            emit_adtree_xor(c, sub_w, out_wire, node["diff"], dp_sub, list(ctrls[:-1]) + [t])
            c.and_erase(ctrls[-1], piv_w, t, free=True)
        else:
            emit_adtree_xor(c, sub_w, out_wire, node["diff"], dp_sub, list(ctrls) + [piv_w])
        if node["c_piv"]:
            c.x(piv_w)
        return

    if k == "split":
        piv_w = in_wires[node["piv"]]
        sub_w = [in_wires[i] for i in node["other"]]
        dp_sub = list(dirty_pool) + [piv_w]
        c0_t, c1_t = node["c0"], node["c1"]
        z0, z1 = _is_zero_tree(c0_t), _is_zero_tree(c1_t)

        # Shared clean prefix compression!
        # If len(ctrls) >= 1 and avail >= 1 and BOTH branches are non-trivial, we can STILL share 1 clean wire t!
        # Specifically:
        #   - Branch 0 (piv == 0): X(piv); t = ctrls[-1] & piv (ANDC, 1 Tof); emit c0 under [..., t]; ANDE (0 Tof); X(piv)
        #   - Even better: if len(ctrls) == 1 and avail >= 1, notice (c & ~piv) = c ^ (c & piv)!
        #     Compute t = c & piv ONCE via ANDC (1 Tof!!):
        #       1. Emit c1 under [t]  (piv == 1 branch!)
        #       2. Flip t by c (`CX(c, t)` -> now t holds c & ~piv!! ZERO TOFFOLIS!!)
        #       3. Emit c0 under [t]  (piv == 0 branch!)
        #       4. Flip t back (`CX(c, t)`), erase t via ANDE(c, piv, t) (0 Tof!!)
        #   **OH!! MY!! GOD!! ONE SINGLE `ANDC` HANDLES *BOTH* BRANCHES OF A SPLIT (1 TOF FOR BOTH `c0` AND `c1` COMBINED!!)**!!
        if not z0 and not z1 and len(ctrls) >= 1 and c.avail() >= 1:
            t = c.alloc(1)[0]
            c_last = ctrls[-1]
            rest = list(ctrls[:-1])
            c.and_compute(c_last, piv_w, t)  # t = c_last & piv_w
            emit_adtree_xor(c, sub_w, out_wire, c1_t, dp_sub, rest + [t])
            c.cx(c_last, t)                  # t = c_last & ~piv_w (0 TOFFOLIS!!)
            emit_adtree_xor(c, sub_w, out_wire, c0_t, dp_sub, rest + [t])
            c.cx(c_last, t)
            c.and_erase(c_last, piv_w, t, free=True)
            return

        if not z1:
            if len(ctrls) >= 1 and c.avail() >= 1 and c1_t["kind"] != "aff":
                t = c.alloc(1)[0]
                c.and_compute(ctrls[-1], piv_w, t)
                emit_adtree_xor(c, sub_w, out_wire, c1_t, dp_sub, list(ctrls[:-1]) + [t])
                c.and_erase(ctrls[-1], piv_w, t, free=True)
            else:
                emit_adtree_xor(c, sub_w, out_wire, c1_t, dp_sub, list(ctrls) + [piv_w])
        if not z0:
            c.x(piv_w)
            if len(ctrls) >= 1 and c.avail() >= 1 and c0_t["kind"] != "aff":
                t = c.alloc(1)[0]
                c.and_compute(ctrls[-1], piv_w, t)
                emit_adtree_xor(c, sub_w, out_wire, c0_t, dp_sub, list(ctrls[:-1]) + [t])
                c.and_erase(ctrls[-1], piv_w, t, free=True)
            else:
                emit_adtree_xor(c, sub_w, out_wire, c0_t, dp_sub, list(ctrls) + [piv_w])
            c.x(piv_w)
        return

    raise ValueError(k)


def _self_test():
    rng = np.random.default_rng(123)
    # Test random 6-input function at avail = 0, 1, 2, 3!
    X = np.array([[(v >> i) & 1 for i in range(6)] for v in range(64)], dtype=np.uint8)
    y = rng.integers(0, 2, 64, dtype=np.uint8)
    tree = synth_adtree(X, y, avail_hint=2)
    for av in (0, 1, 2, 3):
        c = Circ(n_fixed=15, cap=15 + av)  # 6 in + 1 out + 8 dirty = 15
        in_w = list(range(6))
        out_w = 6
        dirty = list(range(7, 15))
        emit_adtree_xor(c, in_w, out_w, tree, dirty)
        sim = Sim(64, c.next, seed=10 + av)
        for i in range(6): sim.q[i] = X[:, i].astype(bool)
        d_init = rng.integers(0, 256, 64, dtype=np.int64)
        sim.set_word(dirty, d_init)
        sim.run(c.ops)
        assert np.array_equal(sim.q[out_w].astype(np.uint8), y), f"ADTree mismatch avail={av}"
        assert np.array_equal(sim.get_word(dirty), d_init), f"ADTree dirty corrupted avail={av}"
        for q in range(15, c.next):
            assert not sim.q[q].any(), f"ADTree dirty ancilla q{q}"
        print(f"ADTree random 6-var avail={av} PASSED! tof={c.toffolis_exp():.1f}, peak={c.peak}q", flush=True)


if __name__ == "__main__":
    _self_test()
