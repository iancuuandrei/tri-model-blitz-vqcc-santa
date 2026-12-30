# SPDX-License-Identifier: Apache-2.0
"""V10-TITAN #159 Soft-Leader (`m in [22..29]` & `L < 15`) Backends (`soft_backends_159.py`).

Clean-room integration of `#150`'s soft-leader `3|8` (`cache89` for `m < 30`) and `4|7`
(`balanced` 3-stage for `m in [22..30], L in {12..15}`) built strictly read-only on top of
`#153` (`cache89_153`, `priority66_153`, `gl_general_153`, `batched_cczif_153`, `verify153`).
Zero modifications to any sibling directory. 100% CPU-Only, <= 220 MB working set.
"""
from __future__ import annotations

import ctypes
import itertools
import time

import numpy as np

import guard159 as g

g.setup_apache_paths()
import compile_table as d
import engines as eng112
import window as w
from batched_cczif_153 import Emit153, broadcast_153, combo_hmr_batched_cczif, emit_hmr_events_v153
from cache89_153 import (
    _choose_phi,
    _get_lead_lib,
    _lift,
    _pack192,
    _steer_192,
    solve_l7_pairs_best,
    solve_post_prefix_extension,
)
from gl11_shears import rotate_table, synthesize_affine_ops
from gl_general_153 import (
    basehi_153,
    contract_general,
    detect_invariant_controls_153,
    pack_bits_35,
    solve_exact_terminal_lift_153,
    synthesize_word_basis_transform,
    unpack_bits_35,
)
from native import Lin, dot, each, pack
from priority66_153 import G555, P66, Q66, _mapped_pairs, emit_staged_47_153, solve_block_plane143
from verify153 import analyze_toffoli_expectation, serialize_ops


def solve_l7_pairs_soft_159(
    X_l7: np.ndarray,
    fan: list[int],
    seed: int = 159,
    dt_targets: list[int] | None = None,
) -> tuple[list[tuple], int]:
    """Generalized `3|8` (`L=7`) paired-plane cover for ANY `m in [16..30]` (`#150` + `#153`).

    - When `m == 30`, delegates to `#153`'s `solve_l7_pairs_best`.
    - When `m < 30`, tries `planes143.dll` (`solve_block_plane143`, `Ls = 7`, `m <= 30`) across
      high-`dt` targets AND compares against `#150`'s exact per-column row-basis pairing (`w.pairs`),
      returning strictly the minimum-write cover!
    """
    H, Ls, m = X_l7.shape
    assert Ls == 7
    if m == 30:
        return solve_l7_pairs_best(X_l7, fan, seed=seed, dt_targets=dt_targets)

    best: tuple[int, list[tuple], int] | None = None

    # 1) Exact planes143 beam cover over all `7 * m` entries
    M_mat = X_l7[1:].reshape(H - 1, 7 * m)
    d_phi = len(d._gf2_nullspace(M_mat))
    if d_phi > 0:
        if dt_targets is None:
            top = min(d_phi, 63, max(20, (m + 14) // 2 + 6))
            dt_list = [dt for dt in range(top, 0, -1) if (7 * m - dt) % 2 == 0]
        else:
            dt_list = [dt for dt in dt_targets if dt <= d_phi and (7 * m - dt) % 2 == 0]
        if dt_list:
            sol = solve_block_plane143(
                X_l7, fan, dt_list, seed=seed, bw=16, tries=4
            )
            if sol is not None:
                ps_raw, dt_u = sol
                best = (len(ps_raw), ps_raw, dt_u)

    # 2) `#150` per-column row-basis pairing (shines when `m` is sparse / low-L!)
    basis_groups: dict[tuple[int, ...], list] = {}
    for i, o in enumerate(fan):
        vec = [pack(r) for r in X_l7[:, :, i].T]
        vs = []
        b2 = {}
        for z in vec:
            if d._add(b2, z) is None:
                vs.append(z)
        R = d._lookup({j: z for j, z in enumerate(vs)})
        masks = tuple(
            sum(((d._solve(R, z) >> k) & 1) << j for j, z in enumerate(vec))
            for k in range(len(vs))
        )
        basis_groups.setdefault(masks, []).append(([0] + vs, o))
    ps_col = []
    for masks, rows in basis_groups.items():
        for u, v, i_m, j_m, o in w.pairs(rows):
            ps_col.append((o, masks[i_m - 1], masks[j_m - 1] if j_m else 0, u, v))
    dt_col = 7 * m - 2 * len(ps_col)
    if best is None or len(ps_col) < best[0]:
        best = (len(ps_col), ps_col, dt_col)

    assert best is not None
    return best[1], best[2]


def compile_cache89_soft_159(
    prev: np.ndarray,
    nxt: np.ndarray,
    *,
    mode: str = "auto",
    use_t_hyperplane: bool = True,
    prefix_budget: int = 12_000_000,
    stream_budget: int = 400_000,
    max_gap_lock: int = 24,
    n_keep_anc: int | None = None,
    seed: int = 159,
    max_ccz: int = 6,
    use_batched_cczif: bool = True,
    debug: bool = False,
) -> tuple[bytes, dict, str]:
    """Generalized `#150+#153` `3|8` `cache89` compiler supporting soft-leaders `m in [18..30]`
    for ALL `A in [900..1536]` (`ns in {10, 11}`)!
    """
    t0 = time.monotonic()
    A, j = prev.shape
    ns = (A - 1).bit_length()
    assert j == 5 and A <= 1536 and ns in (10, 11)
    hi_bits = ns - 3

    delta_r = (prev ^ nxt).astype(np.uint8)
    det = detect_invariant_controls_153(prev, nxt, low_bits=3)
    nxt_par = ((nxt >> 6) ^ (nxt >> 5)) & 1
    nxt_par_bank_const = np.array_equal(nxt_par, nxt_par[(np.arange(A) // 8) * 8])

    zero_masks: list[int] = []
    planted_masks: list[int] = []
    planted_vecs: list[int] = []
    use_gauged_strict = False

    if mode == "strict":
        vmode = "strict"
        use_gauged_strict = bool(nxt_par_bank_const)
    elif mode == "sign":
        assert det["is_zero_carrier"]
        zero_masks = [(1 << (7 * k + 5)) | (1 << (7 * k + 6)) for k in range(5)]
        vmode = "sign"
    elif mode == "planted":
        if det["is_zero_carrier"]:
            zero_masks = [(1 << (7 * k + 5)) | (1 << (7 * k + 6)) for k in range(5)]
        planted_masks = det["planted_high_masks"]
        planted_vecs = det["planted_high_vecs"]
        vmode = "trajectory" if planted_masks else ("sign" if det["is_zero_carrier"] else "strict")
    else:
        if det["planted_high_masks"]:
            if det["is_zero_carrier"]:
                zero_masks = [(1 << (7 * k + 5)) | (1 << (7 * k + 6)) for k in range(5)]
            planted_masks = det["planted_high_masks"]
            planted_vecs = det["planted_high_vecs"]
            vmode = "trajectory"
        elif det["is_zero_carrier"]:
            zero_masks = [(1 << (7 * k + 5)) | (1 << (7 * k + 6)) for k in range(5)]
            vmode = "sign"
        else:
            vmode = "strict"
            use_gauged_strict = bool(nxt_par_bank_const)

    if use_gauged_strict and not zero_masks and not planted_masks:
        gauged_masks = [(1 << (7 * k + 5)) | (1 << (7 * k + 6)) for k in range(5)]
        word_cx_ops, _, M_word = synthesize_word_basis_transform(gauged_masks, n_word_bits=35, word_offset=ns)
        borrow_wires: list[int] = []
        planted_wires: list[int] = []
    else:
        all_ctrl = zero_masks + planted_masks
        word_cx_ops, piv_qubits, M_word = synthesize_word_basis_transform(all_ctrl, n_word_bits=35, word_offset=ns)
        borrow_wires = piv_qubits[: len(zero_masks)]
        planted_wires = piv_qubits[len(zero_masks) :]

    dt_bits = (unpack_bits_35(delta_r) @ M_word.T) & 1
    delta_t = pack_bits_35(dt_bits, j=5)

    H_full = (A + 7) // 8
    rem8 = A % 8
    H_main = A // 8
    assert H_full <= 192

    X_full, fan_full, high_init, low_init = eng112.tensor(delta_t, 8)
    orig_rank = len(fan_full)
    assert 12 <= orig_rank <= 30, f"cache89_soft_159 expects 12<=m8<=30, got {orig_rank}"

    t_regime = "full"
    T_mask_pre = None
    pre_dof = H_main - ((rem8 - 1) * orig_rank + (hi_bits + 1) + len(planted_vecs) + (5 if use_gauged_strict else 0))
    if use_t_hyperplane and rem8 == 1:
        t_regime = "post_rem1"
    elif use_t_hyperplane and 2 <= rem8 <= 5 and pre_dof >= 34:
        t_regime = "pre_lift"

    if t_regime in ("post_rem1", "pre_lift"):
        X_m, fan_m, _, _ = eng112.tensor(delta_t[: A - rem8], 8)
        pairs_raw, dt_used = solve_l7_pairs_soft_159(X_m[:, 1:], fan_m, seed=seed + 79)
        if t_regime == "pre_lift":
            extra_t = list(planted_vecs)
            if use_gauged_strict:
                for k_l in range(5):
                    extra_t.append(high_init[7 * k_l + 6])
            lr = solve_exact_terminal_lift_153(
                delta_t, [pairs_raw], low_bits=3, extra_base_vecs=extra_t if extra_t else None
            )
            if lr is None:
                lr = solve_exact_terminal_lift_153(delta_t, [pairs_raw], low_bits=3, extra_base_vecs=None)
            if lr is not None:
                T_mask_pre, lifted_grps = lr
                pairs_raw = lifted_grps[0]
            else:
                t_regime = "full"
                pairs_raw, dt_used = solve_l7_pairs_soft_159(X_full[:, 1:], fan_full, seed=seed + 79)
    else:
        pairs_raw, dt_used = solve_l7_pairs_soft_159(X_full[:, 1:], fan_full, seed=seed + 79)

    H_steer = H_main if t_regime == "post_rem1" else H_full
    H_eff = (H_full - 1) if t_regime in ("post_rem1", "pre_lift") else H_full
    mask_steer = (1 << H_steer) - 1
    W_cnt = len(pairs_raw)

    e = Emit153(ns=ns, j=5)
    e.ops.extend(word_cx_ops)
    base = basehi_153(H_full, 3, ns)
    for qw, hv in zip(planted_wires, planted_vecs):
        assert qw not in base
        base[qw] = hv

    live = base.copy()
    rng = np.random.default_rng(seed)
    birth: list[tuple[int, int]] = []
    pure = Lin()
    sign_high_nodes: list[tuple[int, int, int]] = []
    recomps = 0

    def record(t: int):
        nonlocal recomps
        if pure.add(live[t], 1 << len(birth)):
            birth.append((len(e.ops), t))
        else:
            recomps += 1

    for t in live:
        record(t)

    def in_T_pre(z: int) -> bool:
        return T_mask_pre is None or (((z & T_mask_pre).bit_count()) % 2 == 0)

    if borrow_wires:
        S_cur = d._span(live.values())
        cands = []
        for qa, qb in itertools.combinations(range(3, ns), 2):
            z = live[qa] & live[qb]
            if in_T_pre(z):
                cands.append((1 << qa, 1 << qb, z))
        hi_rng = 1 << hi_bits
        for _ in range(2048):
            if len(cands) >= len(borrow_wires) + 16:
                break
            ma = int(rng.integers(1, hi_rng)) << 3
            mb = int(rng.integers(1, hi_rng)) << 3
            if ma != mb:
                z = dot(ma, live) & dot(mb, live)
                if in_T_pre(z):
                    cands.append((ma, mb, z))
        for qt in borrow_wires:
            for um, vm, z in cands:
                if d._solve(S_cur, z) is None:
                    e.gate(um, vm, 1 << qt, "sign_compute")
                    live[qt] = z
                    base[qt] = z
                    record(qt)
                    d._add(S_cur, z)
                    sign_high_nodes.append((qt, um, vm))
                    break
            else:
                raise ValueError("Could not find T-compatible sign_high anchors")

    n_base = len(base)
    free_steer = [v & mask_steer for v in base.values()]

    _, low_plan = eng112.LOW[0]
    slots = []
    stack = []
    ll = Lin((x, 1 << j_i) for j_i, x in enumerate([85, 102, 120]))
    for am, bm, z in low_plan:
        am, bm = dot(am, [1, 2, 4] + slots), dot(bm, [1, 2, 4] + slots)
        t = e.scratch(am, bm, "low")
        stack.append((t, am, bm))
        slots.append(1 << t)
        assert ll.add(z, 1 << t)

    cap_emit = n_base + len(e.free)
    n_zero_stall = max(4, W_cnt - max(0, H_eff - n_base - 2) // 2)
    max_n_fit = max(4, (cap_emit - n_base - 14) // 2)
    n_pref_lock = min(max_n_fit, n_zero_stall, max(4, W_cnt // 3))

    gap0 = H_steer - 2 * cap_emit + 2 * n_pref_lock + 2
    delta_def = max(0, (gap0 - max_gap_lock + 1) // 2)
    prefix_start = max(n_base + 10, cap_emit - 2 * n_pref_lock + delta_def)
    prefix_start = min(prefix_start, cap_emit - 4)

    if n_keep_anc is None:
        n_keep_anc = 4 if n_base < 12 else 4

    base_nc = [qw for qw in base if qw != 128]
    quad_base_cands = []
    for qa, qb in itertools.combinations(base_nc, 2):
        zv = base[qa] & base[qb]
        if in_T_pre(zv):
            quad_base_cands.append((1 << qa, 1 << qb, zv))
    max_q_dim = len(d._span(free_steer + [zv & mask_steer for _, _, zv in quad_base_cands])) - n_base
    pool_size = min(32 if n_base >= 12 else 24, max(0, prefix_start - n_base - 2))
    if T_mask_pre is not None:
        pool_size = min(pool_size, max(8, max_q_dim + 12))

    max_cut_ok = (pool_size + n_base + 2 * W_cnt - H_steer - n_keep_anc - 2) // 2
    cut = max(n_pref_lock + 2, min(max(n_pref_lock + 8, 20), max(n_pref_lock + 4, max_cut_ok), W_cnt - 2))

    all_pair_steer = [z & mask_steer for p in pairs_raw for z in p[3:]]
    ord_arr = (ctypes.c_int * W_cnt)()
    _get_lead_lib().order_greedy_suf_192(
        W_cnt, len(free_steer), _pack192(free_steer), _pack192(all_pair_steer),
        min(W_cnt, n_pref_lock), 12000, seed + 503, ord_arr,
    )
    pairs = [pairs_raw[int(ord_arr[i])] for i in range(W_cnt)]
    H_sub_steer = len(d._span(free_steer + all_pair_steer))
    lock_targets = [z & mask_steer for p in pairs[:n_pref_lock] for z in p[3:]]
    suf_targets = [z & mask_steer for p in pairs[n_pref_lock:] for z in p[3:]]
    all_targets = lock_targets + suf_targets

    def create_high(wa: int, wb: int, prod_full: int) -> int:
        assert in_T_pre(prod_full)
        t = e.alloc()
        e.gate(wa, wb, 1 << t, "high")
        live[t] = prod_full
        record(t)
        return t

    def release_high(protect_steer: list[int]):
        live_proj = [v & mask_steer for v in live.values()]
        phi = _choose_phi(live_proj, protect_steer, free_steer, H_steer)
        hit = [t for t, x in live.items() if (((x & mask_steer) & phi).bit_count()) & 1]
        assert hit and min(hit) >= e.public
        t = hit[0]
        for i in hit[1:]:
            live[i] ^= live[t]
            e.ops.append(("CX", t, i))
        ev = d._measure_single_quad(live, t, H_full)
        assert ev
        e.measure(t, [tuple(q for q in z if q != 128) for z in ev[2]])

    # Phase 1: Quadratic pool
    pool_vals_steer: list[int] = []
    S_cur = d._span(v & mask_steer for v in live.values())
    for wa, wb, zv in quad_base_cands:
        if len(pool_vals_steer) >= pool_size:
            break
        if d._add(S_cur, zv & mask_steer) is None:
            create_high(wa, wb, zv)
            pool_vals_steer.append(zv & mask_steer)
    if len(pool_vals_steer) < pool_size:
        live_nc = [qw for qw in base if qw != 128]
        for _ in range(4096):
            if len(pool_vals_steer) >= pool_size:
                break
            wa = int(rng.integers(1, 1 << min(len(live_nc), 20)))
            wb = int(rng.integers(1, 1 << min(len(live_nc), 20)))
            if wa == wb:
                continue
            wm_a = sum(1 << live_nc[i] for i in each(wa))
            wm_b = sum(1 << live_nc[i] for i in each(wb))
            zv = dot(wm_a, base) & dot(wm_b, base)
            if in_T_pre(zv) and d._add(S_cur, zv & mask_steer) is None:
                create_high(wm_a, wm_b, zv)
                pool_vals_steer.append(zv & mask_steer)

    # Grow to prefix_start
    while len(live) < prefix_start:
        got = _steer_192(H_steer, live, all_targets, rng, 150_000, 1)
        if got is not None and in_T_pre(got[2]):
            create_high(got[0], got[1], got[2])
        else:
            live_nc = [qw for qw in live if qw != 128]
            S_l = d._span(v & mask_steer for v in live.values())
            found = None
            for _ in range(4096):
                k1 = int(rng.integers(1, min(6, len(live_nc)) + 1))
                k2 = int(rng.integers(1, min(6, len(live_nc)) + 1))
                wa = sum(1 << live_nc[int(i)] for i in rng.choice(len(live_nc), size=k1, replace=False))
                wb = sum(1 << live_nc[int(i)] for i in rng.choice(len(live_nc), size=k2, replace=False))
                if wa == wb:
                    continue
                zv = dot(wa, live) & dot(wb, live)
                if in_T_pre(zv) and d._solve(S_l, zv & mask_steer) is None:
                    found = (wa, wb, zv)
                    break
            assert found is not None
            create_high(*found)

    # Phase 2: Prefix locking
    while len(live) < cap_emit:
        S_l = d._span(v & mask_steer for v in live.values())
        rem_lk = [v for v in lock_targets if d._solve(S_l, v) is None]
        if rem_lk:
            got = _steer_192(H_steer, live, rem_lk, rng, prefix_budget // max(1, cap_emit - len(live)), 1)
            if got is not None and in_T_pre(got[2]):
                create_high(got[0], got[1], got[2])
                continue
        rem_all = [v for v in all_targets if d._solve(S_l, v) is None]
        if not rem_all:
            break
        got = _steer_192(H_steer, live, rem_all, rng, max(300_000, prefix_budget // 10), 1)
        if got is not None and in_T_pre(got[2]):
            create_high(got[0], got[1], got[2])
        else:
            break

    # Anchors from suffix intersection
    suf_cut = [z & mask_steer for p in pairs[cut:] for z in p[3:]]
    anc_cands = d._intersect_spans(free_steer + pool_vals_steer, free_steer + suf_cut, H_steer)
    S_anc = d._span(free_steer)
    anchors_steer: list[int] = []
    for av in anc_cands:
        if d._add(S_anc, av) is None:
            anchors_steer.append(av)
            if len(anchors_steer) >= n_keep_anc:
                break

    # Post-prefix T-extension for rem8 == 1
    T_post = None
    if t_regime == "post_rem1":
        ext = solve_post_prefix_extension(dt_bits, list(live.values()), pairs, H_steer=H_main, low_bits=3)
        if ext is not None:
            T_post, _ = ext
        else:
            # Fallback to full H_full if post_rem1 couldn't extend
            raise ValueError("post_rem1 extension failed on soft leader")

    # Emit writes with streaming cache (exact cache89_153 truth-table accumulation!)
    high = high_init.copy()
    low = low_init.copy()
    unemitted = list(range(W_cnt))

    def try_emit_ready():
        nonlocal unemitted
        S_s = d._lookup({qw: v & mask_steer for qw, v in live.items()})
        still = []
        emitted_any = False
        for pi in unemitted:
            o, am, bm, Fv, Gv = pairs[pi]
            solF = d._solve(S_s, Fv & mask_steer)
            solG = d._solve(S_s, Gv & mask_steer)
            if solF is None or solG is None:
                still.append(pi)
                continue
            val_u = dot(solF, live)
            val_v = dot(solG, live)
            e.gate(solF ^ ll.solve(bm), solG ^ ll.solve(am), o << ns, "writes")
            w.accumulate(high, val_u & val_v, o)
            w.accumulate(low, (am & bm) << 1, o)
            emitted_any = True
        unemitted = still
        return emitted_any

    try_emit_ready()
    stalls = 0
    while unemitted:
        S_s = d._lookup({qw: v & mask_steer for qw, v in live.items()})
        ready_halves = []
        cur_1away = []
        cur_all = []
        for pi in unemitted:
            _, _, _, Fv, Gv = pairs[pi]
            Fs, Gs = Fv & mask_steer, Gv & mask_steer
            hF = d._solve(S_s, Fs) is not None
            hG = d._solve(S_s, Gs) is not None
            if hF and not hG:
                ready_halves.append(Fs)
                cur_1away.append(Gs)
                cur_all.append(Gs)
            elif hG and not hF:
                ready_halves.append(Gs)
                cur_1away.append(Fs)
                cur_all.append(Fs)
            elif not hF and not hG:
                cur_all.append(Fs)
                cur_all.append(Gs)

        R_vecs = free_steer + [z & mask_steer for pi in unemitted for z in pairs[pi][3:]]
        keep_basis = d._intersect_spans([v & mask_steer for v in live.values()], R_vecs, H_steer)
        protect = anchors_steer + ready_halves + keep_basis
        if len(d._span(protect + free_steer)) >= len(live):
            stalls += 1
        if not e.free:
            release_high(protect)

        t_targets = cur_1away if cur_1away else cur_all
        if T_post is not None:
            t_l = [_lift(v, T_post, H_steer) for v in t_targets]
            got = _steer_192(H_full, live, [t_l[0]], rng, stream_budget, 1)
            if got is None:
                got = _steer_192(H_full, live, t_l[: min(6, len(t_l))], rng, stream_budget * 3, 1)
            if got is None:
                got = _steer_192(H_full, live, t_l, rng, stream_budget * 6, 1)
        else:
            got = _steer_192(H_steer, live, [t_targets[0]], rng, stream_budget, 1)
            if got is None:
                got = _steer_192(H_steer, live, t_targets[: min(6, len(t_targets))], rng, stream_budget * 3, 1)
            if got is None:
                got = _steer_192(H_steer, live, t_targets, rng, stream_budget * 6, 1)
        assert got is not None, f"Soft stream steer failed with {len(unemitted)} unemitted"
        create_high(got[0], got[1], got[2])
        try_emit_ready()

    for i, x_lo in enumerate(low):
        e.lin(ll.solve((x_lo ^ (255 if x_lo & 1 else 0)) >> 1), 1 << i)
    for t, am, bm in reversed(stack):
        e.undo(t, am, bm)

    n_extra_high = 0
    while any(pure.reduce(xh)[0] for xh in high):
        assert n_extra_high < 32
        if not e.free:
            release_high(anchors_steer)
        missing = [xh for xh in high if pure.reduce(xh)[0]]
        got = _steer_192(H_full, live, missing, rng, 1_500_000, 0)
        if got is None:
            live_nc = [qw for qw in live if qw != 128]
            S_cf = d._lookup(live)
            found = None
            for _ in range(4096):
                k1 = int(rng.integers(1, min(8, len(live_nc)) + 1))
                k2 = int(rng.integers(1, min(8, len(live_nc)) + 1))
                wa = sum(1 << live_nc[int(i)] for i in rng.choice(len(live_nc), size=k1, replace=False))
                wb = sum(1 << live_nc[int(i)] for i in rng.choice(len(live_nc), size=k2, replace=False))
                if wa == wb:
                    continue
                prod = dot(wa, live) & dot(wb, live)
                if in_T_pre(prod) and d._solve(S_cf, prod) is None and pure.reduce(prod)[0]:
                    if T_post is None or _lift(prod, T_post, H_steer) == prod:
                        found = (wa, wb, prod, 0)
                        break
            assert found is not None
            got = found
        create_high(got[0], got[1], got[2])
        n_extra_high += 1

    best_term = None
    for br in range(12):
        res0 = combo_hmr_batched_cczif(base, live, H_full, max_cost=0.0, seed=seed + 37 * br)
        if res0 is not None:
            end0, _ = res0
            if best_term is None or float(br) < best_term[0]:
                best_term = (float(br), list(e.ops), set(e.free), dict(e.stats), end0)
            break
        if max_ccz > 0:
            rem_cap = min(float(max_ccz) * 0.5, (best_term[0] - br - 1e-6) if best_term is not None else 4.0)
            if rem_cap >= 0.5:
                resc = combo_hmr_batched_cczif(
                    base, live, H_full, max_cost=rem_cap,
                    max_pair_tries=1600 if use_batched_cczif else 320,
                    seed=seed + 37 * br, enable_batching=use_batched_cczif,
                )
                if resc is not None:
                    endc, c_extra = resc
                    if best_term is None or br + c_extra < best_term[0] - 1e-9:
                        best_term = (br + c_extra, list(e.ops), set(e.free), dict(e.stats), endc)
                    if c_extra < 1.0 - 1e-9:
                        break
        if best_term is not None and br + 1 >= best_term[0] - 1e-9:
            break
        if not e.free:
            release_high(anchors_steer)
        B_s = d._lookup({qw: v & mask_steer for qw, v in live.items()})
        known = list(base.values())[1:]
        for a_s in anchors_steer:
            sol_a = d._solve(B_s, a_s)
            if sol_a is not None:
                known.append(dot(sol_a, live))
        B_f = d._lookup(live)
        for _ in range(512):
            u = dot(int(rng.integers(1, 1 << min(len(known), 30))), known)
            v = dot(int(rng.integers(1, 1 << min(len(known), 30))), known)
            z = u & v
            if d._solve(B_f, z) is None:
                wa = d._solve(B_f, u)
                wb = d._solve(B_f, v)
                if wa is not None and wb is not None:
                    break
        else:
            break
        t = e.alloc()
        e.gate(wa, wb, 1 << t, "terminal")
        live[t] = z
        anchors_steer.append(z & mask_steer)

    assert best_term is not None
    _, e.ops, e.free, e.stats, end = best_term
    emit_hmr_events_v153(e, end)

    adds = {}
    for i, xh in enumerate(high):
        for jb in each(pure.solve(xh)):
            adds[jb] = adds.get(jb, 0) ^ (1 << i)
    for jb in sorted(adds, reverse=True):
        pos, qw = birth[jb]
        e.ops[pos:pos] = broadcast_153(1 << qw, adds[jb], ns=ns)

    for qt, um, vm in reversed(sign_high_nodes):
        qtmp = e.alloc()
        e.ops.extend([("CX", qt, qtmp), ("CX", qtmp, qt)])
        e.undo(qtmp, um, vm)
    e.ops.extend(reversed(word_cx_ops))
    assert len(e.free) == 128 - e.public

    raw = serialize_ops(e.ops, j=5, ns=ns)
    tstat = analyze_toffoli_expectation(e.ops)
    meta = dict(
        engine="cache89_soft_159",
        A=A, ns=ns, H=H_full, H_eff=H_eff, t_regime=t_regime,
        rank_m8=orig_rank, dt_used=dt_used, writes=W_cnt,
        n_base=n_base, stalls=stalls,
        components=dict(e.stats),
        ccx=tstat["ccx"], ccz_if=tstat["ccz_total"], ccz_batched_ks=tstat["ccz_batched_ks"],
        expected_one_way=float(tstat["expected_one_way"]),
        mode=vmode, zero_rels=zero_masks,
        seconds=round(time.monotonic() - t0, 2),
        peak_rss_mb=round(g.peak_rss_bytes() / 1e6, 2),
    )
    return raw, meta, vmode


def compile_balanced47_soft_159(
    prev: np.ndarray,
    nxt: np.ndarray,
    *,
    mode: str = "auto",
    seed: int = 159,
    max_ccz: int = 6,
    use_batched_cczif: bool = True,
) -> tuple[bytes, dict, str]:
    """`#150` Balanced 3-Stage `4|7` Soft-Leader Compiler (`m in [20..30], L in {12..15}`)
    generalized cleanly across ALL `A in [900..1536]` (`ns in {10, 11}`) via `#153`'s `emit_staged_47_153`!
    """
    t0 = time.monotonic()
    A, j = prev.shape
    ns = (A - 1).bit_length()
    delta = (prev ^ nxt).astype(np.uint8)
    det = detect_invariant_controls_153(prev, nxt, low_bits=4)

    zero_masks: list[int] = []
    planted_masks: list[int] = []
    if mode == "strict":
        vmode = "strict"
    elif mode == "sign":
        assert det["is_zero_carrier"]
        zero_masks = [(1 << (7 * k + 5)) | (1 << (7 * k + 6)) for k in range(j)]
        vmode = "sign"
    elif mode == "planted":
        if det["is_zero_carrier"]:
            zero_masks = [(1 << (7 * k + 5)) | (1 << (7 * k + 6)) for k in range(j)]
        planted_masks = det["planted_high_masks"]
        vmode = "trajectory" if planted_masks else ("sign" if det["is_zero_carrier"] else "strict")
    else:
        if det["planted_high_masks"]:
            if det["is_zero_carrier"]:
                zero_masks = [(1 << (7 * k + 5)) | (1 << (7 * k + 6)) for k in range(j)]
            planted_masks = det["planted_high_masks"]
            vmode = "trajectory"
        elif det["is_zero_carrier"]:
            zero_masks = [(1 << (7 * k + 5)) | (1 << (7 * k + 6)) for k in range(j)]
            vmode = "sign"
        else:
            vmode = "strict"

    all_ctrl = zero_masks + planted_masks
    word_cx_ops, piv_qubits, M_word = synthesize_word_basis_transform(all_ctrl, n_word_bits=7 * j, word_offset=ns)
    borrow_wires = piv_qubits[: len(zero_masks)]
    planted_wires = piv_qubits[len(zero_masks) :]
    dt = pack_bits_35((unpack_bits_35(delta) @ M_word.T) & 1, j=j)
    xp = (unpack_bits_35(prev) @ M_word.T) & 1
    ph = [(qw, pack(xp[::16, qw - ns])) for qw in planted_wires]

    full = contract_general(dt, 4)
    X_full, fan, _, _, act = full
    L = len(act)
    m = len(fan)
    if L not in (12, 13, 14, 15):
        raise ValueError(f"balanced47_soft_159 supports L in 12..15, got L={L}")

    use_t_post = (A % 16 == 1)
    X = X_full[:-1] if use_t_post else X_full

    # Try `#150`'s canonical balanced 3-stage groups (and 2-stage for L=12/13)
    group_menus = {
        15: [G555],
        14: [[[1, 2, 3, 6, 7], [8, 9, 10, 11], [4, 5, 12, 13, 14]], [G555[0], G555[1], [5, 6, 9, 10]]],
        13: [[[1, 2, 3, 6, 7], [4, 5, 12, 13], [8, 9, 10, 11]], [[1, 2, 3, 7, 11], [4, 8, 12, 13], [5, 6, 9, 10]]],
        12: [[[1, 2, 3, 5], [4, 6, 7, 10], [8, 12, 14, 15]], [P66, Q66]],
    }[L]

    best = None
    for gi_m, grp in enumerate(group_menus):
        if any(not set(gs).issubset(set(act)) for gs in grp):
            continue
        ls = [[i for i in gs if i not in (1, 2, 4, 8)] for gs in grp]
        stages = []
        dims = []
        ok = True
        for gi, gs in enumerate(grp):
            basis = [1 << i for i in gs]
            closed = all((a_i | b_i) in act for a_i in gs for b_i in gs)
            top = min(63, m // 2 + len(gs) + 4)
            dts = [dt_i for dt_i in range(top, 0, -1) if (len(gs) * m - dt_i) % 2 == 0]
            sol = solve_block_plane143(
                X[:, gs], fan, dts,
                allowed_masks=None if closed else tuple(act),
                basis_masks=basis, seed=seed + 31 * gi_m + gi, bw=16, tries=4,
            )
            if sol is None:
                ok = False
                break
            stages.append(_mapped_pairs(sol[0], basis))
            dims.append(sol[1])
        if not ok:
            continue
        out = emit_staged_47_153(
            dt, full, stages, ls,
            borrow_wires=borrow_wires, planted_high=ph,
            word_cx_ops=word_cx_ops, gl11_cx_ops=[],
            use_t_post=use_t_post, seed=seed + gi_m,
            max_ccz=max_ccz, use_batched_cczif=use_batched_cczif,
        )
        if out is not None:
            raw, meta = out
            meta["engine"] = "balanced47_soft_159"
            meta["plan_name"] = f"bal47_L{L}_m{m}_g{gi_m}_dt{'_'.join(map(str, dims))}"
            meta["dts"] = dims
            meta["mode"] = vmode
            meta["zero_rels"] = zero_masks
            meta["seconds"] = round(time.monotonic() - t0, 2)
            meta["peak_rss_mb"] = round(g.peak_rss_bytes() / 1e6, 2)
            if best is None or meta["expected_one_way"] < best[0]:
                best = (float(meta["expected_one_way"]), raw, meta)

    assert best is not None, f"balanced47_soft_159 failed for A={A} L={L} m={m}"
    return best[1], best[2], vmode
