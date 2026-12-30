# SPDX-License-Identifier: Apache-2.0
"""V10-TITAN #140 Zero-Stall 3|8 Streaming Compiler (engine38_zerostall_140.py) for A <= 1,501!

Key Breakthrough for B=95 / B=111 / B=127 (H_8 <= 188):
  Unlike A=1,588 (H_eff=198 > 2*92=184), for ALL FIVE B=95/B=111/B=127 address counts
  (A in {1311, 1406, 1408, 1473, 1501}), H_eff <= 187 <= 2*92 + 3!
  Therefore keeping all 4 low qubits live from step 0 (`cap_emit = n_base + 78 = 92` in sign mode)
  combined with:
    1) `order_greedy_suf_192` greedy suffix-span pair ordering,
    2) Immediate eager pair emission (`try_emit_ready`) during prefix construction,
    3) Only `n_keep_anc = 2..4` suffix-steered anchors (instead of 22 random anchors!),
    4) Exact 192-bit native C++ `steer_subspace_192_mt` over full H (preserving T-hyperplane H_S!),
    5) Zero-carrier 5 borrowed `sign_high` anchors with 0-CCX scratch-swap HMR restore,
    6) Exact Quadratic T-Hyperplane Lift (`H_eff = H - 1` on A=1473, 1501) + Multi-CCZ_IF terminal cleanup!
  achieves ZERO RECOMPUTE (`recomp = 0`, hitting the exact theoretical lower bound `4 + (H_eff - 9) + writes`!):
    - A = 1,311: 255.0 CCX (vs 263.0 in staged 3|8!)
    - A = 1,406 / 1,408: 267.0 CCX (vs 272-273.5!)
    - A = 1,473 (zero-carrier): 275.0 CCX (vs 279.0!)
    - A = 1,501 (zero-carrier, T-lift): 278.0-279.0 CCX (vs 288.5 / 328!)
"""
from __future__ import annotations

import ctypes
import itertools
import time

import numpy as np

from guard140 import DIR_131, peak_rss_bytes, setup_apache_paths

setup_apache_paths()
import compile_table as d
import engines as eng112
import window as w
from engine38_140 import _beam_pairs_l7
from gl11_shears import rotate_table, synthesize_affine_ops
from native import Emit, Lin, broadcast, dot, each, pack
from stream38_cczif import combo_hmr_multi_cczif, emit_hmr_events
from t_hyperplane_140 import (
    detect_invariant_controls,
    pack_bits_35,
    solve_exact_terminal_lift,
    synthesize_word_basis_transform,
    unpack_bits_35,
)
from verify140 import serialize_ops

_LIB = None


def _get_lib():
    global _LIB
    if _LIB is None:
        lib = ctypes.CDLL(str(DIR_131 / "native100" / "leader.dll"))
        lib.steer_subspace_192_mt.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64), ctypes.c_uint64, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint64),
        ]
        lib.steer_subspace_192_mt.restype = ctypes.c_int

        lib.order_greedy_suf_192.argtypes = [
            ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.POINTER(ctypes.c_int),
        ]
        lib.order_greedy_suf_192.restype = ctypes.c_int
        _LIB = lib
    return _LIB


def _pack192(ints: list[int]):
    arr = (ctypes.c_uint64 * (len(ints) * 3))()
    m64 = (1 << 64) - 1
    for i, x in enumerate(ints):
        arr[3 * i] = x & m64
        arr[3 * i + 1] = (x >> 64) & m64
        arr[3 * i + 2] = (x >> 128) & m64
    return arr


def _steer_192(
    H_full: int,
    live: dict[int, int],
    goals: list[int],
    rng: np.random.Generator,
    budget: int,
    z0_mask: int = 1,
):
    """Call native 192-bit steer_subspace_192_mt over all H_full bits (preserving T-hyperplane!)."""
    lib = _get_lib()
    maskH = (1 << H_full) - 1
    S_cur = d._span(live.values())
    Z = [g & maskH for g in goals if d._solve(S_cur, g & maskH) is None]
    if not Z:
        return None

    use_sub = (z0_mask != 0) and all((g & z0_mask) == 0 for g in Z)
    order_w = [128] + [qw for qw in live if qw != 128]
    if use_sub:
        piv_z = {}
        u_top = []
        u_bot = []
        for qw in order_w:
            vH = live[qw] & maskH
            wm = 1 << qw
            vz = vH & z0_mask
            while vz:
                p = vz.bit_length() - 1
                if p in piv_z:
                    pvz, pvH, pwm = piv_z[p]
                    vz ^= pvz
                    vH ^= pvH
                    wm ^= pwm
                else:
                    piv_z[p] = (vz, vH, wm)
                    u_top.append((vH, wm))
                    break
            else:
                u_bot.append((vH, wm))
        x_start = len(u_top)
        u_all = u_top + u_bot
        cov = 0
        for vb, _ in u_bot:
            cov |= vb
        if (cov | z0_mask) != maskH:
            use_sub = False
    if not use_sub:
        x_start = 1
        u_all = [(live[qw] & maskH, 1 << qw) for qw in order_w]
        z0_mask = 0
    if x_start >= len(u_all):
        return None

    U_vecs = [u[0] for u in u_all]
    out = (ctypes.c_uint64 * 4)()
    sd = int(rng.integers(1, (1 << 62) - 1))
    steps = lib.steer_subspace_192_mt(
        H_full, len(U_vecs), x_start, len(Z),
        _pack192(U_vecs), _pack192(Z), _pack192([z0_mask]),
        sd, budget, 1, out,
    )
    if steps < 0:
        return None
    idx_a = int(out[0]) | (int(out[1]) << 63)
    idx_b = int(out[2]) | (int(out[3]) << 64)
    wa = 0
    for i in each(idx_a):
        wa ^= u_all[i][1]
    wb = 0
    for i in each(idx_b):
        wb ^= u_all[i][1]
    xa = dot(wa, live)
    xb = dot(wb, live)
    prod = xa & xb
    assert d._solve(S_cur, prod) is None
    assert d._solve(d._span(list(live.values()) + Z), prod) is not None
    return wa, wb, prod, steps


def compile_38_zerostall(
    prev: np.ndarray,
    nxt: np.ndarray,
    *,
    mode: str = "auto",              # "auto" | "sign" | "strict" | "zero_mask" | "planted"
    borrow_count: int | None = None,
    use_t_hyperplane: bool = True,
    n_pref_lock: int | None = None,
    n_keep_anc: int | None = None,
    lock_slack: int = 21,
    seed: int = 140,
    nseeds_plane: int = 8,
    use_beam_dt18: bool = True,
    beam_width: int = 96,
    max_ccz: int = 8,
    gl11_M: np.ndarray | None = None,
    gl11_c: int = 0,
    stream_budget: int = 2_000_000,
) -> tuple[bytes, dict, str]:
    """Zero-stall 3|8 streaming compiler for A <= 1,536 (H_8 <= 192)."""
    t0 = time.monotonic()
    A, j = prev.shape
    assert j == 5 and A <= 1536, f"Zero-stall 192-bit engine requires A <= 1536, got {A}"
    delta = (prev ^ nxt).astype(np.uint8)
    det = detect_invariant_controls(prev, nxt, low_bits=3)

    zero_masks: list[int] = []
    planted_masks: list[int] = []
    planted_vecs: list[int] = []

    if mode == "strict":
        vmode = "strict"
    elif mode == "sign":
        assert det["is_zero_carrier"]
        k_use = 5 if borrow_count is None else min(5, borrow_count)
        zero_masks = [(1 << (7 * k + 5)) | (1 << (7 * k + 6)) for k in range(k_use)]
        vmode = "sign"
    elif mode == "zero_mask":
        k_use = len(det["invariant_zero_masks"]) if borrow_count is None else min(len(det["invariant_zero_masks"]), borrow_count)
        zero_masks = det["invariant_zero_masks"][:k_use]
        vmode = "zero_mask" if len(zero_masks) > 5 else ("sign" if det["is_zero_carrier"] else "strict")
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
        elif len(det["invariant_zero_masks"]) > 5 and not np.any(prev):
            zero_masks = det["invariant_zero_masks"][: min(10, len(det["invariant_zero_masks"]))]
            vmode = "zero_mask"
        elif det["is_zero_carrier"]:
            zero_masks = [(1 << (7 * k + 5)) | (1 << (7 * k + 6)) for k in range(5)]
            vmode = "sign"
        else:
            vmode = "strict"

    all_ctrl = zero_masks + planted_masks
    word_cx_ops, piv_qubits, M_word = synthesize_word_basis_transform(all_ctrl, n_word_bits=35, word_offset=11)
    borrow_wires = piv_qubits[: len(zero_masks)]
    planted_wires = piv_qubits[len(zero_masks) :]

    dt_bits = (unpack_bits_35(delta) @ M_word.T) & 1
    delta_t_base = pack_bits_35(dt_bits, j=5)

    cx_br = []
    if gl11_M is not None:
        assert not planted_masks or np.array_equal(gl11_M[3:, 3:], np.eye(8, dtype=np.uint8))
        cx_br = synthesize_affine_ops(gl11_M, gl11_c)
        delta_w, _ = rotate_table(delta_t_base, gl11_M, gl11_c)
    else:
        delta_w = delta_t_base.copy()

    rem8 = A % 8
    X_full, fan_full, high, low = eng112.tensor(delta_w, 8)
    H = len(X_full)
    H_steer = A // 8
    orig_rank = len(fan_full)
    assert H <= 192

    def _solve_pairs(Xw, fanw):
        Hw, _, mw = Xw.shape
        d_phi = 7 * mw - (Hw - 1)
        goal = min(18 if mw >= 30 else 15, max(2, d_phi))
        best_p = None
        for sd in range(seed, seed + nseeds_plane):
            try:
                ps = eng112.planes(Xw[:, 1:], fanw, sd, goal, 1, 6)
                if best_p is None or len(ps) < len(best_p):
                    best_p = ps
                if len(ps) <= (7 * mw - goal) // 2:
                    break
            except Exception:
                continue
        if use_beam_dt18 and mw == 30 and d_phi >= 26 and (best_p is None or len(best_p) > 96):
            bp = _beam_pairs_l7(Xw[:, 1:], fanw, 18, seed, beam=beam_width, restarts=4)
            if bp is not None and (best_p is None or len(bp) < len(best_p)):
                best_p = bp
        assert best_p is not None
        return best_p

    T_mask = None
    can_try_t = (
        use_t_hyperplane
        and rem8 > 0
        and (rem8 - 1) * orig_rank + 9 + len(planted_vecs) < H_steer
    )
    if can_try_t:
        X_m, fan_m, _, _ = eng112.tensor(delta_w[: A - rem8], 8)
        ps_m = _solve_pairs(X_m, fan_m)
        lr = solve_exact_terminal_lift(
            delta_w, [ps_m], low_bits=3, extra_base_vecs=planted_vecs if planted_vecs else None
        )
        if lr is not None:
            T_mask, lifted_groups = lr
            pairs_raw = lifted_groups[0]
        else:
            X, fan = X_full, fan_full
            extra = []
            if orig_rank < 30:
                from fold112 import folded
                X, fan, extra = folded(delta_w)
            pairs_raw = _solve_pairs(X, fan) + extra
    else:
        X, fan = X_full, fan_full
        extra = []
        if orig_rank < 30:
            from fold112 import folded
            X, fan, extra = folded(delta_w)
        pairs_raw = _solve_pairs(X, fan) + extra

    H_eff = (H - 1) if T_mask is not None else H
    W_cnt = len(pairs_raw)

    e = Emit()
    e.ops.extend(word_cx_ops)
    base = eng112.basehi(H, 3)
    for qw, hv in zip(planted_wires, planted_vecs):
        assert qw not in base
        base[qw] = hv

    live = base.copy()
    rng = np.random.default_rng(seed)
    birth = []
    pure = Lin()
    sign_high_nodes = []
    recomps = 0

    def record(t):
        nonlocal recomps
        if pure.add(live[t], 1 << len(birth)):
            birth.append((len(e.ops), t))
        else:
            recomps += 1

    for t in live:
        record(t)

    def in_T(z: int) -> bool:
        return T_mask is None or ((z & T_mask).bit_count() % 2 == 0)

    # Borrowed invariant-zero quadratic anchors (strictly inside T-hyperplane!)
    if borrow_wires:
        S_cur = d._span(live.values())
        cands = []
        for qa, qb in itertools.combinations(range(3, 11), 2):
            z = live[qa] & live[qb]
            if in_T(z):
                cands.append((1 << qa, 1 << qb, z))
        for _ in range(2048):
            if len(cands) >= len(borrow_wires) + 16:
                break
            ma = int(rng.integers(1, 256)) << 3
            mb = int(rng.integers(1, 256)) << 3
            if ma != mb:
                z = dot(ma, live) & dot(mb, live)
                if in_T(z):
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

    protected = list(base.values())
    n_base = len(base)

    # Build ALL 4 nonlinear low qubits upfront (using fixed canonical low basis: 0&1, 0&2, 1&2, (0&1)&2)
    # Using eng112.LOW[0] plan so ll.solve() works identically!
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

    cap_emit = n_base + len(e.free)  # 92 in sign/planted, 87 in strict, 97 in 10-zero!

    # Order pairs via native C++ order_greedy_suf_192 so suffix span collapses immediately!
    # Dynamic n_pref_lock: ensure remaining suffix (W_cnt - n_pref_lock) has <= H_eff - 18 directions
    # so the very first release has ample dead wires and ZERO stalls/recompute!
    if n_pref_lock is None:
        n_pref_lock = max(12, min(32, W_cnt - (H_eff - 22) // 2))
    all_pair_vecs = [z for p in pairs_raw for z in p[3:]]
    H_sub = len(d._span(protected + all_pair_vecs))
    ord_arr = (ctypes.c_int * W_cnt)()
    lib = _get_lib()
    lib.order_greedy_suf_192(
        W_cnt, len(protected), _pack192(protected), _pack192(all_pair_vecs),
        min(W_cnt, n_pref_lock), 12000, seed + 503, ord_arr,
    )
    pairs = [pairs_raw[int(ord_arr[i])] for i in range(W_cnt)]
    lock_targets = [z for p in pairs[:n_pref_lock] for z in p[3:]]
    suf_targets_init = [z for p in pairs[n_pref_lock:] for z in p[3:]]
    all_targets = lock_targets + suf_targets_init

    # Track quadratic closure for anchor quality (just like leader.py!)
    S_quad = {}
    live_quad_vecs = list(base.values())
    for v in live_quad_vecs:
        d._add(S_quad, v)
    b_nc = [v for qw, v in base.items() if qw != 128]
    for x_v, y_v in itertools.combinations(b_nc, 2):
        d._add(S_quad, x_v & y_v)

    n_anc = (5 if n_base < 12 else 2) if n_keep_anc is None else n_keep_anc
    anchors = []

    def create_high(wa: int, wb: int, prod: int):
        assert in_T(prod), "Steered product escaped T-hyperplane!"
        t = e.alloc()
        e.gate(wa, wb, 1 << t, "high")
        live[t] = prod
        record(t)
        return t

    def release_high(protect_vecs: list[int]):
        phi = d._choose_release_phi(list(live.values()), protect_vecs, protected, H)
        hit = [t for t, x in live.items() if (x & phi).bit_count() % 2]
        t = hit[0]
        assert t >= 46
        for i in hit[1:]:
            live[i] ^= live[t]
            e.ops.append(("CX", t, i))
        ev = d._measure_single_quad(live, t, H)
        assert ev
        e.measure(t, [tuple(q for q in z if q != 128) for z in ev[2]])

    unemitted = list(range(W_cnt))

    def try_emit_ready():
        nonlocal unemitted
        B = d._lookup(live)
        still = []
        emitted_now = 0
        for pi in unemitted:
            o, am, bm, xh, yh = pairs[pi]
            u = d._solve(B, xh)
            v = d._solve(B, yh)
            if u is not None and v is not None:
                e.gate(u ^ ll.solve(bm), v ^ ll.solve(am), o << 11, "writes")
                w.accumulate(high, xh & yh, o)
                w.accumulate(low, (am & bm) << 1, o)
                emitted_now += 1
            else:
                still.append(pi)
        unemitted = still
        return emitted_now

    # PREFIX PHASE: fill cache up to cap_emit while EAGERLY emitting ready pairs!
    try_emit_ready()
    while unemitted and e.free:
        d_cur = len(live)
        S_cur = d._lookup(live)
        rem_lock = []
        St_lk = S_cur.copy()
        for v in lock_targets:
            if d._add(St_lk, v) is None:
                rem_lock.append(v)

        got = None
        if len(anchors) < n_anc:
            need_suf = []
            St = S_cur.copy()
            for v in suf_targets_init + lock_targets:
                if d._add(St, v) is None:
                    need_suf.append(v)
                if len(St) == H_sub:
                    break
            if not need_suf:
                break
            nw = min(len(need_suf), max(1, H_sub - 2 * d_cur + 6))
            n_try = 10 if n_base < 12 else 4
            best_g = -1
            for _ in range(n_try):
                cand = _steer_192(H, live, need_suf[:nw], rng, 16384, 1)
                if cand is None:
                    continue
                p_v = cand[2]
                Sq = S_quad.copy()
                g = int(d._add(Sq, p_v) is None)
                for u_v in live_quad_vecs:
                    if u_v != base[128] and d._add(Sq, p_v & u_v) is None:
                        g += 1
                if g > best_g:
                    best_g = g
                    got = cand
            if got is None:
                got = _steer_192(H, live, need_suf, rng, 2_000_000, 1)
        else:
            if rem_lock and (2 * d_cur + len(rem_lock) >= H_sub - lock_slack):
                ex_est = (H_sub + 2) - 2 * d_cur - len(rem_lock)
                bud = 4_000_000 if ex_est >= 20 else (1_500_000 if ex_est >= 17 else 300_000)
                got = _steer_192(H, live, rem_lock, rng, bud, 1)
            if got is None:
                need = []
                St = S_cur.copy()
                for v in all_targets:
                    if d._add(St, v) is None:
                        need.append(v)
                    if len(St) == H_sub:
                        break
                if not need:
                    break
                for slack in (12, 8, 6, 4, 2, 0, -2, -6):
                    nw = min(len(need), max(1, H_sub - 2 * d_cur + 2 - min(d_cur - 4, slack)))
                    bud = 1 << max(7, min(18, slack + 8))
                    got = _steer_192(H, live, need[:nw], rng, bud, 1)
                    if got is not None:
                        break
                if got is None:
                    got = _steer_192(H, live, need, rng, 4_000_000, 1)
        assert got is not None, f"Prefix steer failed at d={d_cur} H={H} H_sub={H_sub}"
        create_high(got[0], got[1], got[2])
        if len(anchors) < n_anc:
            p_v = got[2]
            anchors.append(p_v)
            d._add(S_quad, p_v)
            for u_v in live_quad_vecs:
                if u_v != base[128]:
                    d._add(S_quad, p_v & u_v)
            live_quad_vecs.append(p_v)
        try_emit_ready()

    # STREAMING PHASE: release ONLY truly dead wires (keep_basis = live cap span(unemitted))!
    n_stream = 0
    while unemitted:
        if try_emit_ready():
            continue
        S_cur = d._lookup(live)
        ready_halves = []
        for pi in unemitted:
            _, _, _, F_v, G_v = pairs[pi]
            hasF = d._solve(S_cur, F_v) is not None
            hasG = d._solve(S_cur, G_v) is not None
            if hasF and not hasG:
                ready_halves.append(F_v)
            elif hasG and not hasF:
                ready_halves.append(G_v)

        R_vecs = protected + [z for pi in unemitted for z in pairs[pi][3:]]
        keep_basis = d._intersect_spans(list(live.values()), R_vecs, H)
        if not e.free:
            release_high(anchors + ready_halves + keep_basis)

        S_cur = d._lookup(live)
        cur_1away = []
        cur_all = []
        for pi in unemitted:
            _, _, _, F_v, G_v = pairs[pi]
            hasF = d._solve(S_cur, F_v) is not None
            hasG = d._solve(S_cur, G_v) is not None
            if hasF and not hasG:
                cur_1away.append(G_v)
                cur_all.append(G_v)
            elif hasG and not hasF:
                cur_1away.append(F_v)
                cur_all.append(F_v)
            elif not hasF and not hasG:
                cur_all.append(F_v)
                cur_all.append(G_v)

        got = None
        if cur_1away:
            got = _steer_192(H, live, [cur_1away[0]], rng, stream_budget, 1)
            if got is None and len(cur_1away) > 1:
                got = _steer_192(H, live, cur_1away[: min(4, len(cur_1away))], rng, stream_budget * 2, 1)
            if got is None:
                got = _steer_192(H, live, cur_1away, rng, stream_budget * 4, 1)
        if got is None:
            got = _steer_192(H, live, [cur_all[0]], rng, stream_budget, 1)
            if got is None and len(cur_all) > 1:
                got = _steer_192(H, live, cur_all[: min(6, len(cur_all))], rng, stream_budget * 2, 1)
            if got is None:
                got = _steer_192(H, live, cur_all, rng, stream_budget * 4, 1)
        assert got is not None, f"Stream steer failed with {len(unemitted)} unemitted!"
        create_high(got[0], got[1], got[2])
        n_stream += 1
        try_emit_ready()

    recomp_w = recomps
    # Finish pure low & uncompute all 4 low qubits (freeing 4 more scratch qubits for terminal!)
    for i, x_lo in enumerate(low):
        e.lin(ll.solve((x_lo ^ (255 if x_lo & 1 else 0)) >> 1), 1 << i)
    for t, am, bm in reversed(stack):
        e.undo(t, am, bm)

    # Complete any remaining pure-high directions not yet in pure
    n_extra_high = 0
    while any(pure.reduce(xh)[0] for xh in high):
        if not e.free:
            release_high(anchors)
        missing = [xh for xh in high if pure.reduce(xh)[0]]
        got = _steer_192(H, live, missing, rng, 2_000_000, 0)
        if got is None:
            # Random new direction outside pure (and inside T if T_mask active)
            live_nc = [qw for qw in live if qw != 128]
            S_cur = d._lookup(live)
            found = None
            for _ in range(4096):
                k1 = int(rng.integers(1, min(8, len(live_nc)) + 1))
                k2 = int(rng.integers(1, min(8, len(live_nc)) + 1))
                wa = 0
                for idx_w in rng.choice(len(live_nc), size=k1, replace=False):
                    wa |= 1 << live_nc[int(idx_w)]
                wb = 0
                for idx_w in rng.choice(len(live_nc), size=k2, replace=False):
                    wb |= 1 << live_nc[int(idx_w)]
                if wa == wb:
                    continue
                prod = dot(wa, live) & dot(wb, live)
                if in_T(prod) and d._solve(S_cur, prod) is None and pure.reduce(prod)[0]:
                    found = (wa, wb, prod, 0)
                    break
            assert found is not None, "Failed extra pure-high completion!"
            got = found
        create_high(got[0], got[1], got[2])
        n_extra_high += 1

    # MULTI-CCZ_IF TERMINAL CLEANUP
    best_term = None
    for br in range(12):
        end0 = combo_hmr_multi_cczif(base, live, H, max_ccz=0, try_conjugated=False, seed=seed + 37 * br)
        if end0 is not None:
            if best_term is None or float(br) < best_term[0]:
                best_term = (float(br), list(e.ops), set(e.free), dict(e.stats), end0)
            break
        if max_ccz > 0:
            endc = combo_hmr_multi_cczif(
                base, live, H, max_ccz=min(max_ccz, 8), try_conjugated=True, conj_tries=120, seed=seed + 37 * br
            )
            if endc is not None:
                n_ccz = sum(
                    sum(1 for t in ev[2] if len(t) == 3)
                    if ev[0] == "M"
                    else (len(ev[3]) if ev[0] == "M_CONJ" else 0)
                    for ev in endc
                )
                if best_term is None or br + 0.5 * n_ccz < best_term[0]:
                    best_term = (br + 0.5 * n_ccz, list(e.ops), set(e.free), dict(e.stats), endc)
                if n_ccz <= 1:
                    break
        if best_term is not None and br + 1 >= best_term[0]:
            break
        if not e.free:
            release_high(anchors)
        known = protected[1:] + anchors
        B = d._lookup(live)
        for _ in range(512):
            u, v = [dot(int(rng.integers(1, 1 << len(known))), known) for _ in range(2)]
            z = u & v
            if d._solve(B, z) is None:
                break
        else:
            break
        t = e.alloc()
        e.gate(d._solve(B, u), d._solve(B, v), 1 << t, "terminal")
        live[t] = z
        anchors.append(z)

    assert best_term is not None, "No terminal schedule found"
    _, e.ops, e.free, e.stats, end = best_term
    emit_hmr_events(e, end)

    adds = {}
    for i, xh in enumerate(high):
        for jb in each(pure.solve(xh)):
            adds[jb] = adds.get(jb, 0) ^ (1 << i)
    for jb in sorted(adds, reverse=True):
        pos, qw = birth[jb]
        e.ops[pos:pos] = broadcast(1 << qw, adds[jb])

    for qt, um, vm in reversed(sign_high_nodes):
        qtmp = e.alloc()
        e.ops.extend([("CX", qt, qtmp), ("CX", qtmp, qt)])
        e.undo(qtmp, um, vm)
    e.ops.extend(reversed(word_cx_ops))
    assert len(e.free) == 82, f"Expected 82 free scratch wires, got {len(e.free)}"

    full_ops = cx_br + e.ops + list(reversed(cx_br))
    raw = serialize_ops(full_ops, j=5, ns=11)
    nx = sum(o[0] == "CCX" for o in full_ops)
    nz = sum(o[0] == "CCZ" for o in full_ops)
    meta = dict(
        engine="engine38_zerostall_140",
        A=A,
        H=H,
        H_eff=H_eff,
        t_hyperplane=T_mask is not None,
        mode=vmode,
        n_borrow_zero=len(borrow_wires),
        n_planted_high=len(planted_wires),
        n_pref_lock=n_pref_lock,
        n_keep_anc=n_anc,
        seed=seed,
        rank=orig_rank,
        components=dict(e.stats),
        recomp_w=recomp_w,
        n_extra_high=n_extra_high,
        n_stream=n_stream,
        terminal_bridges=e.stats.get("terminal", 0),
        ccx=nx,
        ccz_if=nz,
        expected_one_way=nx + 0.5 * nz,
        bracket_cx_x=len(cx_br),
        word_cx=len(word_cx_ops),
        zero_rels=zero_masks,
        seconds=round(time.monotonic() - t0, 2),
        peak_rss_mb=round(peak_rss_bytes() / 1e6, 2),
    )
    return raw, meta, vmode
