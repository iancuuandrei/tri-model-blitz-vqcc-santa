#!/usr/bin/env python3
"""
end_ring26.py — Clean-from-source Apache-2.0 26-slot cyclic reflection ring endpoint
for VQCC invsqrt (26 slot rotations + 7 tunable wrap features + Clifford/T wraps 7,8,9 = 33 rotations).

Algorithmic lineage:
  - 5-stage cyclic reflection walk ("walk8" ring router, Syed Asad Ali, Apache-2.0)
  - Path-local held-CSWAP packing, const-lane / early-lane / last-one optimizations,
    and quadratic ENC/THR wrap forms (Danish Ali / ThemBones, manwithacat, Apache-2.0)

Self-test: python end_ring26.py
"""
from __future__ import annotations

import contextlib
import numpy as np
from kit import Circ, Sim, MASK64

N_RING = 26
ONE_TURN = 1 << 64
# Optimal 5-stage reflection ring for N=26 (p-free affine controls over f0..f3)
CENTRES_26 = (2, 6, 24, 0, 25)
CONTROLS_26 = ((0, 4), (8,), (0, 2, 4, 8), (0, 1, 2), (0, 1))  # bitmask terms: 0=const1, 1=f0, 2=f1, 4=f2, 8=f3
SLOTS_26 = [(p + 21) % N_RING for p in range(N_RING)]          # L[p] = ring pos of slot p
POS_SLOT_26 = {SLOTS_26[p]: p for p in range(N_RING)}

# Quadratic forms for wrap features j=0..8 (and helper p = f1 & (f2 ^ f3))
# ENC[j] directly computes [k >= j+1] & s; THR[t] computes [k >= t]
ENC = {
    0: ([("f1 f2 f3 p", "s f0")], "f0", 0),
    1: ([("f1 f2 f3 p", "s")], "", 0),
    2: ([("f0", "f1 p"), ("f2 f3", "s")], "", 0),
    3: ([("f2 f3", "s")], "", 0),
    6: ([("f0", "p"), ("f3", "s")], "", 0),
    7: ([("f3", "s")], "", 0),
}
THR = {
    5: ([("f0 f1", "f2 p")], "f3 p", 0),
    6: ([("f1", "f2")], "f3", 0),
    9: ([("f0 f1", "f3")], "", 0),
}
P_FORM = ([("f1", "f2 f3")], "", 0)
HELP_DEMAND = {0: 1, 1: 1, 2: 1, 3: 1, 4: 2, 5: 2, 6: 1, 7: 1, 8: 1}


def _pairs(c: int, N: int = N_RING) -> list[tuple[int, int]]:
    return [(x, (c - x) % N) for x in range(N) if x < (c - x) % N]


def _walk_order(c3: int = 0, c4: int = 25, N: int = N_RING) -> list[int]:
    s3 = lambda x: (c3 - x) % N
    s4 = lambda x: (c4 - x) % N
    start = max(x for x in range(N) if s3(x) == x)
    order, x, seen = [], start, set()
    while x not in seen:
        seen.add(x)
        order.append(x)
        y = s4(x)
        if y in seen:
            break
        seen.add(y)
        order.append(y)
        x = s3(y)
    assert len(order) == N
    return order


def _closure_windows(centres, order, N=N_RING):
    vis = {x: i for i, x in enumerate(order)}
    out = {}
    for s, cc in enumerate(centres):
        for pr in _pairs(cc, N):
            cone = set(pr)
            for t in range(s + 1, len(centres)):
                c2 = centres[t]
                cone |= {(c2 - x) % N for x in cone}
            ts = [vis[x] for x in cone]
            out[(s, pr)] = (min(ts), max(ts))
    return out


def _pack_held(win, base, cap):
    free = [cap - d for d in base]
    if min(free) < 0:
        return -1, []
    held = []
    for key in sorted(win, key=lambda kk: (win[kk][1], win[kk][0])):
        a, b = win[key]
        if all(free[t] > 0 for t in range(a, b + 1)):
            for t in range(a, b + 1):
                free[t] -= 1
            held.append(key)
    return len(held), held


class _LanePool:
    def __init__(self, c: Circ, spares: list[int], cap: int):
        self.c = c
        self.spare = list(spares)
        self.spare_ids = set(spares)
        self.cap = cap
        self.used = 0
        self.peak = 0

    def get(self) -> int:
        self.used += 1
        if self.used > self.peak:
            self.peak = self.used
        assert self.used <= self.cap, f"END lane overflow: used={self.used} > cap={self.cap}"
        if self.spare:
            return self.spare.pop()
        return self.c.alloc(1)[0]

    def put(self, q: int) -> None:
        self.used -= 1
        if q in self.spare_ids:
            self.spare.append(q)
        else:
            self.c.free_([q])


def emit_ring26(
    c: Circ,
    word: list[int],
    flags: list[int],
    slot_ang: list[int] | None = None,
    wrap_ang: list[int] | None = None,
    cap: int | None = None,
    spares: list[int] = (),
    const_one: bool = True,
    const_lane: bool = True,
    const_early: bool = True,
    retire: list[tuple[int, callable]] = (),
) -> dict:
    """
    Emit 26-slot cyclic reflection ring endpoint.
      word: 26 wires [w0..w25], where w25 holds constant 1 if const_one=True (else 0, X'd here).
      flags: 4 wires [f0, f1, f2, f3] holding k in 0..10.
      slot_ang: 26 uint64 angle numerators (units 2^-64 turns); default ideal 2^(p+28).
      wrap_ang: 7 uint64 angle numerators for wraps p=0..6; wraps 7,8,9 are fixed T,S,Z (2^61,2^62,2^63).
      cap: lane capacity (default = len(spares) + len(retire) + c.avail()).
      retire: list of (wire, rebuild_fn(c, wire)) pairs X-measured before END and rebuilt after!
    Returns dict with toffolis, peak_lanes, zps=[(op_idx, kind, idx, angle), ...].
    """
    assert len(word) == 26 and len(flags) == 4
    if slot_ang is None:
        slot_ang = [1 << (p + 28) for p in range(26)]
    if wrap_ang is None:
        wrap_ang = [((1 << (p + 54)) - (1 << (p + 28))) & MASK64 for p in range(7)]
    assert len(slot_ang) == 26 and len(wrap_ang) == 7

    t0 = c.toffolis_exp()

    # Retire extra wires (e.g., v6 bits!) as temporary END lanes
    ret_mbits = []
    ret_wires = []
    for wq, _rb in retire:
        ret_mbits.append(c.hmr(wq))
        ret_wires.append(wq)

    all_spares = list(spares) + ret_wires
    if cap is None:
        cap = len(all_spares) + c.avail()

    order = _walk_order(CENTRES_26[3], CENTRES_26[4], N_RING)
    win = _closure_windows(CENTRES_26, order, N_RING)
    vis = {x: i for i, x in enumerate(order)}
    const_pos = 25  # token 25 sits at ring position 25 (stride = 1)

    # Fixed demand per walk step t
    # If cap <= 2, compute THR[5] (j=4, t=24) without keeping p alive past t=23!
    p_feats = [0, 1, 2, 6] if cap <= 2 else [0, 1, 2, 4, 6]
    base = [0] * N_RING
    for j in range(9):
        base[vis[SLOTS_26[j]]] += HELP_DEMAND[j]
    p_on = min(vis[SLOTS_26[j]] for j in p_feats)
    p_off = max(vis[SLOTS_26[j]] for j in p_feats)
    for t in range(p_on, p_off + 1):
        base[t] += 1

    # const_lane: after const_pos's last pair, w[25] is back home holding constant 1, untouched!
    t_cl = 1 + max(win[key][1] for key in win if const_pos in key[1])
    if const_lane and t_cl < N_RING:
        base_eff = [b - (1 if t >= t_cl else 0) for t, b in enumerate(base)]
    else:
        t_cl = None
        base_eff = list(base)

    nh, held_list = _pack_held(win, base_eff, cap)
    assert nh >= 0, f"END ring26 cannot fit in cap={cap} lanes (min base={max(base_eff)})"
    held = set(held_list)

    # const_early: before const_pos's first pair, lend w[25] (X'd to 0) for non-overlapping early pairs!
    early = set()
    t_first = None
    if const_early and const_one:
        t_first = min(win[key][0] for key in win if const_pos in key[1])
        busy = -1
        for key in sorted(win, key=lambda kk: (win[kk][1], win[kk][0])):
            a_, b_ = win[key]
            if key in held or b_ >= t_first or a_ <= busy:
                continue
            early.add(key)
            busy = b_
        if not early:
            t_first = None

    # last_one trick: last non-held pair touching const_pos replaces closing CSWAP with HMR+CZ!
    cands_one = [key for key in win if const_pos in key[1] and key not in held and key not in early]
    last_one = max(cands_one, key=lambda kk: (win[kk][1], -kk[0])) if cands_one else None

    w = list(word)
    lanes = _LanePool(c, all_spares, cap)
    var = dict(f0=flags[0], f1=flags[1], f2=flags[2], f3=flags[3], p=None)
    vlist = list(flags) + [None]

    @contextlib.contextmanager
    def affine(terms):
        lin = [t.bit_length() - 1 for t in terms if t]
        piv = vlist[lin[0]]
        for i in lin[1:]:
            c.cx(vlist[i], piv)
        if 0 in terms:
            c.x(piv)
        try:
            yield piv
        finally:
            if 0 in terms:
                c.x(piv)
            for i in reversed(lin[1:]):
                c.cx(vlist[i], piv)

    def _wires(names, s=None):
        return [s if nm == "s" else var[nm] for nm in names.split()]

    def _pair(A_w, B_w):
        A_w = list(dict.fromkeys(A_w))
        B_w = list(dict.fromkeys(B_w))
        ops = []
        a = A_w[0]
        for ww in A_w[1:]:
            c.cx(ww, a)
            ops.append((ww, a))
        T = set(B_w) - {a}
        if a in B_w:
            T ^= set(A_w) - {a}
            T.add(a)
        cand = sorted(T - {a})
        assert cand, "Degenerate product in END form"
        bp = cand[0]
        for ww in sorted(T - {bp}):
            c.cx(ww, bp)
            ops.append((ww, bp))
        return a, bp, ops

    def form_into(form, h, s=None):
        prods, lin, const = form
        for A_s, B_s in prods:
            a, b, ops = _pair(_wires(A_s, s), _wires(B_s, s))
            c.ccx(a, b, h)
            for cc, tt in reversed(ops):
                c.cx(cc, tt)
        for ww in _wires(lin, s):
            c.cx(ww, h)
        if const:
            c.x(h)

    def form_erase(form, h, s=None):
        prods, lin, const = form
        m = c.hmr(h)
        for A_s, B_s in prods:
            a, b, ops = _pair(_wires(A_s, s), _wires(B_s, s))
            c.cz(a, b, cond=m)
            for cc, tt in reversed(ops):
                c.cx(cc, tt)
        for ww in _wires(lin, s):
            c.z(ww, cond=m)
        if const:
            c.neg(cond=m)

    def hold_pair(s_idx, i, j):
        a, b = w[i], w[j]
        anc = lanes.get()
        with affine(CONTROLS_26[s_idx]) as ctl:
            c.cx(a, b)
            c.ccx(ctl, b, anc)
            c.cx(a, b)
        c.cx(anc, a)
        c.cx(anc, b)
        return anc

    def release_pair(s_idx, i, j, anc):
        a, b = w[i], w[j]
        c.cx(anc, a)
        c.cx(anc, b)
        m = c.hmr(anc)
        with affine(CONTROLS_26[s_idx]) as ctl:
            c.cz(ctl, a, cond=m)
            c.cz(ctl, b, cond=m)
        lanes.put(anc)

    def open_pair(s_idx, pr):
        if (s_idx, pr) in early:
            sp0 = list(lanes.spare)
            lanes.spare = [w[const_pos]]
            lanes.cap += 1
            anc = hold_pair(s_idx, *pr)
            assert anc == w[const_pos]
            lanes.spare = sp0
            return anc
        if (s_idx, pr) in held:
            return hold_pair(s_idx, *pr)
        with affine(CONTROLS_26[s_idx]) as ctl:
            c.cswap(ctl, w[pr[0]], w[pr[1]])
        return None

    def close_pair(s_idx, pr, anc):
        if (s_idx, pr) in early:
            release_pair(s_idx, *pr, anc)
            lanes.spare.remove(w[const_pos])
            lanes.cap -= 1
            return
        if anc is not None:
            release_pair(s_idx, *pr, anc)
            return
        if (s_idx, pr) == last_one:
            x_w = w[pr[0] if pr[1] == const_pos else pr[1]]
            one_w = w[const_pos]
            with affine(CONTROLS_26[s_idx]) as ctl:
                c.cx(one_w, x_w)
                c.x(one_w)
                m = c.hmr(one_w)
                c.cz(ctl, x_w, cond=m)
                c.x(one_w)
                c.cx(one_w, x_w)
            return
        with affine(CONTROLS_26[s_idx]) as ctl:
            c.cswap(ctl, w[pr[0]], w[pr[1]])

    zlog = []

    def do_feature(j, s_w):
        if j in ENC:
            h = lanes.get()
            form_into(ENC[j], h, s_w)
            ang = wrap_ang[j] if j <= 6 else (ONE_TURN // 8)
            oi = c.zp(h, ang)
            if j <= 6:
                zlog.append((oi, "feat", j, ang & MASK64))
            else:
                zlog.append((oi, "fixT", j, ang & MASK64))
            form_erase(ENC[j], h, s_w)
            lanes.put(h)
            return
        t = j + 1
        if t == 5 and var["p"] is None:
            # p-free THR[5] = [k >= 5] = f3 ^ (f2 & (f0 | f1)) using only 2 lanes (q, h)!
            q = lanes.get()
            h = lanes.get()
            f0, f1, f2, f3 = flags
            # Compute h = f0 | f1 = 1 ^ (~f0 & ~f1), q = f3 ^ (f2 & h), erase h!
            c.x(f0); c.x(f1)
            c.and_compute(f0, f1, h)
            c.x(h)
            c.ccx(f2, h, q)
            c.cx(f3, q)
            c.x(h)
            c.and_erase(f0, f1, h, free=False)
            c.x(f1); c.x(f0)
            # Apply wrap 4 rotation on q & s_w via h!
            c.ccx(q, s_w, h)
            oi = c.zp(h, wrap_ang[j])
            zlog.append((oi, "feat", j, wrap_ang[j] & MASK64))
            m = c.hmr(h)
            c.cz(q, s_w, cond=m)
            # Erase q via HMR(q) + phase repayment using h = ~f0 & ~f1 (conditioned on mq: 0.5 Tof!)
            mq = c.hmr(q)
            c.z(f3, cond=mq)
            c.x(f0); c.x(f1)
            c.cand_compute(f0, f1, h, cond=mq)
            c.x(h)
            c.cz(f2, h, cond=mq)
            c.x(h)
            c.cand_erase(f0, f1, h, cond=mq)
            c.x(f1); c.x(f0)
            lanes.put(h)
            lanes.put(q)
            return
        q = lanes.get()
        form_into(THR[t], q)
        if j <= 6:
            h = lanes.get()
            c.ccx(q, s_w, h)
            oi = c.zp(h, wrap_ang[j])
            zlog.append((oi, "feat", j, wrap_ang[j] & MASK64))
            m = c.hmr(h)
            c.cz(q, s_w, cond=m)
            lanes.put(h)
        else:
            # j = 8: S gate (1/4 turn) on q & s_w = controlled-S = 3 T-gates (0 Toffolis!)
            # Actually: exp(i pi/2 * q * s) = T(q) T(s) CX(q, s) Tdg(s) CX(q, s) — wait:
            # 3 T gates = 0.75 Tof-eq! Compare vs 1 CCX + S + HMR+CZ = 1.0 Tof-eq! 3 T saves 0.25 Tof-eq!
            T8 = ONE_TURN // 8
            c.zp(q, T8)
            c.zp(s_w, T8)
            c.cx(q, s_w)
            c.zp(s_w, (-T8) & MASK64)
            c.cx(q, s_w)
        form_erase(THR[t], q)
        lanes.put(q)

    # Schedule opens and closes
    opens, closes = {}, {}
    for key, (a_, b_) in win.items():
        opens.setdefault(a_, []).append(key)
        closes.setdefault(b_, []).append(key)

    if not const_one:
        c.x(w[const_pos])
    if t_first is not None:
        c.x(w[const_pos])
        lanes.spare_ids.add(w[const_pos])

    live = {}
    pw = None
    for t in range(N_RING):
        if t_first is not None and t == t_first:
            lanes.spare_ids.discard(w[const_pos])
            c.x(w[const_pos])
        if t_cl is not None and t == t_cl:
            c.x(w[const_pos])
            lanes.cap += 1
            lanes.spare.append(w[const_pos])
            lanes.spare_ids.add(w[const_pos])
        if t == p_on:
            pw = lanes.get()
            form_into(P_FORM, pw)
            var["p"] = pw
            vlist[4] = pw
        for key in sorted(opens.get(t, []), key=lambda kk: kk[0]):
            live[key] = open_pair(*key)
        x_pos = order[t]
        p_slot = POS_SLOT_26[x_pos]
        oi = c.zp(w[x_pos], slot_ang[p_slot])
        zlog.append((oi, "slot", p_slot, slot_ang[p_slot] & MASK64))
        if p_slot <= 8:
            do_feature(p_slot, w[x_pos])
        for key in sorted(closes.get(t, []), key=lambda kk: -kk[0]):
            close_pair(*key, live.pop(key))
        if t == p_off:
            form_erase(P_FORM, pw)
            var["p"] = None
            vlist[4] = None
            lanes.put(pw)
    assert not live

    if t_cl is not None:
        lanes.spare.remove(w[const_pos])
        lanes.cap -= 1
        lanes.spare_ids.discard(w[const_pos])
        c.x(w[const_pos])

    # Feature j = 9 (k == 10, Z gate on const_token = 1): CZ(f1, f3) (0 Toffolis, 0 T!)
    c.cz(flags[1], flags[3])

    if not const_one:
        c.x(w[const_pos])

    # Rebuild retired wires (later retired wires sit at |0> and can serve as temps!)
    for idx, ((wq, rb), m) in enumerate(zip(retire, ret_mbits)):
        later = [r_[0] for r_ in retire[idx + 1:]]
        if later:
            c.free_(later)
        rb(c, wq)
        if later:
            c.reclaim(later)
        c.z(wq, cond=m)

    return dict(
        toffolis=c.toffolis_exp() - t0,
        peak_lanes=lanes.peak,
        held=len(held) + len(early),
        zps=zlog,
    )


def _self_test():
    rng = np.random.default_rng(2026)
    N = 1024
    w_vals = rng.integers(0, 1 << 25, N, dtype=np.int64) | (1 << 25)
    k_vals = rng.integers(0, 11, N, dtype=np.int64)
    # Random 64-bit angles
    slot_ang = [int(rng.integers(1, 1 << 60)) << 4 for _ in range(26)]
    wrap_ang = [int(rng.integers(1, 1 << 60)) << 4 for _ in range(7)]

    # Expected phase
    exp_phase = np.zeros(N, dtype=np.uint64)
    for i in range(26):
        bit = ((w_vals >> i) & 1).astype(np.uint64)
        pos = (i + k_vals) % 26
        for p in range(26):
            exp_phase += np.where(pos == p, bit * np.uint64(slot_ang[p]), np.uint64(0))
        wrapped = (i + k_vals) >= 26
        for j in range(10):
            ang = wrap_ang[j] if j <= 6 else (1 << (54 + j))
            exp_phase += np.where(wrapped & (pos == j), bit * np.uint64(ang), np.uint64(0))

    for cap in (2, 3, 4, 5, 6, 7):
        c = Circ(n_fixed=30, cap=30 + cap)
        word = list(range(26))
        flags = list(range(26, 30))
        info = emit_ring26(c, word, flags, slot_ang, wrap_ang, cap=cap, const_one=True)
        sim = Sim(N, c.next, seed=100 + cap)
        sim.set_word(word, w_vals)
        sim.set_word(flags, k_vals)
        sim.run(c.ops)
        assert np.array_equal(sim.get_word(word), w_vals), f"cap={cap}: word corrupted"
        assert np.array_equal(sim.get_word(flags), k_vals), f"cap={cap}: flags corrupted"
        for q in range(30, c.next):
            assert not sim.q[q].any(), f"cap={cap}: dirty ancilla q{q}"
        got_phase = sim.total_phase_u64()
        assert np.array_equal(got_phase, exp_phase), f"cap={cap}: phase mismatch!"
        print(f"END ring26 cap={cap} PASSED ({N} shots, all k=0..10)! "
              f"toffolis={info['toffolis']:.1f}, held={info['held']}, peak_lanes={info['peak_lanes']}", flush=True)


if __name__ == "__main__":
    _self_test()
