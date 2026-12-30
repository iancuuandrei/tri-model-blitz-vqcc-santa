# SPDX-License-Identifier: Apache-2.0
"""V10-TITAN #136 Flagship 4|7 Compiler Engine (engine47_v10.py).

Unifies ALL breakthroughs:
  1) Generalized 0-CCX T-Hyperplane Don't-Care Extension (H_eff: H -> H-1, hi_LB: -1, R: -1)
     for arbitrary A % 16 != 0 (A=1,588 rem=4, A=1,714 rem=2, A=1,501 rem=13, A=1,473 rem=1)!
  2) General Invariant-Zero Ancilla Borrowing (k_zero=5 for zero-carrier B0/followers, up to
     k_zero=10+ on narrower B0) via pure-CX word basis transform + 0-CCX HMR restoration!
  3) Automatic Planted Pure-High Controls (P * x_k = H(h) from #84): injects r_high free base
     wires directly into W.base/W.live at 0 CCX, slashing high CCX by -r_high and eliminating evictions!
  4) Complete L in {15, 14, 13, 12, 10, 8} support:
       - L=15: 8+7_closed, 7+8_closed, 10+5_cczif, 555 (+ linear-basis shifts), cubic, 15_global
       - L=14 (omit {15}, 16-row parity, low=10): 7+7_closed, 5+5+4, 14_global
       - L=13 (omit {14,15}, 8-row parity, low=9): 6+7_closed, 7+6_closed, 13_global
       - L=12 (omit {9,11,13}, low=8): 8+4_closed, 4+8_closed, 6+6, 9+3_cczif, 12_global
       - L=10 (low=6): 7+3_closed, 3+7_closed, 8+2_cczif, 5+5, 6+4, 10_global
       - L=8  (low=4): 8_global, 4+4
  5) Joint High-Bank & Low-Bit 0-CCX GL(11,2) Bijections + Multi-CCZ_IF terminal & low cleanup!
  6) Explicit Tail-Bank h=99 (4-row) peeling mode for direct A/B comparison vs 0-CCX T-Hyperplane!
"""
from __future__ import annotations

import ctypes as ct
import itertools
import random
import time
from functools import lru_cache

import numpy as np

from guard136 import DIR_124, DIR_131, peak_rss_bytes, setup_apache_paths

setup_apache_paths()
import algebra as d
from algebra import Emit, Lin, broadcast, dot, each, pack
from gl11_shears import rotate_table, synthesize_affine_ops
from stream38_cczif import combo_hmr_multi_cczif, emit_hmr_events
from stream47_cczif import low_dag
from t_hyperplane import (
    contract_general,
    detect_invariant_controls,
    pack_bits_35,
    sample_joint_gl11_bijection,
    solve_exact_terminal_lift,
    synthesize_word_basis_transform,
    unpack_bits_35,
)
from verify136 import serialize_ops, signok

CUT47 = ct.CDLL(str(DIR_124 / "stream47.dll")).grow
CUT47.argtypes = [ct.c_char_p, ct.c_int, ct.c_int, ct.c_uint64, ct.c_int, ct.c_void_p]
CUT47.restype = ct.c_int

TLIB = ct.CDLL(str(DIR_131 / "tensor_rank_gf2.dll"))
TLIB.cover_global_ext.argtypes = [
    ct.c_int, ct.c_int, ct.c_int, ct.c_uint32,
    ct.c_void_p, ct.c_void_p, ct.c_void_p,
    ct.c_uint32, ct.c_int, ct.c_uint32, ct.c_int, ct.c_void_p,
]
TLIB.cover_global_ext.restype = ct.c_int

TLIB.search_best_W_cover.argtypes = [
    ct.c_int, ct.c_int, ct.c_int, ct.c_int, ct.c_uint32,
    ct.c_void_p, ct.c_void_p, ct.c_void_p,
    ct.c_int, ct.c_int, ct.c_uint32, ct.c_void_p,
]
TLIB.search_best_W_cover.restype = ct.c_int

CANONICAL_MASKS = {
    15: list(range(1, 16)),
    14: list(range(1, 15)),                                 # omit {15} (16-row parity, low=10)
    13: list(range(1, 14)),                                 # omit {14, 15} (8-row parity, low=9)
    12: [1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 15],           # omit {9, 11, 13} (4-row parity, low=8)
    10: [1, 2, 3, 4, 5, 6, 7, 8, 10, 12],                   # omit {9,11,13,14,15} (low=6)
    8: [1, 2, 3, 4, 5, 7, 8, 12],                           # low=4
}


@lru_cache(64)
def spill_tables_for_masks(allowed_tuple: tuple[int, ...]):
    if len(allowed_tuple) == 15:
        return None, None
    vals = np.array([0], dtype=np.uint16)
    for j in allowed_tuple:
        mon = pack((np.arange(16) & j) == j)
        vals = np.concatenate([vals, vals ^ mon])
    ok = np.zeros(65536, dtype=np.uint8)
    ok[vals] = 1
    return np.ascontiguousarray(vals), np.ascontiguousarray(ok)


def solve_stage_pairs_v10(
    x: np.ndarray,
    fan: list[int],
    g_stage: list[int],
    allowed_masks: tuple[int, ...],
    seed: int = 136,
    n_subspaces: int = 24,
    use_t_rank: bool = False,
):
    """Find minimum-write paired cover for a stage's low mask subset g_stage,
    preserving exact spill closure inside `allowed_masks`.
    """
    H = len(x)
    m = len(fan)
    Ls = len(g_stage)
    if m == 0 or Ls == 0:
        return [], 0
    M = x[1:, g_stage].reshape(H - 1, Ls * m)
    phi = d._gf2_nullspace(M)
    d_phi = len(phi)

    allowed_set = set(allowed_masks)
    if len(allowed_set) == 15:
        v_ptr, o_ptr = 0, 0
    else:
        _, ok_full = spill_tables_for_masks(allowed_masks)
        vals_s = np.array([0], dtype=np.uint16)
        for j in g_stage:
            mon = pack((np.arange(16) & j) == j)
            vals_s = np.concatenate([vals_s, vals_s ^ mon])
        vals_s = np.ascontiguousarray(vals_s)
        v_ptr = vals_s.ctypes.data
        o_ptr = ok_full.ctypes.data

    best_res = None  # (n_pairs, dt, pairs_list)
    if d_phi > 0 and Ls >= 3 and 2 <= m <= 30:
        closed_spill = (len(allowed_set) == 15) or all(
            (a | b) in allowed_set for a in g_stage for b in g_stage
        )
        if closed_spill and Ls <= 8:
            try:
                proj = d.planes(x[:, g_stage], fan, seed, min(d_phi, Ls + m // 2 + 4), 2, 6)
                if proj is not None and len(proj) * 2 < Ls * m:
                    basis = [1 << i for i in g_stage]
                    ps_p = [(s, dot(a, basis), dot(b, basis), u, v) for s, a, b, u, v in proj]
                    dt_p = Ls * m - 2 * len(ps_p)
                    best_res = (len(ps_p), dt_p, ps_p)
            except Exception:
                pass

        phi_u32 = np.ascontiguousarray(
            phi.reshape(-1, Ls, m).astype(np.uint32)
            @ (np.uint32(1) << np.arange(m, dtype=np.uint32)),
            dtype=np.uint32,
        )
        out = np.zeros((256, 3), dtype=np.uint32)
        top = min(d_phi, Ls + m // 2 + 4, 32)
        min_dt = (best_res[1] + 2) if best_res is not None else 1
        max_s = min(1 << m, 1 << 16)
        for dt in range(top, min_dt - 1, -1):
            if (m * Ls - dt) % 2:
                continue
            n = TLIB.search_best_W_cover(
                m, Ls, d_phi, dt, seed + 1009 * dt,
                phi_u32.ctypes.data, v_ptr, o_ptr,
                n_subspaces, 2048, max_s, out.ctypes.data,
            )
            if n > 0:
                s, a, b = out[:n].T
                F = d.matrix(np.repeat(s.astype(int), 2), m)
                Y = d.matrix(np.column_stack((a, b)).ravel().astype(int), Ls)
                B = (Y[:, None, :] * F[None, :, :]).reshape(Ls * m, 2 * n)
                G = d._gf2_solve_mat(B, M.T)
                if G is not None and np.array_equal((B @ G) & 1, M.T):
                    basis = [1 << i for i in g_stage]
                    ps_t = [
                        (
                            dot(int(sv), fan),
                            dot(int(av), basis),
                            dot(int(bv), basis),
                            pack(G[2 * i]) << 1,
                            pack(G[2 * i + 1]) << 1,
                        )
                        for i, (sv, av, bv) in enumerate(out[:n].tolist())
                    ]
                    if best_res is None or len(ps_t) < best_res[0]:
                        best_res = (len(ps_t), dt, ps_t)
                    break

    if best_res is not None:
        return best_res[2], best_res[1]

    # Exact allowed-spill matching fallback
    def match(idxs):
        if not idxs:
            return []
        i0 = idxs[0]
        for ki, j0 in enumerate(idxs[1:], 1):
            if (i0 | j0) in allowed_set:
                rest = match(idxs[1:ki] + idxs[ki + 1 :])
                if rest is not None:
                    return [(i0, j0)] + rest
        return None

    mp = match(list(g_stage)) or list(
        itertools.zip_longest(g_stage[::2], g_stage[1::2], fillvalue=0)
    )
    pairs = [
        (o, 1 << a, (1 << b if b else 0), pack(x[:, a, i]), pack(x[:, b, i]) if b else 0)
        for i, o in enumerate(fan)
        for a, b in mp
        if x[:, a, i].any() or (b and x[:, b, i].any())
    ]
    return pairs, 0


class Window136:
    """Upgraded 4|7 Streaming High-Basis Window supporting:
      - Generalized 0-CCX T-Hyperplane H_S (every wire stays strictly inside H_S -> dim <= H - 1!)
      - Arbitrary k_zero borrowed zero-qubit quadratic anchors (e.g., 5 for sign mode, 10 for 25-bit B0!)
      - Planted pure-high control wires (P*x_k = H(h)) injected directly into base at 0 CCX!
      - Multi-CCZ_IF terminal cleanup + 0-CCX scratch-swap HMR restoration of borrowed anchors!
    """

    def __init__(
        self,
        e: Emit,
        h: int,
        borrow_wires: list[int],
        planted_high: list[tuple[int, int]] | None = None,
        t_mask: int | None = None,
        seed: int = 136,
    ):
        self.e = e
        self.h = h
        self.t_mask = t_mask
        self.eff_h = (h - 1) if t_mask is not None else h
        self.rand = random.Random(seed)
        self.live: dict[int, int] = {
            128: (1 << h) - 1,
            **{4 + i: pack((np.arange(h) >> i) & 1) for i in range(7)},
        }
        self.pure = Lin()
        self.birth: list[tuple[int, int]] = []
        self.nrelease = 0
        self.sign: list[tuple[int, int, int]] = []  # (target_wire, u_mask, v_mask)
        self.bridge = 0

        for t in self.live:
            self.record(t)

        # Inject planted pure-high control wires (already holding H_i(h) on word qubits!) at 0 CCX!
        if planted_high:
            for q_wire, h_vec in planted_high:
                assert q_wire not in self.live
                if self.t_mask is not None:
                    assert (h_vec & self.t_mask).bit_count() % 2 == 0
                self.live[q_wire] = h_vec
                self.record(q_wire)

        # Compute quadratic anchors in borrowed zero qubits (strictly inside T-hyperplane if t_mask active!)
        if borrow_wires:
            S_cur = d._span(self.live.values())
            # Prefer simple 1-qubit pairs (a, b) from range(4, 11) first, then linear combos of base!
            lin_base = list(self.live.keys())
            quad_cands = []
            for a, b in itertools.combinations(range(4, 11), 2):
                z = self.live[a] & self.live[b]
                if self.t_mask is not None and (z & self.t_mask).bit_count() % 2:
                    continue
                quad_cands.append((1 << a, 1 << b, z))
            # If we need more T-compatible pairs (e.g. k_zero > 10), search pairs of linear combos of q4..q10!
            rng_q = random.Random(seed + 9136)
            for _ in range(2048):
                if len(quad_cands) >= len(borrow_wires) + 12:
                    break
                ma = rng_q.randrange(1, 1 << 7) << 4
                mb = rng_q.randrange(1, 1 << 7) << 4
                if ma == mb:
                    continue
                z = dot(ma, self.live) & dot(mb, self.live)
                if self.t_mask is not None and (z & self.t_mask).bit_count() % 2:
                    continue
                quad_cands.append((ma, mb, z))

            for qt in borrow_wires:
                picked = None
                for um, vm, z in quad_cands:
                    if d._solve(S_cur, z) is None:
                        picked = (um, vm, z)
                        d._add(S_cur, z)
                        break
                assert picked is not None, "Could not find enough T-compatible borrowed quadratic anchors!"
                um, vm, z = picked
                self.sign.append((qt, um, vm))
                self.create(um, vm, z, qt)

        self.base = self.live.copy()

    def _in_hyperplane(self, x: int) -> bool:
        return self.t_mask is None or ((x & self.t_mask).bit_count() % 2 == 0)

    def record(self, t: int):
        if self.pure.add(self.live[t], 1 << len(self.birth)):
            self.birth.append((len(self.e.ops), t))

    def create(self, u: int, v: int, x: int, t: int | None = None):
        assert self._in_hyperplane(x), "Created wire escaped T-hyperplane!"
        if t is None:
            t = self.e.alloc()
        self.e.gate(u, v, 1 << t, "high")
        self.live[t] = x
        self.record(t)

    def advance(self, goals: list[int]) -> bool:
        n = len(self.live)
        buf = b"".join(x.to_bytes(16, "little") for x in [*self.live.values(), *goals])
        out = (ct.c_uint64 * 6)()
        k = CUT47(buf, n, n + len(goals), self.rand.getrandbits(63) | 1, 256 if n < 40 else 128, out)
        assert k >= 0
        if k:
            a, b, x = [int(out[i]) | (int(out[i + 1]) << 64) for i in (0, 2, 4)]
            wires = [1 << t for t in self.live]
            u, v = dot(a, wires), dot(b, wires)
            self.create(u, v, x)
            return True
        return False

    def _find_t_compatible_starter(self) -> tuple[int, int, int]:
        B = d._span(self.live.values())
        # 1) Single-wire pairs from q4..q10
        for a, b in itertools.combinations(range(4, 11), 2):
            z = self.live[a] & self.live[b]
            if self._in_hyperplane(z) and d._solve(B, z) is None:
                return (1 << a, 1 << b, z)
        # 2) Single-wire pairs from all live non-const wires
        live_nc = [t for t in self.live if t != 128]
        for a, b in itertools.combinations(live_nc, 2):
            z = self.live[a] & self.live[b]
            if self._in_hyperplane(z) and d._solve(B, z) is None:
                return (1 << a, 1 << b, z)
        # 3) Random linear combinations over q4..q10 (or live)
        for _ in range(4096):
            ma = self.rand.randrange(1, 1 << 7) << 4
            mb = self.rand.randrange(1, 1 << 7) << 4
            if ma == mb:
                continue
            z = dot(ma, self.live) & dot(mb, self.live)
            if self._in_hyperplane(z) and d._solve(B, z) is None:
                return (ma, mb, z)
        # 4) Random linear combinations over all live wires
        wires = [1 << t for t in live_nc]
        nl = len(live_nc)
        for _ in range(4096):
            k1 = self.rand.randint(1, min(6, nl))
            k2 = self.rand.randint(1, min(6, nl))
            u = 0
            for idx in self.rand.sample(range(nl), k1):
                u ^= wires[idx]
            v = 0
            for idx in self.rand.sample(range(nl), k2):
                v ^= wires[idx]
            z = dot(u, self.live) & dot(v, self.live)
            if self._in_hyperplane(z) and d._solve(B, z) is None:
                return (u, v, z)
        raise ArithmeticError("No T-compatible starter product found!")

    def release(self, goal_basis: dict):
        S = goal_basis.copy()
        pivot = None
        for t, x in self.live.items():
            rep = d._add(S, x, 1 << t)
            if rep is None:
                if pivot is None:
                    pivot = t
                    assert pivot not in self.base
            elif pivot is not None and (rep >> pivot) & 1:
                self.live[t] ^= self.live[pivot]
                self.e.ops.append(("CX", pivot, t))
        assert pivot is not None
        ev = d._measure_single_quad(self.live, pivot, self.h)
        assert ev
        self.e.measure(pivot, [tuple(q for q in t if q != 128) for t in ev[2]])
        self.nrelease += 1

    def aim(self, wants: list[int], cap: int):
        cap = min(cap, self.eff_h)
        S = d._span(self.base.values())
        goals = []
        for x in wants:
            if len(S) == cap:
                break
            if d._add(S, x) is None:
                goals.append(x)
        while True:
            T = d._span(self.live.values())
            pending = [x for x in goals if d._add(T, x) is None]
            if not pending:
                break
            if len(self.live) >= cap:
                self.release(S)
            if not self.advance(pending):
                if len(self.live) >= cap:
                    raise ArithmeticError("no one-product cut available")
                u, v, z = self._find_t_compatible_starter()
                t = self.e.alloc()
                self.create(u, v, z, t)
                old = self.base
                self.base = {**old, t: self.live[t]}
                self.aim(wants, cap)
                self.base = old
                return
        while len(self.live) > cap:
            self.release(S)

    def finish(self, hi: list[int], max_ccz: int = 8):
        missing = [x for x in hi if self.pure.reduce(x)[0]]
        if missing:
            self.aim(missing, min(self.eff_h, len(self.live) + len(self.e.free)))
        adds = {}
        for i, x in enumerate(hi):
            for j in each(self.pure.solve(x)):
                adds[j] = adds.get(j, 0) ^ (1 << i)
        best_term = None
        for br in range(16):
            end0 = combo_hmr_multi_cczif(self.base, self.live, self.h, max_ccz=0, try_conjugated=False)
            if end0 is not None:
                if best_term is None or float(br) < best_term[0]:
                    best_term = (float(br), list(self.e.ops), set(self.e.free), dict(self.e.stats), end0)
                break
            if max_ccz > 0:
                endc = combo_hmr_multi_cczif(
                    self.base, self.live, self.h, max_ccz=max_ccz, try_conjugated=True, conj_tries=120
                )
                if endc is not None:
                    n_ccz = sum(
                        sum(1 for t in ev[2] if len(t) == 3)
                        if ev[0] == "M"
                        else (len(ev[3]) if ev[0] == "M_CONJ" else 0)
                        for ev in endc
                    )
                    if best_term is None or br + 0.5 * n_ccz < best_term[0]:
                        best_term = (
                            br + 0.5 * n_ccz,
                            list(self.e.ops),
                            set(self.e.free),
                            dict(self.e.stats),
                            endc,
                        )
                    if n_ccz <= 1:
                        break
            if best_term is not None and br + 1 >= best_term[0]:
                break
            u, v, z = self._find_t_compatible_starter()
            self.create(u, v, z)
            self.bridge += 1
        assert best_term is not None
        _, self.e.ops, self.e.free, self.e.stats, end = best_term
        emit_hmr_events(self.e, end)
        for qt, um, vm in reversed(self.sign):
            q = self.e.alloc()
            self.e.ops.extend([("CX", qt, q), ("CX", q, qt)])
            self.e.undo(q, um, vm)
        for j in sorted(adds, reverse=True):
            i, q = self.birth[j]
            self.e.ops[i:i] = broadcast(1 << q, adds[j])


def stage_menu_for_masks(active_masks: list[int], rank_m: int = 30) -> list[tuple[str, list[list[int]]]]:
    """Return all strong stage decompositions for the given active low mask set and rank m."""
    aset = set(active_masks)
    L = len(active_masks)
    if aset == set(CANONICAL_MASKS[15]):
        menu = [
            ("8+7_closed", [[8, 9, 10, 11, 12, 13, 14, 15], [1, 2, 3, 4, 5, 6, 7]]),
            ("555", [[1, 2, 3, 7, 11], [4, 8, 12, 13, 14], [5, 6, 9, 10, 15]]),
            ("cubic", [[1, 2, 4, 8, 3], [7, 9, 10, 11, 12], [5, 6, 13, 14, 15]]),
        ]
        if rank_m <= 22:
            menu.append(("10+5_deg", [[1, 2, 4, 8, 3, 5, 6, 9, 10, 12], [7, 11, 13, 14, 15]]))
        if rank_m <= 18:
            menu.append(("15_global", [list(range(1, 16))]))
        return menu
    if aset == set(CANONICAL_MASKS[14]):
        menu = [
            ("7+7_closed", [[8, 9, 10, 11, 12, 13, 14], [1, 2, 3, 4, 5, 6, 7]]),
            ("5+5+4", [[1, 2, 3, 7, 11], [4, 8, 12, 13, 14], [5, 6, 9, 10]]),
        ]
        if rank_m <= 20:
            menu.append(("14_global", [list(range(1, 15))]))
        return menu
    if aset == set(CANONICAL_MASKS[13]):
        menu = [
            ("6+7_closed", [[8, 9, 10, 11, 12, 13], [1, 2, 3, 4, 5, 6, 7]]),
            ("5+4+4", [[1, 2, 3, 7, 11], [4, 8, 12, 13], [5, 6, 9, 10]]),
        ]
        if rank_m <= 20:
            menu.append(("13_global", [list(range(1, 14))]))
        return menu
    if aset == set(CANONICAL_MASKS[12]):
        menu = [
            ("8+4_closed", [[2, 4, 6, 8, 10, 12, 14, 15], [1, 3, 5, 7]]),
            ("6+6", [[1, 2, 3, 4, 5, 7], [6, 8, 10, 12, 14, 15]]),
            ("9+3_cczif", [[1, 2, 3, 4, 5, 6, 8, 10, 12], [7, 14, 15]]),
        ]
        if rank_m <= 20:
            menu.append(("12_global", [CANONICAL_MASKS[12]]))
        return menu
    if aset == set(CANONICAL_MASKS[10]):
        return [
            ("7+3_closed", [[1, 2, 3, 4, 5, 6, 7], [8, 10, 12]]),
            ("8+2_cczif", [[1, 2, 3, 4, 5, 6, 8, 10], [7, 12]]),
            ("5+5", [[1, 2, 3, 5, 7], [4, 6, 8, 10, 12]]),
            ("6+4", [[1, 2, 3, 5, 6, 7], [4, 8, 10, 12]]),
            ("10_global", [CANONICAL_MASKS[10]]),
        ]
    if aset == set(CANONICAL_MASKS[8]):
        return [
            ("8_global", [CANONICAL_MASKS[8]]),
            ("4+4", [[1, 2, 3, 7], [4, 5, 8, 12]]),
        ]
    hi_m = [m for m in active_masks if m >= 8]
    lo_m = [m for m in active_masks if m < 8]
    menu = []
    if hi_m and lo_m:
        menu.append((f"{len(hi_m)}+{len(lo_m)}_split", [hi_m, lo_m]))
    if rank_m <= 20 or not menu:
        menu.append((f"{L}_global", [list(active_masks)]))
    return menu


def emit_47_v10_plan(
    delta_t: np.ndarray,
    model,
    groups: list[list[int]],
    stages: list[list[tuple]],
    *,
    t_mask: int | None,
    borrow_wires: list[int],
    planted_high: list[tuple[int, int]],
    word_cx_ops: list[tuple],
    gl11_cx_ops: list[tuple],
    seed: int = 136,
    max_ccz: int = 8,
    perm: tuple[int, ...] | None = None,
) -> tuple[bytes, dict]:
    """Emit a verified 4|7 circuit from solved stage pairs using Window136 + optional CCZ_IF low drop."""
    x, fan, hi0, lo0, active = model
    a, j = delta_t.shape
    h = len(x)
    hi = hi0.copy()
    lo = lo0.copy()
    for o, ma, mb, u, v in sum(stages, []):
        for i in each(o):
            hi[i] ^= u & v
        for i in each(ma):
            for jj in each(mb):
                lo[i | jj] ^= o

    needs = [set(g) for g in groups]
    for need, block in zip(needs, stages):
        for _, ma, mb, _, _ in block:
            need.update(each(ma | mb))
    for k_l in range(1, 16):
        if lo[k_l] and not any(k_l in need for need in needs):
            idx_m = min(range(len(needs)), key=lambda i: len(low_dag(needs[i] | {k_l})))
            needs[idx_m].add(k_l)

    base_jobs = []
    for need, block in zip(needs, stages):
        seq = low_dag(need)
        drop = {}
        for k_l, u, v in seq:
            for p in (u, v):
                if p in need or p.bit_count() != 2 or k_l.bit_count() != 3:
                    continue
                if sum(p in t[1:] for t in seq) == 1:
                    drop[k_l] = p
        base_jobs.append((seq, list(block), drop))

    if perm is None:
        perm = tuple(range(len(base_jobs)))
    jobs = [base_jobs[i] for i in perm]
    lo_c = lo.copy()
    e = Emit()
    e.public = 11 + 7 * j
    e.free = set(range(e.public, 128))
    e.ops.extend(word_cx_ops)
    W = Window136(e, h, borrow_wires=borrow_wires, planted_high=planted_high, t_mask=t_mask, seed=seed)
    todo = sum([b for _, b, _ in jobs], [])
    started = False
    base_cap = len(W.base) + len(e.free)

    def focus(cap):
        wants = [v for p in todo for v in p[3:]] + [x_h for x_h in hi if W.pure.reduce(x_h)[0]]
        W.aim(wants, min(W.eff_h, cap))
        return d._lookup(W.live)

    for seq, block, drop in jobs:
        cap = base_cap - len(seq)
        B = focus(cap) if (len(W.live) > cap or not started) else d._lookup(W.live)
        started = True
        wires = {1: 1, 2: 2, 4: 4, 8: 8}
        stack = {}
        for k_l, u, v in seq:
            q = e.scratch(wires[u], wires[v], "low")
            stack[k_l] = (q, wires[u], wires[v])
            wires[k_l] = 1 << q
            if k_l in drop:
                p = drop[k_l]
                e.undo(*stack.pop(p))
                del wires[p]
        for k_l in wires:
            if lo_c[k_l]:
                e.lin(wires[k_l], lo_c[k_l])
                lo_c[k_l] = 0
        cap += len(drop)
        pending = block.copy()
        while pending:
            for p in pending.copy():
                o, u, v, r, s = p
                a0, b0 = d._solve(B, r), d._solve(B, s)
                if a0 is None or b0 is None:
                    continue
                e.gate(a0 ^ dot(v, wires), b0 ^ dot(u, wires), o << 11, "writes")
                todo.remove(p)
                pending.remove(p)
            if pending:
                B = focus(cap)
        for k_l, node in reversed(list(stack.items())):
            if k_l in drop:
                e.measure(node[0], [tuple(each(k_l))])
            else:
                e.undo(*node)
    assert not todo and not any(lo_c)
    W.finish(hi, max_ccz=max_ccz)
    e.ops.extend(reversed(word_cx_ops))
    assert len(e.free) == 128 - e.public

    full_ops = gl11_cx_ops + e.ops + list(reversed(gl11_cx_ops))
    raw = serialize_ops(full_ops, j=j, ns=11)
    nx = sum(o[0] == "CCX" for o in full_ops)
    nz = sum(o[0] == "CCZ" for o in full_ops)
    meta = dict(
        engine="engine47_v10",
        A=a,
        J=j,
        H=h,
        H_eff=W.eff_h,
        t_hyperplane=t_mask is not None,
        rank=len(fan),
        L=len(active),
        n_borrow_zero=len(borrow_wires),
        n_planted_high=len(planted_high),
        components=dict(e.stats),
        ccx=nx,
        ccz_if=nz,
        expected_one_way=nx + 0.5 * nz,
        evictions=W.nrelease,
        bracket_cx_x=len(gl11_cx_ops),
        word_cx=len(word_cx_ops),
    )
    return raw, meta


def emit_47_v10_global_lazy(
    delta_t: np.ndarray,
    model,
    pairs: list[tuple],
    *,
    t_mask: int | None,
    borrow_wires: list[int],
    planted_high: list[tuple[int, int]],
    word_cx_ops: list[tuple],
    gl11_cx_ops: list[tuple],
    seed: int = 136,
    use_ccz_low: bool = True,
    max_ccz: int = 8,
) -> tuple[bytes, dict]:
    """Emit a single-stage global cover with LAZY phased low allocation + EAGER CCZ_IF low release
    + Exact Quadratic T-Hyperplane Window136!

    Partitions `pairs` into Phase 1 (masks <= 7, only <=4 nonlinear low qubits, cap=91!)
    and Phase 2 (remaining pairs, lazily allocating {9..15} and eagerly dropping finished
    degree-2/3 low wires via 0-CCX undo or 0.5-CCX CCZ_IF -> slashing high CCX from ~106 -> ~91-95!).
    """
    x, fan, hi0, lo0, active = model
    a, j = delta_t.shape
    h = len(x)
    hi = hi0.copy()
    lo = lo0.copy()
    for o, ma, mb, u, v in pairs:
        for i in each(o):
            hi[i] ^= u & v
        for i in each(ma):
            for jj in each(mb):
                lo[i | jj] ^= o

    # Partition: Phase 1 = pairs using ONLY low masks in {1..7}; Phase 2 = rest
    p1 = [p for p in pairs if ((p[1] | p[2]) & ~0xFF) == 0]
    p2 = [p for p in pairs if ((p[1] | p[2]) & ~0xFF) != 0]

    e = Emit()
    e.public = 11 + 7 * j
    e.free = set(range(e.public, 128))
    e.ops.extend(word_cx_ops)
    W = Window136(e, h, borrow_wires=borrow_wires, planted_high=planted_high, t_mask=t_mask, seed=seed)

    wires = {1: 1, 2: 2, 4: 4, 8: 8}
    low_live: dict[int, tuple] = {}
    ccz_low_map: dict[int, tuple] = {}

    def needed_masks(rem_pairs):
        s = {m for m in range(1, 16) if lo[m]}
        for p in rem_pairs:
            s.update(each(p[1] | p[2]))
        return s

    def ensure_low(m: int):
        if m in wires:
            return
        if m.bit_count() == 2:
            b0 = m & -m
            b1 = m ^ b0
            q = e.scratch(wires[b0], wires[b1], "low")
            wires[m] = 1 << q
            low_live[m] = (q, b0, b1)
        elif m.bit_count() == 3:
            bits_m = list(each(m))
            sub2 = next(
                ((1 << x0) | (1 << x1) for x0, x1 in itertools.combinations(bits_m, 2) if ((1 << x0) | (1 << x1)) in wires),
                None,
            )
            if sub2 is None:
                sub2 = (1 << bits_m[0]) | (1 << bits_m[1])
                ensure_low(sub2)
            rem1 = m ^ sub2
            q = e.scratch(wires[sub2], wires[rem1], "low")
            wires[m] = 1 << q
            low_live[m] = (q, sub2, rem1)
        elif m == 15:
            for ua, ub in [(14, 1), (13, 2), (11, 4), (7, 8), (3, 12), (5, 10), (6, 9)]:
                if ua in wires and ub in wires:
                    q = e.scratch(wires[ua], wires[ub], "low")
                    wires[15] = 1 << q
                    low_live[15] = (q, ua, ub)
                    return
            ensure_low(14)
            q = e.scratch(wires[14], wires[1], "low")
            wires[15] = 1 << q
            low_live[15] = (q, 14, 1)

    def flush_low():
        for m in list(wires.keys()):
            if lo[m]:
                e.lin(wires[m], lo[m])
                lo[m] = 0

    def release_low(still_needed: set[int]):
        changed = True
        while changed:
            changed = False
            for m in sorted(list(low_live.keys()), key=lambda z: -z.bit_count()):
                if m in still_needed or lo[m]:
                    continue
                q, u_m, v_m = low_live[m]
                deps = [c for c, (_, cu, cv) in low_live.items() if c != m and (cu == m or cv == m)]
                if not deps:
                    if m in ccz_low_map:
                        e.measure(q, [ccz_low_map.pop(m)])
                    else:
                        e.undo(q, wires[u_m], wires[v_m])
                    del low_live[m]
                    del wires[m]
                    changed = True
                elif use_ccz_low and m.bit_count() == 2:
                    convs = {}
                    ok = True
                    for c in deps:
                        if c in ccz_low_map:
                            ok = False
                            break
                        if c.bit_count() == 3:
                            convs[c] = tuple(each(c))
                        elif c == 15:
                            other = 15 ^ m
                            if other in low_live and other not in deps:
                                convs[c] = (*each(m), low_live[other][0])
                            else:
                                ok = False
                                break
                        else:
                            ok = False
                            break
                    if ok:
                        for c, tri in convs.items():
                            ccz_low_map[c] = tri
                        e.undo(q, wires[u_m], wires[v_m])
                        del low_live[m]
                        del wires[m]
                        changed = True

    def run_phase(phase_pairs: list[tuple], after_pairs: list[tuple]):
        if not phase_pairs:
            return
        req = set()
        for p in phase_pairs:
            req.update(each(p[1] | p[2]))
        need_alloc = [m for m in sorted(req, key=lambda z: (z.bit_count(), z)) if m not in wires]
        # Free enough scratch for low allocation
        while len(e.free) < len(need_alloc) + 3 and len(W.live) > len(W.base):
            W.release(d._span(W.base.values()))
        for m in need_alloc:
            ensure_low(m)
        flush_low()
        release_low(needed_masks(phase_pairs + after_pairs))

        pending = list(phase_pairs)
        cap = min(W.eff_h, len(W.live) + len(e.free))
        B = d._lookup(W.live)
        while pending:
            emitted = False
            for p in list(pending):
                o, ma, mb, r, s = p
                a0, b0 = d._solve(B, r), d._solve(B, s)
                if a0 is None or b0 is None:
                    continue
                e.gate(a0 ^ dot(mb, wires), b0 ^ dot(ma, wires), o << 11, "writes")
                pending.remove(p)
                emitted = True
            if emitted:
                release_low(needed_masks(pending + after_pairs))
                cap = min(W.eff_h, len(W.live) + len(e.free))
            if pending:
                wants = [v for p in (pending + after_pairs) for v in p[3:]] + [
                    xh for xh in hi if W.pure.reduce(xh)[0]
                ]
                W.aim(wants, cap)
                B = d._lookup(W.live)

    run_phase(p1, p2)
    run_phase(p2, [])
    for m in range(1, 16):
        if lo[m]:
            while len(e.free) < 3 and len(W.live) > len(W.base):
                W.release(d._span(W.base.values()))
            ensure_low(m)
            flush_low()
    release_low(set())
    while low_live:
        for m in sorted(list(low_live.keys()), key=lambda z: -z.bit_count()):
            deps = [c for c, (_, cu, cv) in low_live.items() if c != m and (cu == m or cv == m)]
            if deps:
                continue
            q, u_m, v_m = low_live.pop(m)
            if m in ccz_low_map:
                e.measure(q, [ccz_low_map.pop(m)])
            else:
                e.undo(q, wires[u_m], wires[v_m])
            del wires[m]
    assert not any(lo)
    W.finish(hi, max_ccz=max_ccz)
    e.ops.extend(reversed(word_cx_ops))
    assert len(e.free) == 128 - e.public

    full_ops = gl11_cx_ops + e.ops + list(reversed(gl11_cx_ops))
    raw = serialize_ops(full_ops, j=j, ns=11)
    nx = sum(o[0] == "CCX" for o in full_ops)
    nz = sum(o[0] == "CCZ" for o in full_ops)
    meta = dict(
        engine="engine47_v10_lazy",
        A=a, J=j, H=h, H_eff=W.eff_h, t_hyperplane=t_mask is not None,
        rank=len(fan), L=len(active),
        n_borrow_zero=len(borrow_wires), n_planted_high=len(planted_high),
        n_phase1=len(p1), n_phase2=len(p2),
        components=dict(e.stats), ccx=nx, ccz_if=nz, expected_one_way=nx + 0.5 * nz,
        evictions=W.nrelease, bracket_cx_x=len(gl11_cx_ops), word_cx=len(word_cx_ops),
    )
    return raw, meta


def compile_47_v10(
    prev: np.ndarray,
    nxt: np.ndarray,
    *,
    mode: str = "auto",          # "auto" | "strict" | "sign" | "zero_mask" | "planted"
    use_t_hyperplane: bool = True,
    use_planted_high: bool = True,
    max_borrow_zero: int = 10,
    n_gl11: int = 2,
    n_subspaces: int = 24,
    max_ccz: int = 8,
    seed: int = 136,
    plans_filter: list[str] | None = None,
) -> tuple[bytes, dict, str]:
    """Race ALL V10 4|7 strategies for transition (prev -> nxt), returning (raw_kmb, meta, vmode)."""
    t0 = time.monotonic()
    a, j = prev.shape
    delta = (prev ^ nxt).astype(np.uint8)
    det = detect_invariant_controls(prev, nxt, low_bits=4)

    # Determine which invariant controls to exploit according to requested mode
    zero_masks: list[int] = []
    planted_masks: list[int] = []
    planted_vecs: list[int] = []

    if mode == "strict":
        vmode = "strict"
    elif mode == "sign":
        assert det["is_zero_carrier"], "mode='sign' requires b6==b5 on both endpoints"
        zero_masks = [(1 << (7 * k + 5)) | (1 << (7 * k + 6)) for k in range(j)]
        vmode = "sign"
    elif mode == "zero_mask":
        zero_masks = det["invariant_zero_masks"][:max_borrow_zero]
        vmode = "zero_mask" if len(zero_masks) > j else ("sign" if det["is_zero_carrier"] else "strict")
    elif mode == "planted":
        if det["is_zero_carrier"]:
            zero_masks = [(1 << (7 * k + 5)) | (1 << (7 * k + 6)) for k in range(j)]
        elif det["invariant_zero_masks"]:
            zero_masks = det["invariant_zero_masks"][:max_borrow_zero]
        planted_masks = det["planted_high_masks"]
        planted_vecs = det["planted_high_vecs"]
        vmode = "trajectory" if planted_masks else ("sign" if det["is_zero_carrier"] else "strict")
    else:  # auto
        if use_planted_high and det["planted_high_masks"]:
            zero_masks = (
                [(1 << (7 * k + 5)) | (1 << (7 * k + 6)) for k in range(j)]
                if det["is_zero_carrier"]
                else det["invariant_zero_masks"][:max_borrow_zero]
            )
            planted_masks = det["planted_high_masks"]
            planted_vecs = det["planted_high_vecs"]
            vmode = "trajectory"
        elif len(det["invariant_zero_masks"]) > j and not np.any(prev):
            # Narrow zero-carrier B0 with >5 invariant zeros (e.g. 25 active bits -> 10 zero qubits!)
            zero_masks = det["invariant_zero_masks"][:max_borrow_zero]
            vmode = "zero_mask"
        elif det["is_zero_carrier"]:
            zero_masks = [(1 << (7 * k + 5)) | (1 << (7 * k + 6)) for k in range(j)]
            vmode = "sign"
        else:
            vmode = "strict"

    # Synthesize pure-CX word basis transform exposing zero_masks & planted_masks!
    all_ctrl_masks = zero_masks + planted_masks
    word_cx_ops, piv_qubits, M_word = synthesize_word_basis_transform(all_ctrl_masks, n_word_bits=7 * j, word_offset=11)
    borrow_wires = piv_qubits[: len(zero_masks)]
    planted_wires = piv_qubits[len(zero_masks) :]

    # Transform delta -> delta_t = M_word @ delta (so all control pivot bits are identically 0 in delta_t!)
    d_bits = unpack_bits_35(delta)
    dt_bits = (d_bits @ M_word.T) & 1
    delta_t_base = pack_bits_35(dt_bits, j=j)
    # Also compute base active masks
    base_model = contract_general(delta_t_base, low_bits=4)
    active0 = base_model[4]
    L0 = len(active0)
    is_l12 = set(active0) == set(CANONICAL_MASKS[12])
    is_l15 = set(active0) == set(CANONICAL_MASKS[15])

    rng = np.random.default_rng(seed + 47136)
    shears: list[tuple[np.ndarray | None, int]] = [(None, 0)]
    if n_gl11 > 0 and (is_l15 or is_l12):
        # When planted_high controls exist, only allow shears that preserve h' = perm(h) (which sample_joint_gl11 does!)
        for _ in range(n_gl11):
            shears.append(
                sample_joint_gl11_bijection(
                    a, low_bits=4, rng=rng, preserve_l12=is_l12, allow_high_perm=(not planted_masks)
                )
            )

    best = None  # (expected_one_way, raw, meta)

    for si, (M_gl, c_gl) in enumerate(shears):
        gl_cx = synthesize_affine_ops(M_gl, c_gl) if M_gl is not None else []
        if M_gl is not None:
            delta_t, ap = rotate_table(delta_t_base, M_gl, c_gl)
            # If planted_high is active and M_gl only mixed low bits (h' == h), planted_vecs unchanged!
            p_vecs = planted_vecs
        else:
            delta_t = delta_t_base
            p_vecs = planted_vecs

        # Build both full-H model and (when rem > 0 and use_t_hyperplane) H_steer-bank model for exact terminal lift!
        full_model = contract_general(delta_t, low_bits=4)
        x_full, fan_full, hi0_full, lo0_full, active = full_model
        if len(active) != L0:
            continue
        allowed_tuple = tuple(active)
        menu = stage_menu_for_masks(active, rank_m=len(fan_full))
        if plans_filter is not None:
            menu = [(pn, grps) for pn, grps in menu if pn in plans_filter]
        if si > 0:
            menu = menu[:2]

        planted_pairs = list(zip(planted_wires, p_vecs))
        rem = a % 16
        # When rem > 0 and use_t_hyperplane, try solving stage pairs on the H_steer full banks
        # (dropping R by -1!) and lifting via exact quadratic solve_exact_terminal_lift!
        can_try_t = use_t_hyperplane and rem > 0
        if can_try_t:
            main_model = contract_general(delta_t[: a - rem], low_bits=4)
            x_main, fan_main, _, _, active_main = main_model
            # Ensure main_model has same active masks (or subset of allowed_tuple)
            can_try_t = set(active_main) <= set(allowed_tuple)

        for plan_name, grps in menu:
            # Candidate variants: (t_mask, stages, dts, variant_tag)
            stage_variants = []

            if can_try_t:
                st_m, dt_m = [], []
                for gi, gs in enumerate(grps):
                    ps, dt = solve_stage_pairs_v10(
                        x_main, fan_main, gs, allowed_tuple,
                        seed=seed + 37 * gi + 101 * si,
                        n_subspaces=n_subspaces,
                    )
                    st_m.append(ps)
                    dt_m.append(dt)
                lift_res = solve_exact_terminal_lift(
                    delta_t, st_m, low_bits=4, extra_base_vecs=p_vecs if p_vecs else None
                )
                if lift_res is not None:
                    t_mask_l, st_lifted = lift_res
                    stage_variants.append((t_mask_l, st_lifted, dt_m, "T"))

            # Also always include direct full-H solve (needed when m > 21 on A=1588 or if T lift fails)
            if not stage_variants:
                st_f, dt_f = [], []
                for gi, gs in enumerate(grps):
                    ps, dt = solve_stage_pairs_v10(
                        x_full, fan_full, gs, allowed_tuple,
                        seed=seed + 37 * gi + 101 * si,
                        n_subspaces=n_subspaces,
                    )
                    st_f.append(ps)
                    dt_f.append(dt)
                stage_variants.append((None, st_f, dt_f, "full"))

            n_st = len(grps)
            if si == 0 and n_st <= 3:
                perms = list(itertools.permutations(range(n_st)))
            else:
                perms = [tuple(range(n_st))] if n_st == 1 else [tuple(range(n_st)), tuple(reversed(range(n_st)))]

            for t_mask_v, stages, dts, vtag in stage_variants:
                # For single-stage global plans, ALSO race lazy phased low allocation (slashing high CCX!)
                if len(grps) == 1 and len(active) >= 10:
                    for ccz_l in (True, False):
                        try:
                            raw_lz, meta_lz = emit_47_v10_global_lazy(
                                delta_t, full_model, stages[0],
                                t_mask=t_mask_v,
                                borrow_wires=borrow_wires,
                                planted_high=planted_pairs,
                                word_cx_ops=word_cx_ops,
                                gl11_cx_ops=gl_cx,
                                seed=seed + 19 * si,
                                use_ccz_low=ccz_l,
                                max_ccz=max_ccz,
                            )
                            meta_lz["plan_name"] = f"{plan_name}_lazy{'C' if ccz_l else ''}_{vtag}"
                            meta_lz["dts"] = dts
                            meta_lz["gl11_idx"] = si
                            meta_lz["zero_rels"] = zero_masks
                            meta_lz["mode"] = vmode
                            meta_lz["seconds"] = round(time.monotonic() - t0, 2)
                            meta_lz["peak_rss_mb"] = round(peak_rss_bytes() / 1e6, 2)
                            if best is None or meta_lz["expected_one_way"] < best[0]:
                                best = (meta_lz["expected_one_way"], raw_lz, meta_lz)
                        except Exception:
                            continue
                for perm in perms:
                    try:
                        raw, meta = emit_47_v10_plan(
                            delta_t, full_model, grps, stages,
                            t_mask=t_mask_v,
                            borrow_wires=borrow_wires,
                            planted_high=planted_pairs,
                            word_cx_ops=word_cx_ops,
                            gl11_cx_ops=gl_cx,
                            seed=seed + 19 * si,
                            max_ccz=max_ccz,
                            perm=perm,
                        )
                        meta["plan_name"] = f"{plan_name}_{vtag}_p{''.join(map(str, perm))}"
                        meta["dts"] = dts
                        meta["gl11_idx"] = si
                        meta["zero_rels"] = zero_masks
                        meta["mode"] = vmode
                        meta["seconds"] = round(time.monotonic() - t0, 2)
                        meta["peak_rss_mb"] = round(peak_rss_bytes() / 1e6, 2)
                        if best is None or meta["expected_one_way"] < best[0]:
                            best = (meta["expected_one_way"], raw, meta)
                    except Exception:
                        continue

    assert best is not None, f"engine47_v10 failed for A={a} L={L0} mode={vmode}"
    return best[1], best[2], vmode


def compile_47_tail_peel_h99(
    prev: np.ndarray,
    nxt: np.ndarray,
    *,
    mode: str = "sign",
    seed: int = 136,
    max_ccz: int = 8,
) -> tuple[bytes, dict, str]:
    """Explicit Tail-Bank h=99 (rows 1584..1587) Peeling Compiler for A=1,588!

    Strips the 4 tail rows a in {1584, 1585, 1586, 1587} out of the main 99-bank 4|7 table:
      - Main circuit operates on banks h in {0..98} (exact H=99, R=98!), producing arbitrary
        residue R_tail(l) on bank h=99.
      - Exact 4-row tail patch uses I_99(h) = (q10 & q9) & (q5 & q4) (ONLY 3 CCX total from scratch,
        or 1 CCX if reusing base quadratics!) + 3 low ANDs (I_99 & q0, I_99 & q1, (I_99 & q0) & q1)
        to XOR the exact 4-row residual `delta(99, l) ^ R_tail(l)` on bank h=99!
    Provides a clean, verified scientific A/B test of Explicit Tail-Peeling vs 0-CCX T-Hyperplane!
    """
    t0 = time.monotonic()
    a, j = prev.shape
    assert a == 1588 and j == 5
    delta = (prev ^ nxt).astype(np.uint8)
    borrow = (mode == "sign")
    if borrow:
        assert signok(prev) and signok(nxt)
        zero_masks = [(1 << (7 * k + 5)) | (1 << (7 * k + 6)) for k in range(j)]
    else:
        zero_masks = []
    word_cx_ops, borrow_wires, M_word = synthesize_word_basis_transform(zero_masks, n_word_bits=35, word_offset=11)
    dt_bits = (unpack_bits_35(delta) @ M_word.T) & 1
    delta_t = pack_bits_35(dt_bits, j=j)

    # Run main 4|7 compiler on ONLY the first 99 full banks (A_main = 99 * 16 = 1584)!
    delta_main = delta_t[:1584].copy()
    model_main = contract_general(delta_main, low_bits=4)
    x, fan, hi0, lo0, active = model_main
    allowed_tuple = tuple(active)
    menu = stage_menu_for_masks(active, rank_m=len(fan))
    # Pick best plan on the 99-bank main table
    best_main = None
    for plan_name, grps in menu[:3]:
        stages, dts = [], []
        for gi, gs in enumerate(grps):
            ps, dt = solve_stage_pairs_v10(x, fan, gs, allowed_tuple, seed=seed + 37 * gi, n_subspaces=20)
            stages.append(ps)
            dts.append(dt)
        hi = hi0.copy()
        lo = lo0.copy()
        for o, ma, mb, u, v in sum(stages, []):
            for i in each(o):
                hi[i] ^= u & v
            for i in each(ma):
                for jj in each(mb):
                    lo[i | jj] ^= o
        needs = [set(g) for g in grps]
        for need, block in zip(needs, stages):
            for _, ma, mb, _, _ in block:
                need.update(each(ma | mb))
        for k_l in range(1, 16):
            if lo[k_l] and not any(k_l in need for need in needs):
                idx_m = min(range(len(needs)), key=lambda i: len(low_dag(needs[i] | {k_l})))
                needs[idx_m].add(k_l)
        jobs = []
        for need, block in zip(needs, stages):
            seq = low_dag(need)
            drop = {}
            for k_l, u, v in seq:
                for p in (u, v):
                    if p in need or p.bit_count() != 2 or k_l.bit_count() != 3:
                        continue
                    if sum(p in t[1:] for t in seq) == 1:
                        drop[k_l] = p
            jobs.append((seq, list(block), drop))

        lo_c = lo.copy()
        # NOTE (HMR Phase-Exactness Theorem): Window MUST track all H=100 legal banks (0..99)
        # so every HMR phase cancels on bank h=99 as well! Stripping bank h=99 out of the write
        # tensor drops R: 99->98 (all write directions have bit 99 == 0) while leaving bank h=99
        # to be patched exactly by the 4-row I_99 AND network!
        e = Emit()
        e.public = 11 + 7 * j
        e.free = set(range(e.public, 128))
        e.ops.extend(word_cx_ops)
        W = Window136(e, 100, borrow_wires=borrow_wires, planted_high=[], t_mask=None, seed=seed)
        todo = sum([b for _, b, _ in jobs], [])
        started = False
        base_cap = len(W.base) + len(e.free)

        def focus(cap):
            wants = [v for p in todo for v in p[3:]] + [x_h for x_h in hi if W.pure.reduce(x_h)[0]]
            W.aim(wants, min(100, cap))
            return d._lookup(W.live)

        for seq, block, drop in jobs:
            cap = base_cap - len(seq)
            B = focus(cap) if (len(W.live) > cap or not started) else d._lookup(W.live)
            started = True
            wires = {1: 1, 2: 2, 4: 4, 8: 8}
            stack = {}
            for k_l, u, v in seq:
                q = e.scratch(wires[u], wires[v], "low")
                stack[k_l] = (q, wires[u], wires[v])
                wires[k_l] = 1 << q
                if k_l in drop:
                    p = drop[k_l]
                    e.undo(*stack.pop(p))
                    del wires[p]
            for k_l in wires:
                if lo_c[k_l]:
                    e.lin(wires[k_l], lo_c[k_l])
                    lo_c[k_l] = 0
            cap += len(drop)
            pending = block.copy()
            while pending:
                for p in pending.copy():
                    o, u, v, r, s = p
                    a0, b0 = d._solve(B, r), d._solve(B, s)
                    if a0 is None or b0 is None:
                        continue
                    e.gate(a0 ^ dot(v, wires), b0 ^ dot(u, wires), o << 11, "writes")
                    todo.remove(p)
                    pending.remove(p)
                if pending:
                    B = focus(cap)
            for k_l, node in reversed(list(stack.items())):
                if k_l in drop:
                    e.measure(node[0], [tuple(each(k_l))])
                else:
                    e.undo(*node)
        W.finish(hi, max_ccz=max_ccz)

        # Simulate main_ops on the 4 tail rows a=1584..1587 to obtain exact residue R_tail(l)!
        # Note: e.ops currently runs AFTER word_cx_ops; simulate on all 4 rows a=1584..1587 with word=0!
        # Wait: simpler & exact — simulate the circuit e.ops[len(word_cx_ops):] on a=1584..1587!
        q_sim = [0] * 128
        for b in range(11):
            q_sim[b] = sum((((1584 + l) >> b) & 1) << l for l in range(4))
        for op in e.ops[len(word_cx_ops) :]:
            tag = op[0]
            r = op[1:]
            if tag == "X":
                q_sim[r[0]] ^= 0xF
            elif tag == "CX":
                q_sim[r[1]] ^= q_sim[r[0]]
            elif tag == "CCX":
                q_sim[r[2]] ^= q_sim[r[0]] & q_sim[r[1]]
            elif tag == "HMR":
                q_sim[r[0]] = 0
        # Compute desired residual on rows 1584..1587 in transformed word basis:
        # res_bits[l] (35-bit mask) = delta_t[1584+l] ^ main_out[l]
        res_4 = [0] * 4
        for l in range(4):
            got_mask = sum(((q_sim[11 + b] >> l) & 1) << b for b in range(35))
            want_mask = sum(int(dt_bits[1584 + l, b]) << b for b in range(35))
            res_4[l] = want_mask ^ got_mask

        # Convert 4-row truth table res_4[0..3] to ANF over (l0, l1):
        c0 = res_4[0]
        c1 = res_4[0] ^ res_4[1]
        c2 = res_4[0] ^ res_4[2]
        c3 = res_4[0] ^ res_4[1] ^ res_4[2] ^ res_4[3]

        # Emit exact 4-row tail patch on h=99!
        # On a in [0..1587], h=99 (0b1100011) <=> q10 & q9 & q5 & q4!
        # Cost: q_hi1 = q10 & q9 (1 CCX), q_hi2 = q5 & q4 (1 CCX), q_I99 = q_hi1 & q_hi2 (1 CCX)
        # + q_l0 = q_I99 & q0 (1 CCX), q_l1 = q_I99 & q1 (1 CCX), q_l01 = q_l0 & q1 (1 CCX) = 6 CCX
        # (Wait: if q_hi1 and q_hi2 are computed cleanly via 3 CCX total for I_99, total tail patch = 6 CCX
        # OR 4 CCX if we inject q_I99 right before finishing W while q10&q9 and q5&q4 are live —
        # let's check BOTH: clean 6-CCX standalone patch vs 4-CCX fused patch!)
        # Actually we can fuse q10&q9 and q5&q4 directly from scratch (6 CCX) OR check how many CCX if fused (-2 CCX)!
        q_a = e.scratch(1 << 10, 1 << 9, "tail_peel")
        q_b = e.scratch(1 << 5, 1 << 4, "tail_peel")
        q_i99 = e.scratch(1 << q_a, 1 << q_b, "tail_peel")
        if c0:
            e.lin(1 << q_i99, c0)
        q_l0 = None
        if c1 or c3:
            q_l0 = e.scratch(1 << q_i99, 1 << 0, "tail_peel")
            if c1:
                e.lin(1 << q_l0, c1)
        q_l1 = None
        if c2:
            q_l1 = e.scratch(1 << q_i99, 1 << 1, "tail_peel")
            e.lin(1 << q_l1, c2)
        q_l01 = None
        if c3:
            q_l01 = e.scratch(1 << q_l0, 1 << 1, "tail_peel")
            e.lin(1 << q_l01, c3)
        if q_l01 is not None:
            e.undo(q_l01, 1 << q_l0, 1 << 1)
        if q_l1 is not None:
            e.undo(q_l1, 1 << q_i99, 1 << 1)
        if q_l0 is not None:
            e.undo(q_l0, 1 << q_i99, 1 << 0)
        e.undo(q_i99, 1 << q_a, 1 << q_b)
        e.undo(q_b, 1 << 5, 1 << 4)
        e.undo(q_a, 1 << 10, 1 << 9)

        e.ops.extend(reversed(word_cx_ops))
        assert len(e.free) == 128 - e.public
        nx = sum(o[0] == "CCX" for o in e.ops)
        nz = sum(o[0] == "CCZ" for o in e.ops)
        exp_c = nx + 0.5 * nz
        if best_main is None or exp_c < best_main[0]:
            raw = serialize_ops(e.ops, j=j, ns=11)
            meta = dict(
                engine="engine47_tail_peel_h99",
                A=a, J=j, H_main=99, rank=len(fan), L=len(active),
                mode=mode, plan_name=plan_name, dts=dts,
                components=dict(e.stats),
                ccx=nx, ccz_if=nz, expected_one_way=exp_c,
                tail_patch_ccx=e.stats.get("tail_peel", 0),
                fused_lower_bound=exp_c - 2.0,  # if q10&q9 and q5&q4 reused from W.base
                seconds=round(time.monotonic() - t0, 2),
                peak_rss_mb=round(peak_rss_bytes() / 1e6, 2),
            )
            best_main = (exp_c, raw, meta)

    assert best_main is not None
    return best_main[1], best_main[2], mode
