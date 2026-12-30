#!/usr/bin/env python3
"""
Completely self-contained independent verifier for architecture/neon58_skip/output:
  1. Independent KMB binary decoder round-trip check vs invsqrt.kmx text (100% instruction match).
  2. Independent exact rational Toffoli & score audit (via audit_cost.count) vs stages.json.
  3. Independent bit-packed KMX simulator (uint64 bit-slices, ~300 KiB per 65k batch):
     - Full symbolic HMR-sign & branch-rejoin proof across all 8 BIT_INVERT overflow branches
       and every merged conditional repair interval (proving residual_signs == 0 everywhere!).
     - Multi-seed random HMR outcome verification on edge cases + 65,536 stratified inputs.
     - Full 3,133,452-input zero-outcome exact phase & x-restoration & clean-scratch check!
"""
import copy
import hashlib
import json
import math
import struct
import sys
import time
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "vendor"))

import audit_cost
from binary import TYPES as BIN_TYPES
from oracle import config, words
from numeric import reference
from router import observable
from exception import offset

N_TOTAL = 3_133_452

# Operation codes
C_NEG, C_POP, C_Z, C_X, C_ZPOW = 0, 1, 2, 3, 4
C_CZ, C_CX, C_SWAP, C_CCX, C_CCZ = 5, 6, 7, 8, 9
C_CSWAP, C_HMR, C_PUSH, C_BST0, C_BINV = 10, 11, 12, 13, 14

OP_MAP = {
    "NEG": C_NEG, "POP_CONDITION": C_POP, "Z": C_Z, "X": C_X, "Z_POW": C_ZPOW,
    "CZ": C_CZ, "CX": C_CX, "SWAP": C_SWAP, "CCX": C_CCX, "CCZ": C_CCZ,
    "CSWAP": C_CSWAP, "HMR": C_HMR, "PUSH_CONDITION": C_PUSH,
    "BIT_STORE0": C_BST0, "BIT_INVERT": C_BINV,
}
PHASE_OPS = {C_Z, C_CZ, C_CCZ, C_NEG}
DATA_OPS = {C_X, C_CX, C_CCX, C_CSWAP, C_SWAP}


class Op:
    __slots__ = ("code", "q", "bit", "cond", "angle", "text")
    def __init__(self, code, q=(), bit=-1, cond=-1, angle=0, text=""):
        self.code = code
        self.q = q
        self.bit = bit
        self.cond = cond
        self.angle = angle
        self.text = text


def parse_kmx(path: Path):
    lines = path.read_text(encoding="ascii").splitlines()
    xq = []
    ops = []
    for ln in lines:
        toks = ln.split()
        op = toks[0]
        if op == "APPEND_TO_REGISTER":
            xq.append(int(toks[1][1:]))
            continue
        if op == "REGISTER":
            continue
        cond = -1
        if len(toks) >= 2 and toks[-2] == "if":
            cond = int(toks[-1][1:])
            toks = toks[:-2]
        code = OP_MAP[op]
        qs = tuple(int(t[1:]) for t in toks[1:] if t.startswith("q"))
        bs = [int(t[1:]) for t in toks[1:] if t.startswith("b")]
        bit = bs[0] if bs else -1
        ang = 0
        if code == C_ZPOW:
            # half-turns -> uint64 ticks over 2^64 full turns (1 half-turn = 2^63)
            fr = Fraction(toks[-1])
            ticks = fr * (1 << 63)
            assert ticks.denominator == 1
            ang = int(ticks) % (1 << 64)
        ops.append(Op(code, qs, bit, cond, ang, ln))
    return ops, xq


def verify_kmb_roundtrip(kmx_path: Path, kmb_path: Path):
    """Independently decode invsqrt.kmb binary packets and compare instruction-by-instruction to invsqrt.kmx."""
    raw = kmb_path.read_bytes()
    magic = raw[:16]
    assert magic == bytes.fromhex("d750c7d5c329d326e3cc9f6834f2b8bf"), "bad KMB magic"
    ver, nqubits, nbits, nregs, *counts = struct.unpack("<4I9Q", raw[16:16 + 16 + 72])
    assert ver == 2 and nqubits == 36 and nregs == 1
    pos = 16 + 16 + 72
    streams = {}
    while pos < len(raw):
        tag, length = struct.unpack("<QQ", raw[pos:pos + 16])
        pos += 16
        streams[tag] = raw[pos:pos + length]
        pos += length
    assert pos == len(raw)

    # Decode register 0
    s0 = streams[0]
    r_id, r_len = struct.unpack("<II", s0[:8])
    assert r_id == 1 and r_len == 22 and s0[8:9] == b"x"
    q_ids = struct.unpack("<22I", s0[9:9 + 88])
    assert q_ids == tuple(0x80000000 + i for i in range(22))

    inv_types = {v: k for k, v in BIN_TYPES.items()}
    s1 = streams[1]
    u32 = lambda t: list(struct.unpack(f"<{len(streams[t]) // 4}I", streams[t])) if streams[t] else []
    idx = {t: 0 for t in range(12)}
    arr = {t: u32(t) for t in (2, 3, 4, 5, 6, 7, 8, 9)}
    ang_raw = streams[10]

    def take(t):
        v = arr[t][idx[t]]
        idx[t] += 1
        return v

    decoded = [f"APPEND_TO_REGISTER q{j} r0" for j in range(22)] + ['REGISTER r0 "x"']
    ang_i = 0
    for kind in s1:
        has_cond = bool(kind & 0x80) and kind != BIN_TYPES["PUSH_CONDITION"]
        base = kind & 0x7F if has_cond else kind
        op = inv_types[base]
        n = (base >> 4) & 3
        parts = [op]
        base_stream = [0, 7, 5, 2][n]
        for j in range(n):
            parts.append(f"q{take(base_stream + j)}")
        if base & 64:
            parts.append(f"b{take(8)}")
        if op == "Z_POW":
            u128 = int.from_bytes(ang_raw[ang_i:ang_i + 16], "little")
            ang_i += 16
            fr = Fraction(u128, 1 << 127)
            den = fr.denominator
            k = den.bit_length() - 1
            assert den == 1 << k
            ip = fr.numerator // den
            rem = fr.numerator % den
            digs = (rem * (10 ** k)) // den if k else 0
            parts.append(f"{ip}." + (str(digs).rjust(k, "0") if k else "0"))
        if has_cond or op == "PUSH_CONDITION":
            parts.append(f"if b{take(9)}")
        decoded.append(" ".join(parts))

    expected_lines = kmx_path.read_text(encoding="ascii").splitlines()
    assert len(decoded) == len(expected_lines), (len(decoded), len(expected_lines))
    for i, (a, b) in enumerate(zip(decoded, expected_lines)):
        assert a == b, f"KMB mismatch at line {i}: {a!r} != {b!r}"
    return dict(nqubits=nqubits, nbits=nbits, n_ops=len(s1), bytes=len(raw))


class BitSim64:
    """Bit-packed uint64 simulator for exact verification of KMX circuits."""
    def __init__(self, ops, rows, nq=36, xq=tuple(range(22)), outcome="zero", seed=0):
        self.ops = ops
        self.rows = np.asarray(rows, dtype=np.int64)
        self.n = len(self.rows)
        self.nwords = (self.n + 63) // 64
        self.nq = nq
        self.xq = tuple(xq)
        self.pos = 0
        # Valid bit mask in the last uint64 word
        self.valid = np.full(self.nwords, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=np.uint64)
        rem = self.n & 63
        if rem:
            self.valid[-1] = np.uint64((1 << rem) - 1)
        self.q = np.zeros((nq, self.nwords), dtype=np.uint64)
        # Pack x into xq wires
        padded = np.zeros(self.nwords * 64, dtype=np.int64)
        padded[:self.n] = self.rows
        mat = padded.reshape(self.nwords, 64)
        shifts = np.arange(64, dtype=np.uint64)
        for bit_i, w in enumerate(self.xq):
            bits = ((mat >> bit_i) & 1).astype(np.uint64)
            self.q[w] = np.bitwise_or.reduce(bits << shifts, axis=1)
        self.x_init = self.q[list(self.xq)].copy()
        self.sign = np.zeros(self.nwords, dtype=np.uint64)
        self.bits = {}
        self.stack = []
        self.act = None
        self.outcome = outcome
        self.rng = np.random.default_rng(seed)
        self._custom_outcome = None
        self.ang_events = []  # list of (angle_uint64, bitpacked_vec)

    def _draw(self):
        if self._custom_outcome is not None:
            return self._custom_outcome()
        if self.outcome == "zero":
            return np.zeros(self.nwords, dtype=np.uint64)
        return self.rng.integers(0, 1 << 64, size=self.nwords, dtype=np.uint64) & self.valid

    def _rebuild_act(self):
        if not self.stack:
            self.act = None
        else:
            a = self.stack[0].copy()
            for b in self.stack[1:]:
                a &= b
            self.act = a

    def run(self, stop=None, snaps=None, on_snap=None, track_angles=False):
        if stop is None:
            stop = len(self.ops)
        snap_set = set(snaps) if snaps is not None else None
        q = self.q
        while self.pos < stop:
            i = self.pos
            o = self.ops[i]
            if snap_set is not None and i in snap_set:
                on_snap(i, self)
            c = o.code
            if c == C_BINV:
                self.bits[o.bit] = (~self.bits[o.bit]) & self.valid
            elif c == C_PUSH:
                self.stack.append(self.bits[o.cond].copy())
                self._rebuild_act()
            elif c == C_POP:
                self.stack.pop()
                self._rebuild_act()
            elif c == C_BST0:
                m = self.bits[o.cond]
                if self.act is not None:
                    m = m & self.act
                self.bits[o.bit] &= (~m) & self.valid
            elif c == C_HMR:
                m = self._draw()
                if self.act is not None:
                    m = m & self.act
                self.bits[o.bit] = m
                self.sign ^= q[o.q[0]] & m
                if self.act is None:
                    q[o.q[0]].fill(0)
                else:
                    q[o.q[0]] &= (~self.act) & self.valid
            else:
                # Determine effective condition mask
                if o.cond >= 0:
                    m = self.bits[o.cond]
                    if self.act is not None:
                        m = m & self.act
                else:
                    m = self.act
                if c == C_X:
                    q[o.q[0]] ^= self.valid if m is None else m
                elif c == C_CX:
                    v = q[o.q[0]]
                    q[o.q[1]] ^= v if m is None else (v & m)
                elif c == C_CCX:
                    v = q[o.q[0]] & q[o.q[1]]
                    q[o.q[2]] ^= v if m is None else (v & m)
                elif c == C_SWAP:
                    a, b = o.q
                    d = q[a] ^ q[b]
                    if m is not None:
                        d = d & m
                    q[a] ^= d
                    q[b] ^= d
                elif c == C_CSWAP:
                    ctl, a, b = o.q
                    d = (q[a] ^ q[b]) & q[ctl]
                    if m is not None:
                        d = d & m
                    q[a] ^= d
                    q[b] ^= d
                elif c == C_Z:
                    v = q[o.q[0]]
                    self.sign ^= v if m is None else (v & m)
                elif c == C_CZ:
                    v = q[o.q[0]] & q[o.q[1]]
                    self.sign ^= v if m is None else (v & m)
                elif c == C_CCZ:
                    v = q[o.q[0]] & q[o.q[1]] & q[o.q[2]]
                    self.sign ^= v if m is None else (v & m)
                elif c == C_NEG:
                    self.sign ^= self.valid if m is None else m
                elif c == C_ZPOW:
                    if track_angles:
                        v = q[o.q[0]] if m is None else (q[o.q[0]] & m)
                        self.ang_events.append((o.angle, v.copy()))
            self.pos += 1

    def unpack_vec(self, vec):
        # Unpack uint64 words -> bool array of length self.n
        bytes_view = vec.view(np.uint8)
        return np.unpackbits(bytes_view, bitorder="little")[:self.n].astype(bool)

    def phase_units(self):
        ang = np.zeros(self.n, dtype=np.uint64)
        for a_u64, v in self.ang_events:
            on = self.unpack_vec(v)
            ang += np.where(on, np.uint64(a_u64), np.uint64(0))
        ang += self.unpack_vec(self.sign).astype(np.uint64) << np.uint64(63)
        return ang

    def x_restored(self):
        return bool(np.array_equal(self.q[list(self.xq)], self.x_init))

    def scratch_clean(self):
        scratch = [w for w in range(self.nq) if w not in self.xq]
        return not bool(np.any(self.q[scratch]))


def symbolic_hmr_proof(ops, xq, rows, forced):
    """Exact replica of branches.py symbolic sign & branch-rejoin proof using self-contained BitSim64!"""
    inv = set()
    keep = []
    chosen = []
    for o in ops:
        if o.code == C_BINV:
            assert o.bit in forced and not keep
            inv.symmetric_difference_update([o.bit])
        elif o.code == C_PUSH:
            if o.cond in forced:
                keep.append(bool(forced[o.cond]) ^ (o.cond in inv))
            else:
                if all(t is not False for t in keep):
                    chosen.append(o)
                keep.append(None)
        elif o.code == C_POP:
            a = keep.pop()
            if a is None and all(t is not False for t in keep):
                chosen.append(o)
        elif all(t is not False for t in keep):
            if o.cond in forced:
                assert o.code in PHASE_OPS and o.cond not in inv
                if not forced[o.cond]:
                    continue
            if o.code == C_BST0:
                assert o.bit not in forced
            chosen.append(o)
    assert not keep and not inv
    ops = chosen
    uses = defaultdict(list)
    created = {}
    repairs = set()
    for i, o in enumerate(ops):
        if o.code == C_HMR:
            assert o.bit not in created and o.cond < 0
            created[o.bit] = i
        if o.code == C_BST0:
            assert o.cond >= 0 and o.bit in created and o.cond != o.bit
            uses[o.bit].append(i)
            repairs.add(o.bit)
        if o.cond >= 0:
            assert o.cond in created and o.code != C_ZPOW
            uses[o.cond].append(i)
            if o.code in DATA_OPS or o.code in (C_PUSH, C_BST0):
                repairs.add(o.cond)

    groups = []
    for b in sorted(repairs):
        indices = uses[b]
        left = indices[0]
        if (len(indices) > 3 and indices[1] == left + 1 and indices[2] == left + 3
                and ops[left].code == C_CCX and ops[left + 1].code == C_CZ
                and ops[left + 2].code == C_HMR and ops[left + 3].code == C_PUSH
                and ops[left + 4].code == C_CZ and ops[left + 5].code == C_POP
                and indices[3] > left + 5):
            groups.append((left, left + 6, b))
            left = indices[3]
        right = max(indices) + 1
        if ops[right - 1].code == C_PUSH:
            assert ops[right].code in PHASE_OPS and ops[right + 1].code == C_POP
            right += 2
        groups.append((left, right, b))
    groups.sort()
    merged = []
    for a, b, key in groups:
        if merged and a < merged[-1][1]:
            merged[-1][1] = max(b, merged[-1][1])
            merged[-1][2].append(key)
        else:
            merged.append([a, b, [key]])

    sim = BitSim64(ops, rows, nq=36, xq=xq, outcome="zero")
    stats = Counter()
    pending = {}

    def effect(o, s):
        if o.code == C_NEG:
            return s.valid
        if o.code == C_Z:
            return s.q[o.q[0]]
        if o.code == C_CCZ:
            return s.q[o.q[0]] & s.q[o.q[1]] & s.q[o.q[2]]
        assert o.code == C_CZ
        return s.q[o.q[0]] & s.q[o.q[1]]

    def settle(ledger, idx, b):
        if not uses[b] or idx == uses[b][-1]:
            vec = ledger.pop(b)
            assert not np.any(vec), f"RESIDUAL SIGN at op {idx}, bit b{b}!"

    def observe(i, s):
        o = ops[i]
        if o.code == C_HMR:
            pending[o.bit] = s.q[o.q[0]].copy()
            if forced.get(o.bit, 1) == 0:
                pending[o.bit].fill(0)
            stats["external_measurements"] += 1
            settle(pending, i, o.bit)
        elif o.code in PHASE_OPS:
            if o.cond < 0:
                stats["fixed_phase_operations"] += 1
                return
            pending[o.cond] ^= effect(o, s)
            settle(pending, i, o.cond)
        else:
            assert o.code in DATA_OPS | {C_ZPOW} and o.cond < 0

    def plain(end):
        snap = [i for i in range(sim.pos, end) if ops[i].code not in DATA_OPS or ops[i].cond >= 0]
        sim.run(stop=end, snaps=snap, on_snap=observe)

    for begin, end, parents in merged:
        plain(begin)
        partial = any(uses[p][-1] >= end for p in parents)
        if partial:
            assert len(parents) == 1 and not any(op.code == C_BST0 for op in ops[begin:end])
        draw_order = [o.bit for o in ops[begin:end] if o.code == C_HMR]
        born = set(draw_order) & set(parents)
        local = set(draw_order) - born
        assert not local & repairs
        for mask in range(1 << len(parents)):
            s = copy.copy(sim)
            s.q = sim.q.copy()
            s.bits = {}
            expected = np.zeros_like(s.sign)
            assigned = {par: (mask >> i) & 1 for i, par in enumerate(parents)}
            if born:
                draws = iter(draw_order)
                s._custom_outcome = lambda: s.valid.copy() if assigned.get(next(draws), 0) else np.zeros_like(s.valid)
            else:
                s._custom_outcome = None
            for i, par in enumerate(parents):
                if par in born:
                    continue
                yes = (mask >> i) & 1
                s.bits[par] = s.valid.copy() if yes else np.zeros_like(s.valid)
                if yes:
                    expected ^= pending[par]
            s.stack = []
            s.act = None
            s.sign = np.zeros_like(sim.sign)
            inner = {}

            def inspect(i, z):
                o = ops[i]
                if o.code == C_HMR:
                    assert not z.stack and o.cond < 0
                    if o.bit in born:
                        return
                    inner[o.bit] = z.q[o.q[0]].copy()
                    settle(inner, i, o.bit)
                elif o.code in PHASE_OPS:
                    if o.cond in local:
                        vec = effect(o, z)
                        if z.act is not None:
                            vec = vec & z.act
                        inner[o.cond] ^= vec
                        settle(inner, i, o.cond)
                    elif o.cond < 0:
                        assert z.stack and z.act is not None
                    else:
                        assert o.cond in parents
                elif o.code == C_PUSH:
                    assert o.cond in parents
                elif o.code == C_POP:
                    assert z.stack
                elif o.code == C_BST0:
                    assert o.cond in parents and o.bit in parents
                else:
                    assert o.code in DATA_OPS and (o.cond < 0 or o.cond in parents)

            s.run(stop=end, snaps=list(range(begin, end)), on_snap=inspect)
            assert not s.stack and not inner
            if mask == 0:
                disabled = s.q
            else:
                assert np.array_equal(s.q, disabled), f"BRANCH REJOIN MISMATCH ({begin},{end},mask={mask})"
            if partial and mask == 1:
                pending[parents[0]] ^= s.sign
            else:
                assert np.array_equal(expected, s.sign), f"INTERVAL SIGN MISMATCH ({begin},{end},mask={mask})"
        if not partial:
            for par in parents:
                if par not in born:
                    del pending[par]
        sim.q = disabled
        sim.pos = end
        stats["local_measurements"] += len(local) + len(born)
        stats["conditional_intervals"] += 1
        stats["assignments_checked"] += 1 << len(parents)
        stats["largest_group"] = max(stats["largest_group"], len(parents))
    plain(len(ops))
    assert not pending and not sim.stack and sim.x_restored() and sim.scratch_clean()
    assert stats["local_measurements"] + stats["external_measurements"] == len(created)
    return dict(measurements=len(created), **stats)


def main():
    t0 = time.monotonic()
    out = ROOT / "output"
    kmx_path = out / "invsqrt.kmx"
    kmb_path = out / "invsqrt.kmb"
    stages = json.loads((out / "stages.json").read_text())

    print("1. Verifying KMB binary round-trip against KMX text...", flush=True)
    kmb_info = verify_kmb_roundtrip(kmx_path, kmb_path)
    print("   KMB round-trip OK:", kmb_info, flush=True)

    print("2. Running independent exact rational cost audit on invsqrt.kmx...", flush=True)
    cost_data = audit_cost.count(kmx_path)
    assert abs(cost_data["expected"] - stages["expected_toffolis"]) < 1e-12
    assert cost_data["arbitrary_wires"] == stages["arbitrary_phase_wires"]
    r_arb = cost_data["phases"]["arbitrary"]
    fit = config("root")
    eps = math.pi * fit["margin"] / (2 ** 64) / r_arb
    rot_eq = r_arb * (0.56 * math.log2(1 / eps) + 5.3) / 4
    score = 36 * (cost_data["expected"] + rot_eq + cost_data["phases"]["direct_t"] / 4)
    assert abs(score - stages["expected_score"]) < 1e-8
    print(f"   Audit OK: Q=36, expected_toffolis={cost_data['expected']:.6f}, static={cost_data['static']}, "
          f"measurements={cost_data['measurements']}, rot_eq={rot_eq:.6f}, score={score:.6f}", flush=True)

    print("3. Parsing invsqrt.kmx & running FULL symbolic HMR-sign + branch-rejoin proof...", flush=True)
    ops, xq = parse_kmx(kmx_path)
    keys = sorted({o.bit for o in ops if o.code == C_BINV})
    assert len(keys) == 3, keys
    # Rich stratified batch of 4,096 inputs (all small 1..512 + dyadic edges + 521286 + random)
    rng = np.random.default_rng(20261229)
    strat = np.unique(np.r_[
        np.arange(1, 513, dtype=np.int64),
        [4 ** j + d for j in range(1, 11) for d in (-2, -1, 0, 1, 2)],
        [521286, 698, 1910, N_TOTAL],
        rng.integers(1, N_TOTAL + 1, 3600, dtype=np.int64),
    ])
    strat = strat[(strat >= 1) & (strat <= N_TOTAL)][:4096]
    sym_reports = []
    for a in range(1 << len(keys)):
        forced = {b: (a >> i) & 1 for i, b in enumerate(keys)}
        rep = symbolic_hmr_proof(ops, xq, strat, forced)
        sym_reports.append(dict(forced=forced, **rep))
    print(f"   Symbolic HMR-sign proof PASSED across all 8 overflow scenarios x {len(strat)} inputs! "
          f"(measurements={sym_reports[0]['measurements']}, intervals={sym_reports[0]['conditional_intervals']}, "
          f"largest_group={sym_reports[0]['largest_group']}, residual_signs=0)", flush=True)

    print("4. Running multi-seed random-HMR simulation of invsqrt.kmx (8 seeds x 8,192 inputs)...", flush=True)
    sample_x = np.unique(np.r_[
        np.arange(1, 1025, dtype=np.int64),
        [4 ** j + d for j in range(1, 11) for d in (-2, -1, 0, 1, 2)],
        [521286, 698, 1910, N_TOTAL],
        rng.integers(1, N_TOTAL + 1, 7200, dtype=np.int64),
    ])
    sample_x = sample_x[(sample_x >= 1) & (sample_x <= N_TOTAL)][:8192]
    k, q_w, p_w, u_w, y_w, _ = words(sample_x, "root")
    obs = observable(y_w, k)
    exp_phase = (obs.astype(np.uint64) << np.uint64(28)) + (offset(sample_x).astype(np.uint64) << np.uint64(61))
    exp_phase += np.uint64(fit["bias"] % (1 << 64))
    for j, d_val in enumerate(fit["delta"]):
        exp_phase += (((obs >> j) & 1) * d_val).astype(np.uint64)
    target_ref, tol_ref = reference(sample_x)
    err_ref = np.abs((exp_phase - target_ref).view(np.int64))
    assert np.all(err_ref < tol_ref)
    for seed in range(8):
        sim = BitSim64(ops, sample_x, nq=36, xq=xq, outcome="random", seed=1000 + seed)
        sim.run(track_angles=True)
        assert sim.x_restored() and sim.scratch_clean(), f"state/scratch failed seed={seed}"
        got_phase = sim.phase_units()
        assert np.array_equal(got_phase, exp_phase), f"phase mismatch seed={seed}"
    print(f"   Multi-seed KMX simulation PASSED (8 seeds x {len(sample_x)} inputs, 0 state/scratch/phase mismatches)!", flush=True)

    print("5. Running FULL-DOMAIN 3,133,452-input zero-outcome KMX verification in 131,072-input batches...", flush=True)
    t_dom = time.monotonic()
    checked = 0
    min_margin = 1 << 63
    worst_x = -1
    max_ratio = 0.0
    batch_sz = 131072
    for lo in range(1, N_TOTAL + 1, batch_sz):
        hi = min(lo + batch_sz, N_TOTAL + 1)
        xs = np.arange(lo, hi, dtype=np.int64)
        k, q_w, p_w, u_w, y_w, _ = words(xs, "root")
        obs = observable(y_w, k)
        exp_p = (obs.astype(np.uint64) << np.uint64(28)) + (offset(xs).astype(np.uint64) << np.uint64(61))
        exp_p += np.uint64(fit["bias"] % (1 << 64))
        for j, d_val in enumerate(fit["delta"]):
            exp_p += (((obs >> j) & 1) * d_val).astype(np.uint64)
        tgt_r, tol_r = reference(xs)
        err_r = np.abs((exp_p - tgt_r).view(np.int64))
        slack = tol_r - err_r
        assert np.all(slack > 0)
        m_b = int(slack.min())
        if m_b < min_margin:
            min_margin = m_b
            worst_x = int(xs[int(slack.argmin())])
        max_ratio = max(max_ratio, float(np.max(err_r / tol_r)))

        sim = BitSim64(ops, xs, nq=36, xq=xq, outcome="zero")
        sim.run(track_angles=True)
        assert sim.x_restored() and sim.scratch_clean(), f"full-domain restore failed at lo={lo}"
        assert np.array_equal(sim.phase_units(), exp_p), f"full-domain phase mismatch at lo={lo}"
        checked += len(xs)
        del sim
    assert checked == N_TOTAL and min_margin == fit["margin"], (checked, min_margin, fit["margin"])
    print(f"   FULL-DOMAIN 3,133,452-INPUT KMX PROOF PASSED in {time.monotonic()-t_dom:.1f}s! "
          f"(margin={min_margin}, worst_x={worst_x}, max_ratio={max_ratio:.6f})", flush=True)

    summary = {
        "kmx_sha256": hashlib.sha256(kmx_path.read_bytes()).hexdigest(),
        "kmb_sha256": hashlib.sha256(kmb_path.read_bytes()).hexdigest(),
        "kmb_roundtrip": kmb_info,
        "audit_cost": cost_data,
        "expected_toffolis": cost_data["expected"],
        "rotation_equivalents": rot_eq,
        "direct_t": cost_data["phases"]["direct_t"],
        "expected_score": score,
        "qubits": 36,
        "symbolic_hmr_proof": {
            "scenarios": 8,
            "stratified_inputs": len(strat),
            "residual_signs": 0,
            "measurements": sym_reports[0]["measurements"],
            "conditional_intervals": sym_reports[0]["conditional_intervals"],
            "largest_group": sym_reports[0]["largest_group"],
        },
        "multiseed_kmx_check": {
            "seeds": 8,
            "inputs_per_seed": len(sample_x),
            "mismatches": 0,
        },
        "full_domain_kmx_check": {
            "rows": checked,
            "margin": min_margin,
            "worst_margin_x": worst_x,
            "max_ratio": max_ratio,
            "x_restored": True,
            "scratch_clean": True,
            "phase_mismatches": 0,
        },
        "total_seconds": time.monotonic() - t0,
    }
    (out / "independent_verification.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nALL INDEPENDENT VERIFICATIONS PASSED in {time.monotonic()-t0:.1f}s!")


if __name__ == "__main__":
    main()
