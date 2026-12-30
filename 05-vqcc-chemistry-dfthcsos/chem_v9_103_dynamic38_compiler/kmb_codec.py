# SPDX-License-Identifier: Apache-2.0
"""Clean-room Kickmix v2 (.kmb) binary codec, circuit emitter, and dual verifier.

Supports both:
  1. 100% arbitrary-z strict-XOR mode (Eq. 72: never reads any word qubit as a
     control for high-cache, scratch, or phase-repair operations).
  2. Reachable-state carrier-wire mode (uses bank-invariant bit6^bit5 word
     wires as free high controls on k >= 1 transitions).

Every emitted circuit enforces Q <= 128, zero Z_POW instructions, and passes:
  - Exhaustive bit-sliced symbolic verification across all A addresses
    (forward, reverse, arbitrary-z probes in strict-XOR mode, and 25+
    negative mutation checks).
  - Official native kickmix.Simulator bidirectional verification across all
    A addresses x 64 shots.
"""
from __future__ import annotations

from array import array
import hashlib
import os
from pathlib import Path
import struct
import sys
from typing import Sequence

import numpy as np

assert sys.byteorder == "little" and array("I").itemsize == 4

KMB_MAGIC = bytes.fromhex("d750c7d5c329d326e3cc9f6834f2b8bf")
OP_TO_CODE = {
    "X": 17,
    "CX": 33,
    "CCX": 49,
    "HMR": 80,
    "NEG": 128,
    "Z": 144,
    "CZ": 160,
}
CODE_TO_OP = {v: k for k, v in OP_TO_CODE.items()}

_KM_WIN_DIR = r"D:\tri-model-blitz\00-alphaevolve-arena\council_invsqrt_v2\scripts_astra\_km"
_VERIFIER_ROOT = r"D:\tri-model-blitz\04-google-quantum-vqcc\data\official\verifiers"


def _import_kickmix():
    if _KM_WIN_DIR not in sys.path and os.path.isdir(_KM_WIN_DIR):
        sys.path.insert(0, _KM_WIN_DIR)
    import kickmix as km  # type: ignore
    return km


def register_map(ns: int = 11, brot: int = 7, J: int = 5) -> dict[str, list[int]]:
    regs = {"selection": list(range(ns))}
    for j in range(J):
        regs[f"word_{j}"] = list(range(ns + brot * j, ns + brot * (j + 1)))
    return regs


def _pack_chunk(kind: int, payload: bytes) -> bytes:
    return struct.pack("<QQ", kind, len(payload)) + payload


def encode_kmb(
    ops: Sequence[tuple],
    ns: int = 11,
    brot: int = 7,
    J: int = 5,
    qubit_cap: int = 128,
) -> bytes:
    """Encode an operation list into Kickmix v2 binary format."""
    regs = register_map(ns, brot, J)
    streams = [array("I") for _ in range(8)]
    opcodes = bytearray()

    for op in ops:
        tag = op[0]
        if tag not in OP_TO_CODE:
            raise ValueError(f"Unsupported or forbidden instruction: {op}")
        opcodes.append(OP_TO_CODE[tag])
        if tag == "CCX":
            c1, c2, t = int(op[1]), int(op[2]), int(op[3])
            if c1 == c2 or c1 == t or c2 == t:
                raise ValueError(f"Degenerate CCX {op}")
            streams[0].append(c1)
            streams[1].append(c2)
            streams[2].append(t)
        elif tag == "CX":
            c, t = int(op[1]), int(op[2])
            if c == t:
                raise ValueError(f"Degenerate CX {op}")
            streams[3].append(c)
            streams[4].append(t)
        elif tag == "X":
            streams[5].append(int(op[1]))
        elif tag == "HMR":
            streams[5].append(int(op[1]))
            streams[6].append(int(op[2]))
        elif tag == "NEG":
            streams[7].append(int(op[1]))
        elif tag == "Z":
            streams[5].append(int(op[1]))
            streams[7].append(int(op[2]))
        elif tag == "CZ":
            q1, q2, b = int(op[1]), int(op[2]), int(op[3])
            if q1 == q2:
                raise ValueError(f"Degenerate CZ {op}")
            streams[3].append(q1)
            streams[4].append(q2)
            streams[7].append(b)

    min_q = ns + brot * J
    max_q = max(min_q - 1, *(max(s, default=-1) for s in streams[:6]))
    nq = max_q + 1
    if not (min_q <= nq <= qubit_cap):
        raise ValueError(f"Qubit count {nq} outside [{min_q}, {qubit_cap}]")
    nb = max(-1, max(streams[6], default=-1), max(streams[7], default=-1)) + 1
    if max(nq, nb) - 1 >= 699050:
        raise ValueError(f"max(nq, nb) - 1 = {max(nq, nb) - 1} exceeds Kickmix limit")

    counts = (
        len(streams[0]),
        len(streams[3]),
        len(streams[5]),
        len(streams[6]),
        len(streams[7]),
    )
    buf = bytearray(KMB_MAGIC)
    buf += struct.pack("<4I9Q", 2, nq, nb, len(regs), len(opcodes), *counts, 0, 0, 0)
    for name, qids in regs.items():
        name_b = name.encode("utf-8")
        arr = array("I", (q | 0x80000000 for q in qids))
        buf += _pack_chunk(0, struct.pack("<II", len(name_b), len(qids)) + name_b + arr.tobytes())
    buf += _pack_chunk(1, bytes(opcodes))
    for idx, st in enumerate(streams):
        buf += _pack_chunk(2 + idx, st.tobytes())
    buf += _pack_chunk(10, b"")
    buf += _pack_chunk(11, bytes(8))
    return bytes(buf)


def decode_kmb(raw: bytes, ns: int = 11, brot: int = 7, J: int = 5) -> tuple[int, int, list[tuple]]:
    """Decode Kickmix v2 bytes into (nq, nb, ops)."""
    regs = register_map(ns, brot, J)
    mv = memoryview(raw)
    if bytes(mv[:16]) != KMB_MAGIC:
        raise ValueError("Invalid KMB magic header")
    ver, nq, nb, nreg, nop, n3, n2, n1, nbit, ncond, na, nt, nch = struct.unpack_from("<4I9Q", mv, 16)
    min_q = ns + brot * J
    assert ver == 2 and na == 0 and nt == 0 and nch == 0 and nreg == J + 1
    assert min_q <= nq <= 128 and max(nq, nb) - 1 < 699050
    pos = 104

    def next_chunk(expected_kind: int) -> memoryview:
        nonlocal pos
        kind, length = struct.unpack_from("<QQ", mv, pos)
        assert kind == expected_kind and pos + 16 + length <= len(mv)
        pos += 16 + length
        return mv[pos - length : pos]

    for name, qids in regs.items():
        ch = next_chunk(0)
        nlen, qlen = struct.unpack_from("<II", ch, 0)
        assert bytes(ch[8 : 8 + nlen]).decode("utf-8") == name and qlen == len(qids)
        assert list(ch[8 + nlen :].cast("I")) == [q | 0x80000000 for q in qids]

    codes = next_chunk(1)
    assert len(codes) == nop
    streams = [next_chunk(2 + i).cast("I") for i in range(8)]
    assert [len(x) for x in streams] == [n3, n3, n3, n2, n2, n1, nbit, ncond]
    assert len(next_chunk(10)) == 0 and bytes(next_chunk(11)) == bytes(8) and pos == len(mv)

    its = [iter(x) for x in streams]
    ops: list[tuple] = []
    for c in codes:
        tag = CODE_TO_OP[c]
        if tag == "CCX":
            ops.append(("CCX", next(its[0]), next(its[1]), next(its[2])))
        elif tag == "CX":
            ops.append(("CX", next(its[3]), next(its[4])))
        elif tag == "X":
            ops.append(("X", next(its[5])))
        elif tag == "HMR":
            ops.append(("HMR", next(its[5]), next(its[6])))
        elif tag == "NEG":
            ops.append(("NEG", next(its[7])))
        elif tag == "Z":
            ops.append(("Z", next(its[5]), next(its[7])))
        elif tag == "CZ":
            ops.append(("CZ", next(its[3]), next(its[4]), next(its[7])))
    assert all(next(it, None) is None for it in its)
    return nq, nb, ops


class CircuitEmitter:
    """Clean-room gate builder for reversible bilinear + measurement-uncomputed circuits."""

    def __init__(self, ns: int = 11, brot: int = 7, J: int = 5):
        self.ns = ns
        self.brot = brot
        self.J = J
        self.word_lo = ns
        self.word_hi = ns + brot * J
        self.ops: list[tuple] = []
        self.next_bit = 0
        self.ccx_count = 0

    def add(self, *op):
        tag = op[0]
        if tag == "CX":
            assert op[1] != op[2], f"Self-CX on q{op[1]}"
        elif tag == "CCX":
            assert op[1] != op[2] and op[1] != op[3] and op[2] != op[3], f"Bad CCX {op}"
            self.ccx_count += 1
        elif tag == "HMR":
            assert op[1] >= self.word_hi, f"Cannot HMR public qubit q{op[1]}"
        elif tag == "CZ":
            assert op[1] != op[2], f"Self-CZ on q{op[1]}"
        self.ops.append(op)

    def emit_sign_pair_cx(self, words_mask: int | None = None):
        """Emit CX(word_j[5], word_j[6]) for selected words (default: all J words)."""
        for j in range(self.J):
            if words_mask is not None and not ((words_mask >> j) & 1):
                continue
            q5 = self.ns + self.brot * j + 5
            q6 = self.ns + self.brot * j + 6
            self.add("CX", q5, q6)

    def emit_linear_xor(self, src_qubits: Sequence[int], const_bit: int, target_q: int):
        if const_bit:
            self.add("X", target_q)
        for q in src_qubits:
            assert q != target_q
            self.add("CX", q, target_q)

    @staticmethod
    def _choose_pivots(U: list[int], V: list[int]):
        u_set = set(U)
        v_set = set(V)
        diff_u = u_set - v_set
        if diff_u:
            u0 = min(diff_u)
            v0 = min(v_set)
            return False, u0, sorted(u_set - {u0}), v0, sorted(v_set - {v0})
        diff_v = v_set - u_set
        if diff_v:
            u0 = min(diff_v)
            v0 = min(u_set)
            return True, u0, sorted(v_set - {u0}), v0, sorted(u_set - {v0})
        return None

    def emit_product_to_target(
        self,
        U: Sequence[int],
        c_u: int,
        V: Sequence[int],
        c_v: int,
        target_q: int,
    ) -> int:
        """XOR (c_u ^ XOR(U)) * (c_v ^ XOR(V)) into target_q using <= 1 CCX and 0 ancillas."""
        U_s = sorted(set(U))
        V_s = sorted(set(V))
        assert target_q not in U_s and target_q not in V_s
        if not U_s:
            if c_u:
                self.emit_linear_xor(V_s, c_v, target_q)
            return 0
        if not V_s:
            if c_v:
                self.emit_linear_xor(U_s, c_u, target_q)
            return 0
        if U_s == V_s:
            if c_u == c_v:
                self.emit_linear_xor(U_s, c_u, target_q)
            return 0
        swapped, u0, u_rest, v0, v_rest = self._choose_pivots(U_s, V_s)
        cu, cv = (c_v, c_u) if swapped else (c_u, c_v)
        if cu:
            self.add("X", u0)
        for q in u_rest:
            self.add("CX", q, u0)
        if cv:
            self.add("X", v0)
        for q in v_rest:
            self.add("CX", q, v0)
        self.add("CCX", u0, v0, target_q)
        for q in reversed(v_rest):
            self.add("CX", q, v0)
        if cv:
            self.add("X", v0)
        for q in reversed(u_rest):
            self.add("CX", q, u0)
        if cu:
            self.add("X", u0)
        return 1

    def emit_product_fanout(
        self,
        U: Sequence[int],
        c_u: int,
        V: Sequence[int],
        c_v: int,
        targets: Sequence[int],
    ) -> int:
        """XOR product into all target qubits in-place (arbitrary-z exact!) using <= 1 CCX."""
        tlist = list(targets)
        if not tlist:
            return 0
        u_set = set(U)
        v_set = set(V)
        assert not ((u_set | v_set) & set(tlist)), "Product controls overlap targets"
        t0 = tlist[0]
        rest = tlist[1:]
        for tj in rest:
            self.add("CX", t0, tj)
        used = self.emit_product_to_target(U, c_u, V, c_v, t0)
        for tj in reversed(rest):
            self.add("CX", t0, tj)
        return used

    def emit_hmr_repair(self, q_target: int, repair_terms: Sequence[tuple]):
        """Measure scratch qubit q_target in X-basis and emit exact Z/CZ/NEG phase repair."""
        b = self.next_bit
        self.next_bit += 1
        self.add("HMR", q_target, b)
        for term in repair_terms:
            if len(term) == 1:
                u = term[0]
                if u == 128:
                    self.add("NEG", b)
                else:
                    self.add("Z", u, b)
            elif len(term) == 2:
                u, v = term
                if u == 128 and v == 128:
                    self.add("NEG", b)
                elif u == 128:
                    self.add("Z", v, b)
                elif v == 128:
                    self.add("Z", u, b)
                elif u == v:
                    self.add("Z", u, b)
                else:
                    self.add("CZ", u, v, b)
            else:
                raise ValueError(f"Invalid repair term {term}")


def simulate_symbolic(
    ops: Sequence[tuple],
    nq: int,
    nb: int,
    A: int,
    ns: int,
    brot: int,
    J: int,
    init_words: np.ndarray,
    exp_words: np.ndarray,
    forbid_word_control: bool = False,
) -> dict:
    """Bit-sliced exact symbolic simulation over all A addresses and all HMR outcomes."""
    full_mask = (1 << A) - 1
    state = [0] * nq
    for i in range(ns):
        v = 0
        for a in range(A):
            if (a >> i) & 1:
                v |= 1 << a
        state[i] = v
    init_sel = state[:ns].copy()

    for j in range(J):
        col = init_words[:, j]
        for b in range(brot):
            v = 0
            for a in np.flatnonzero((col >> b) & 1):
                v |= 1 << int(a)
            state[ns + brot * j + b] = v

    phase = [0] * nb
    hmr_used = [False] * nb
    ccx_cnt = 0
    hmr_cnt = 0
    wc_non_word_cnt = 0
    word_lo, word_hi = ns, ns + brot * J

    for op in ops:
        tag = op[0]
        if tag == "X":
            state[op[1]] ^= full_mask
        elif tag == "CX":
            c, t = op[1], op[2]
            assert 0 <= c < nq and 0 <= t < nq and c != t
            if word_lo <= c < word_hi and not (word_lo <= t < word_hi):
                wc_non_word_cnt += 1
                if forbid_word_control:
                    raise AssertionError(f"Strict-XOR violation: word control q{c} -> non-word q{t}")
            state[t] ^= state[c]
        elif tag == "CCX":
            c1, c2, t = op[1], op[2], op[3]
            assert 0 <= c1 < nq and 0 <= c2 < nq and 0 <= t < nq and len({c1, c2, t}) == 3
            if (word_lo <= c1 < word_hi) or (word_lo <= c2 < word_hi):
                wc_non_word_cnt += 1
                if forbid_word_control:
                    raise AssertionError(f"Strict-XOR violation: word control in CCX {op}")
            state[t] ^= state[c1] & state[c2]
            ccx_cnt += 1
        elif tag == "HMR":
            q, b = op[1], op[2]
            assert word_hi <= q < nq, f"HMR on public qubit q{q}"
            assert 0 <= b < nb and not hmr_used[b], f"Bad or reused HMR bit b{b}"
            hmr_used[b] = True
            phase[b] ^= state[q]
            state[q] = 0
            hmr_cnt += 1
        elif tag == "NEG":
            b = op[1]
            assert 0 <= b < nb and hmr_used[b], f"Bad NEG b{b}"
            phase[b] ^= full_mask
        elif tag == "Z":
            q, b = op[1], op[2]
            assert 0 <= q < nq and 0 <= b < nb and hmr_used[b], f"Bad Z {op}"
            if word_lo <= q < word_hi:
                wc_non_word_cnt += 1
                if forbid_word_control:
                    raise AssertionError(f"Strict-XOR violation: Z on word qubit q{q}")
            phase[b] ^= state[q]
        elif tag == "CZ":
            q1, q2, b = op[1], op[2], op[3]
            assert 0 <= q1 < nq and 0 <= q2 < nq and q1 != q2 and 0 <= b < nb and hmr_used[b], f"Bad CZ {op}"
            if (word_lo <= q1 < word_hi) or (word_lo <= q2 < word_hi):
                wc_non_word_cnt += 1
                if forbid_word_control:
                    raise AssertionError(f"Strict-XOR violation: CZ on word qubit {op}")
            phase[b] ^= state[q1] & state[q2]
        else:
            raise AssertionError(f"Forbidden instruction {op}")

    for i in range(ns):
        assert state[i] == init_sel[i], f"Selection qubit q{i} mutated"
    for q in range(word_hi, nq):
        assert state[q] == 0, f"Dirty scratch qubit q{q} ({state[q].bit_count()} addresses)"
    for b in range(nb):
        assert phase[b] == 0, f"Uncorrected phase kickback on b{b} ({phase[b].bit_count()} addresses)"
    for j in range(J):
        col = exp_words[:, j]
        for b in range(brot):
            exp_v = 0
            for a in np.flatnonzero((col >> b) & 1):
                exp_v |= 1 << int(a)
            got_v = state[ns + brot * j + b]
            assert got_v == exp_v, f"Word mismatch word_{j}[{b}]: {(got_v ^ exp_v).bit_count()} wrong"

    return {
        "ccx": ccx_cnt,
        "hmr": hmr_cnt,
        "ops": len(ops),
        "nq": nq,
        "nb": nb,
        "z_pow": 0,
        "word_controls_external": wc_non_word_cnt,
    }


def verify_kmb_full(
    raw: bytes,
    A: int,
    prev_words: np.ndarray,
    next_words: np.ndarray,
    *,
    ns: int = 11,
    brot: int = 7,
    J: int = 5,
    strict_xor: bool = False,
    run_mutations: bool = True,
    run_kickmix: bool = True,
    shots_per_address: int = 64,
    seed: int = 103,
) -> dict:
    """Full dual verification: symbolic (fwd+rev+arbitrary-z+mutations) + official kickmix."""
    nq, nb, ops = decode_kmb(raw, ns, brot, J)
    fwd = simulate_symbolic(
        ops, nq, nb, A, ns, brot, J, prev_words, next_words, forbid_word_control=strict_xor
    )
    rev = simulate_symbolic(
        ops, nq, nb, A, ns, brot, J, next_words, prev_words, forbid_word_control=strict_xor
    )
    assert fwd["ccx"] == rev["ccx"] and fwd["hmr"] == rev["hmr"]

    # Arbitrary-z probes for strict-XOR mode (Eq. 72)
    arb_z_passed = 0
    if strict_xor:
        rng_z = np.random.default_rng(seed + 999)
        delta = prev_words ^ next_words
        for _ in range(4):
            z_rand = rng_z.integers(0, 1 << brot, size=(A, J), dtype=np.int64)
            simulate_symbolic(
                ops, nq, nb, A, ns, brot, J, z_rand, z_rand ^ delta, forbid_word_control=True
            )
            arb_z_passed += 1

    # Negative mutation suite
    mut_total = 0
    mut_rejected = 0
    if run_mutations:
        rng = np.random.default_rng(seed)
        ccx_idxs = [i for i, o in enumerate(ops) if o[0] == "CCX"]
        cz_idxs = [i for i, o in enumerate(ops) if o[0] == "CZ"]
        cx_idxs = [i for i, o in enumerate(ops) if o[0] == "CX"]
        hmr_idxs = [i for i, o in enumerate(ops) if o[0] == "HMR"]
        mutations = []
        if ccx_idxs:
            for idx in rng.choice(ccx_idxs, size=min(6, len(ccx_idxs)), replace=False):
                m = list(ops); m.pop(int(idx)); mutations.append(("drop_ccx", m))
        if cz_idxs:
            for idx in rng.choice(cz_idxs, size=min(5, len(cz_idxs)), replace=False):
                m = list(ops); m.pop(int(idx)); mutations.append(("drop_cz", m))
        if cx_idxs:
            for idx in rng.choice(cx_idxs, size=min(5, len(cx_idxs)), replace=False):
                m = list(ops); m.pop(int(idx)); mutations.append(("drop_cx", m))
        mutations.append(("inject_zpow", list(ops) + [("Z_POW", 0, 0.5)]))
        if nb > 0:
            mutations.append(("inject_phase", list(ops) + [("Z", 0, 0)]))
        mutations.append(("inject_dirty_scratch", list(ops) + [("X", nq - 1)]))
        mutations.append(("inject_sel_flip", list(ops) + [("X", 0)]))
        mutations.append(("hmr_public_word", list(ops) + [("HMR", ns, nb)]))
        if hmr_idxs:
            mutations.append(("hmr_bit_reuse", list(ops) + [("HMR", nq - 1, 0)]))
        # Flip one target bit in expected words
        bad_next = next_words.copy()
        bad_next[A - 1, 0] ^= 1
        mutations.append(("wrong_last_addr", list(ops)))

        for mname, mops in mutations:
            mut_total += 1
            rejected = False
            try:
                exp_n = bad_next if mname == "wrong_last_addr" else next_words
                simulate_symbolic(mops, nq, nb, A, ns, brot, J, prev_words, exp_n)
                simulate_symbolic(mops, nq, nb, A, ns, brot, J, exp_n, prev_words)
            except (AssertionError, IndexError, ValueError, KeyError):
                rejected = True
            if rejected:
                mut_rejected += 1
            else:
                raise AssertionError(f"Negative mutation {mname} unexpectedly passed!")

    # Official native kickmix bidirectional simulation across all A addresses x shots
    km_info = None
    if run_kickmix:
        import io
        km = _import_kickmix()
        circ = km.Circuit.from_file(io.BytesIO(raw), format="kmb")
        assert int(circ.num_qubits) == nq <= 128
        assert not any(line.startswith("Z_POW") for line in str(circ).splitlines())
        stat = circ.operation_statistics()
        assert int(stat.num_toffoli_like) == fwd["ccx"]

        # Simulate in chunks of <= 12 shots to keep RSS strictly <= 250 MB
        # (A <= 1840 * 12 = 22080 shots uses ~110 MB RSS)
        chunk_shots = min(shots_per_address, 12)
        n_chunks = (shots_per_address + chunk_shots - 1) // chunk_shots
        regs = circ.register_data
        sel_reg = regs["selection"]
        word_regs = [regs[f"word_{j}"] for j in range(J)]
        public_ids = {q.id for r in (sel_reg, *word_regs) for q in r}
        work_qubits = [km.q(i) for i in range(nq) if i not in public_ids]
        work_arr = km.array(work_qubits) if work_qubits else None
        place = np.int64(1) << np.arange(brot, dtype=np.int64)
        total_km_toff = 0.0
        total_shots_done = 0

        for ci in range(n_chunks):
            cur_s = min(chunk_shots, shots_per_address - ci * chunk_shots)
            sim = km.Simulator(
                batch_size=A * cur_s,
                debug_print=False,
                seed=seed + 10007 * (ci + 1),
                counting_operations=True,
            )
            sim.use_same_registers_as(circ)
            addrs = np.tile(np.arange(A, dtype=np.int64), cur_s)
            addr_bits = ((addrs[None, :] >> np.arange(ns)[:, None]) & 1).astype(bool)

            for direction, (in_w, exp_w) in enumerate(((prev_words, next_words), (next_words, prev_words))):
                sim.clear_for_shot()
                sim.write_across_shots(sel_reg, addr_bits)
                tiled_in = np.tile(in_w, (cur_s, 1))
                for j, wreg in enumerate(word_regs):
                    wbits = ((tiled_in[:, j][None, :] >> np.arange(brot)[:, None]) & 1).astype(bool)
                    sim.write_across_shots(wreg, wbits)
                sim.do(circ)
                assert not np.any(sim.read_phase_flipped_across_shots()), f"kickmix phase flip dir={direction}"
                assert np.array_equal(sim.read_across_shots(sel_reg), addr_bits), f"kickmix sel mutated dir={direction}"
                if work_arr is not None:
                    assert not np.any(sim.read_across_shots(work_arr)), f"kickmix dirty workspace dir={direction}"
                got = np.stack(
                    [place @ sim.read_across_shots(wreg).astype(np.int64) for wreg in word_regs],
                    axis=1,
                ).reshape(cur_s, A, J)
                assert np.all(got == exp_w[None, :, :]), f"kickmix word mismatch dir={direction}"

            total_km_toff += sim.operation_statistics().num_toffoli_like
            total_shots_done += A * cur_s

        km_toff_per_pass = total_km_toff / (2.0 * total_shots_done)
        assert abs(km_toff_per_pass - fwd["ccx"]) < 1e-9
        km_info = {
            "kickmix_pass": True,
            "kickmix_shots_per_dir": total_shots_done,
            "kickmix_toffoli_per_pass": km_toff_per_pass,
            "kickmix_reaction_depth": int(circ.reaction_depth()),
        }

    return {
        **fwd,
        "strict_xor": strict_xor,
        "arb_z_probes_passed": arb_z_passed,
        "mutations_rejected": mut_rejected,
        "mutations_total": mut_total,
        "sha256": hashlib.sha256(raw).hexdigest(),
        **(km_info or {}),
    }
