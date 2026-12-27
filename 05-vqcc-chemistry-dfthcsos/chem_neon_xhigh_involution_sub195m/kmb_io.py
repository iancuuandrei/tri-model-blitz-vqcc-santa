# SPDX-License-Identifier: Apache-2.0
"""Clean-room Kickmix v2 (.kmb) binary encoder/decoder, circuit builder helpers,
and independent bit-sliced symbolic verifier (Forward + Reverse + Zero-Phase on all 1,219 addresses).
"""
from array import array
from pathlib import Path
import struct
import sys
import numpy as np

assert sys.byteorder == "little" and array("I").itemsize == 4

MAGIC = bytes.fromhex("d750c7d5c329d326e3cc9f6834f2b8bf")
OP = {"X": 17, "CX": 33, "CCX": 49, "HMR": 80, "Z": 144, "CZ": 160, "NEG": 128}
INV = {v: k for k, v in OP.items()}
REG = {
    "selection": list(range(11)),
    **{f"word_{j}": list(range(11 + 7 * j, 18 + 7 * j)) for j in range(5)},
}


def _packet(kind, data):
    return struct.pack("<QQ", kind, len(data)) + data


def encode_kmb(ops):
    """Encode list of op tuples into Kickmix v2 binary bytes.
    Op tuple formats:
      ('X', q)
      ('CX', c, t)
      ('CCX', c1, c2, t)
      ('HMR', q, b)
      ('NEG', b)
      ('Z', q, b)
      ('CZ', q1, q2, b)
    """
    streams = [array("I") for _ in range(8)]
    codes = bytearray()
    for op in ops:
        name = op[0]
        c = OP[name]
        codes.append(c)
        if name == "CCX":
            c1, c2, t = op[1], op[2], op[3]
            assert c1 != c2 and c1 != t and c2 != t
            streams[0].append(c1); streams[1].append(c2); streams[2].append(t)
        elif name == "CX":
            c1, t = op[1], op[2]
            assert c1 != t
            streams[3].append(c1); streams[4].append(t)
        elif name == "X":
            streams[5].append(op[1])
        elif name == "HMR":
            streams[5].append(op[1]); streams[6].append(op[2])
        elif name == "NEG":
            streams[7].append(op[1])
        elif name == "Z":
            streams[5].append(op[1]); streams[7].append(op[2])
        elif name == "CZ":
            q1, q2, b = op[1], op[2], op[3]
            assert q1 != q2
            streams[3].append(q1); streams[4].append(q2); streams[7].append(b)
        else:
            raise ValueError(f"Unsupported op {op}")

    nq = max(45, *[max(t, default=-1) for t in streams[:6]]) + 1
    assert 46 <= nq <= 128, f"Qubit count {nq} out of [46, 128]!"
    nb = max([-1, *streams[6], *streams[7]]) + 1
    shape = [len(streams[i]) for i in (0, 3, 5, 6, 7)]
    out = bytearray(MAGIC + struct.pack("<4I9Q", 2, nq, nb, len(REG), len(codes), *shape, 0, 0, 0))
    for rname, qlist in REG.items():
        out += _packet(
            0,
            struct.pack("<II", len(rname), len(qlist))
            + rname.encode()
            + array("I", (i | 0x80000000 for i in qlist)).tobytes(),
        )
    out += _packet(1, codes)
    for i, st in enumerate(streams):
        out += _packet(2 + i, st.tobytes())
    out += _packet(10, b"") + _packet(11, bytes(8))
    return bytes(out)


def decode_kmb(raw_bytes):
    """Independent binary v2 decoder returning (nq, nb, ops_list)."""
    f = memoryview(raw_bytes)
    assert bytes(f[:16]) == MAGIC
    version, nq, nb, nreg, nop, n3, n2, n1, nbit, ncond, na, nt, nchar = struct.unpack_from("<4I9Q", f, 16)
    assert version == 2 and na == 0 and nt == 0 and nchar == 0 and nreg == 6 and 46 <= nq <= 128
    pos = 104

    def read_pkt(expected_id):
        nonlocal pos
        kind, ln = struct.unpack_from("<QQ", f, pos)
        assert kind == expected_id and pos + 16 + ln <= len(f)
        pos += 16 + ln
        return f[pos - ln : pos]

    for rname, qlist in REG.items():
        b = read_pkt(0)
        ln, n = struct.unpack_from("<II", b)
        assert bytes(b[8 : 8 + ln]).decode() == rname and n == len(qlist)
        assert list(b[8 + ln :].cast("I")) == [i | 0x80000000 for i in qlist]
    codes = read_pkt(1)
    assert len(codes) == nop
    s = [read_pkt(i).cast("I") for i in range(2, 10)]
    assert [len(x) for x in s] == [n3, n3, n3, n2, n2, n1, nbit, ncond]
    assert len(read_pkt(10)) == 0 and bytes(read_pkt(11)) == bytes(8) and pos == len(f)
    it = [iter(x) for x in s]
    ops = []
    for c in codes:
        name = INV[c]
        if name == "CCX":
            ops.append(("CCX", next(it[0]), next(it[1]), next(it[2])))
        elif name == "CX":
            ops.append(("CX", next(it[3]), next(it[4])))
        elif name == "X":
            ops.append(("X", next(it[5])))
        elif name == "HMR":
            ops.append(("HMR", next(it[5]), next(it[6])))
        elif name == "NEG":
            ops.append(("NEG", next(it[7])))
        elif name == "Z":
            ops.append(("Z", next(it[5]), next(it[7])))
        elif name == "CZ":
            ops.append(("CZ", next(it[3]), next(it[4]), next(it[7])))
    assert all(next(t, None) is None for t in it)
    return nq, nb, ops


class CircuitBuilder:
    """Clean, alias-free reversible circuit builder for (X, CX, CCX, HMR, Z, CZ, NEG)."""

    def __init__(self):
        self.ops = []
        self.next_bit = 0

    def add(self, *op):
        self.ops.append(op)

    def emit_linear_xor(self, src_qubits, const_bit, target_q):
        """XOR (const_bit ^ XOR_{q in src_qubits} q) into target_q (target_q not in src_qubits)."""
        if const_bit:
            self.add("X", target_q)
        for q in src_qubits:
            assert q != target_q
            self.add("CX", q, target_q)

    def _pick_pivots(self, U, V):
        """Pick disjoint pivots (u0, v0) with u0 not in V (or swap U, V) so u can be computed on u0
        first without affecting V, then v on v0 without affecting u0!"""
        U_set = set(U); V_set = set(V)
        diff_u = U_set - V_set
        if diff_u:
            u0 = min(diff_u)
            v0 = min(V_set)
            return False, u0, sorted(U_set - {u0}), v0, sorted(V_set - {v0})
        diff_v = V_set - U_set
        if diff_v:
            u0 = min(diff_v)
            v0 = min(U_set)
            return True, u0, sorted(V_set - {u0}), v0, sorted(U_set - {v0})
        return None  # U == V!

    def emit_product_xor(self, U, c_u, V, c_v, targets):
        """XOR ((c_u ^ XOR U) AND (c_v ^ XOR V)) into EVERY qubit in `targets` (using <= 1 CCX!).
        Assumes `targets` is disjoint from U union V!"""
        targets = list(targets)
        if not targets:
            return 0
        U = sorted(set(U)); V = sorted(set(V))
        assert not ((set(U) | set(V)) & set(targets)), "Target overlaps control!"
        # Degenerate linear/constant cases (0 CCX!)
        if not U:
            if c_u == 0:
                return 0
            for t in targets:
                self.emit_linear_xor(V, c_v, t)
            return 0
        if not V:
            if c_v == 0:
                return 0
            for t in targets:
                self.emit_linear_xor(U, c_u, t)
            return 0
        if U == V:
            if c_u != c_v:
                return 0  # u * (u ^ 1) == 0
            for t in targets:
                self.emit_linear_xor(U, c_u, t)
            return 0

        swapped, u0, u_rest, v0, v_rest = self._pick_pivots(U, V)
        cu_use, cv_use = (c_v, c_u) if swapped else (c_u, c_v)

        # Compute first form onto u0 (u0 not in second form!)
        if cu_use: self.add("X", u0)
        for q in u_rest: self.add("CX", q, u0)
        # Compute second form onto v0 (v0 might be in u_rest, which is fine because u0 is already computed!)
        if cv_use: self.add("X", v0)
        for q in v_rest: self.add("CX", q, v0)

        # Multi-target CCX via CNOT fan conjugation on t0!
        t0 = targets[0]
        for tj in targets[1:]:
            self.add("CX", t0, tj)
        self.add("CCX", u0, v0, t0)
        for tj in reversed(targets[1:]):
            self.add("CX", t0, tj)

        # Uncompute v0 then u0 in exact reverse!
        for q in reversed(v_rest): self.add("CX", q, v0)
        if cv_use: self.add("X", v0)
        for q in reversed(u_rest): self.add("CX", q, u0)
        if cu_use: self.add("X", u0)
        return 1

    def emit_hmr_and_quad_phase(self, q_meas, U, c_u, V, c_v):
        """Measure-reset q_meas and repair its phase assuming val(q_meas) == (c_u ^ XOR U) AND (c_v ^ XOR V).
        Uses 0 CCX and <= 1 CZ!"""
        b = self.next_bit
        self.next_bit += 1
        self.add("HMR", q_meas, b)
        self.emit_quad_phase(b, U, c_u, V, c_v)
        return b

    def emit_quad_phase(self, b, U, c_u, V, c_v):
        """Apply conditional phase (-1)^{b * (c_u ^ XOR U) * (c_v ^ XOR V)} using 0 CCX."""
        U = sorted(set(U)); V = sorted(set(V))
        if not U:
            if c_u == 0: return
            if c_v: self.add("NEG", b)
            for q in V: self.add("Z", q, b)
            return
        if not V:
            if c_v == 0: return
            if c_u: self.add("NEG", b)
            for q in U: self.add("Z", q, b)
            return
        if U == V:
            if c_u != c_v: return
            if c_u: self.add("NEG", b)
            for q in U: self.add("Z", q, b)
            return

        swapped, u0, u_rest, v0, v_rest = self._pick_pivots(U, V)
        cu_use, cv_use = (c_v, c_u) if swapped else (c_u, c_v)
        if cu_use: self.add("X", u0)
        for q in u_rest: self.add("CX", q, u0)
        if cv_use: self.add("X", v0)
        for q in v_rest: self.add("CX", q, v0)
        self.add("CZ", u0, v0, b)
        for q in reversed(v_rest): self.add("CX", q, v0)
        if cv_use: self.add("X", v0)
        for q in reversed(u_rest): self.add("CX", q, u0)
        if cu_use: self.add("X", u0)

    def emit_poly_phase(self, b, const_bit, lin_qubits, pair_list):
        """Apply conditional phase (-1)^{b * (const_bit ^ XOR lin ^ XOR_{(p,q)} p*q)} using 0 CCX."""
        if const_bit:
            self.add("NEG", b)
        for q in lin_qubits:
            self.add("Z", q, b)
        # Group pairs by first endpoint to minimize CZ count!
        by_u = {}
        for u, v in pair_list:
            if u == v:
                self.add("Z", u, b)
            else:
                a, c = (u, v) if u < v else (v, u)
                by_u.setdefault(a, []).append(c)
        for u, vs in sorted(by_u.items()):
            # Odd occurrences only
            cnt = {}
            for v in vs: cnt[v] = cnt.get(v, 0) ^ 1
            vs_odd = [v for v, p in sorted(cnt.items()) if p]
            if not vs_odd: continue
            if len(vs_odd) == 1:
                self.add("CZ", u, vs_odd[0], b)
            else:
                # Conjugate CZ(u, v0) by CX(vj, v0) -> 1 CZ instead of len(vs_odd) CZs!
                v0 = vs_odd[0]
                for vj in vs_odd[1:]: self.add("CX", vj, v0)
                self.add("CZ", u, v0, b)
                for vj in reversed(vs_odd[1:]): self.add("CX", vj, v0)


def verify_kmb_symbolic(raw_bytes, prev_words_5, next_words_5, num_addresses=1219):
    """Independent bit-sliced symbolic verifier for a compiled KMB v2 circuit!
    Checks ALL `num_addresses` legal addresses in BOTH Forward (prev -> next) and Reverse (next -> prev):
      1. Address register q0..q10 preserved identically.
      2. Word registers q11..q45 mapped exactly prev <-> next.
      3. Scratch register q46..q_{nq-1} starts at 0 and ends at 0 identically.
      4. EVERY single HMR measurement event's binary phase polynomial is identically 0 across ALL addresses!
    Returns dict with exact stats (nq, ccx, hmr, total_ops).
    """
    nq, nb, ops = decode_kmb(raw_bytes)
    n_words64 = (num_addresses + 63) // 64
    all_mask_last = (1 << (num_addresses - 64 * (n_words64 - 1))) - 1

    # Pre-pack address bits (11, n_words64) uint64
    addrs = np.arange(num_addresses, dtype=np.uint64)
    def pack_bits(bit_arr):
        out = np.zeros(n_words64, dtype=np.uint64)
        for i in np.flatnonzero(bit_arr):
            out[int(i) >> 6] |= np.uint64(1) << np.uint64(int(i) & 63)
        return out

    ones = np.full(n_words64, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=np.uint64)
    ones[-1] = np.uint64(all_mask_last)

    addr_packed = [pack_bits((addrs >> b) & 1) for b in range(11)]
    prev_packed = [pack_bits((prev_words_5[:, j] >> b) & 1) for j in range(5) for b in range(7)]
    next_packed = [pack_bits((next_words_5[:, j] >> b) & 1) for j in range(5) for b in range(7)]

    for direction, (in_w, out_w) in [("FWD", (prev_packed, next_packed)), ("REV", (next_packed, prev_packed))]:
        state = [np.zeros(n_words64, dtype=np.uint64) for _ in range(nq)]
        for i in range(11): state[i] = addr_packed[i].copy()
        for i in range(35): state[11 + i] = in_w[i].copy()

        # Track separate phase array per HMR event (mapped from classical bit b -> latest event index)!
        phases = []
        bit_to_event = {}

        for op in ops:
            name = op[0]
            if name == "X":
                state[op[1]] ^= ones
            elif name == "CX":
                state[op[2]] ^= state[op[1]]
            elif name == "CCX":
                state[op[3]] ^= (state[op[1]] & state[op[2]])
            elif name == "HMR":
                q, b = op[1], op[2]
                ev_id = len(phases)
                phases.append(state[q].copy())
                bit_to_event[b] = ev_id
                state[q][:] = 0
            elif name == "NEG":
                phases[bit_to_event[op[1]]] ^= ones
            elif name == "Z":
                phases[bit_to_event[op[2]]] ^= state[op[1]]
            elif name == "CZ":
                phases[bit_to_event[op[3]]] ^= (state[op[1]] & state[op[2]])

        # Verify address preserved
        for i in range(11):
            assert np.array_equal(state[i], addr_packed[i]), f"{direction}: address bit {i} corrupted!"
        # Verify word output exact
        for i in range(35):
            assert np.array_equal(state[11 + i], out_w[i]), f"{direction}: word bit {i} mismatch!"
        # Verify scratch clean
        for q in range(46, nq):
            assert not np.any(state[q]), f"{direction}: scratch qubit q{q} not clean!"
        # Verify EVERY HMR phase identically zero!
        for ev_id, ph in enumerate(phases):
            assert not np.any(ph), f"{direction}: HMR event #{ev_id} has nonzero phase!"

    ccx = sum(1 for op in ops if op[0] == "CCX")
    hmr = sum(1 for op in ops if op[0] == "HMR")
    return {"nq": nq, "nb": nb, "ccx": ccx, "hmr": hmr, "ops": len(ops)}
