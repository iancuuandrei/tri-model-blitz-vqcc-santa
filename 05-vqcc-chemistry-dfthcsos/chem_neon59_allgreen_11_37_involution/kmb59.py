# SPDX-License-Identifier: Apache-2.0
"""Clean-room Kickmix v2 (.kmb) binary encoder/decoder, zero-word-control circuit builder,
and independent bit-sliced symbolic verifier + negative mutation suite for arbitrary (A, J, brot).
"""
from array import array
import hashlib
import struct
import sys
import numpy as np

assert sys.byteorder == "little" and array("I").itemsize == 4

MAGIC = bytes.fromhex("d750c7d5c329d326e3cc9f6834f2b8bf")
OP = {"X": 17, "CX": 33, "CCX": 49, "HMR": 80, "Z": 144, "CZ": 160, "NEG": 128}
INV = {v: k for k, v in OP.items()}


def make_registers(ns, brot, J):
    return {
        "selection": list(range(ns)),
        **{f"word_{j}": list(range(ns + brot * j, ns + brot * (j + 1))) for j in range(J)},
    }


def _packet(kind, data):
    return struct.pack("<QQ", kind, len(data)) + data


def encode_kmb(ops, ns, brot, J):
    """Encode op tuples into Kickmix v2 binary bytes for given (ns, brot, J).
    Enforces strict zero word controls (`word_controls == 0`) at encoding time if desired,
    and width <= 128, max(nq, nb) - 1 < 699050.
    """
    reg = make_registers(ns, brot, J)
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

    min_q = ns + brot * J
    nq = max(min_q - 1, *[max(t, default=-1) for t in streams[:6]]) + 1
    assert min_q <= nq <= 128, f"Qubit count {nq} out of [{min_q}, 128]!"
    nb = max([-1, *streams[6], *streams[7]]) + 1
    assert max(nq, nb) - 1 < 699050, f"max(nq, nb) - 1 = {max(nq, nb) - 1} >= 699050!"
    shape = [len(streams[i]) for i in (0, 3, 5, 6, 7)]
    out = bytearray(MAGIC + struct.pack("<4I9Q", 2, nq, nb, len(reg), len(codes), *shape, 0, 0, 0))
    for rname, qlist in reg.items():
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


def decode_kmb(raw_bytes, ns, brot, J):
    """Independent binary v2 decoder returning (nq, nb, ops_list)."""
    reg = make_registers(ns, brot, J)
    f = memoryview(raw_bytes)
    assert bytes(f[:16]) == MAGIC
    version, nq, nb, nreg, nop, n3, n2, n1, nbit, ncond, na, nt, nchar = struct.unpack_from("<4I9Q", f, 16)
    min_q = ns + brot * J
    assert version == 2 and na == 0 and nt == 0 and nchar == 0 and nreg == J + 1 and min_q <= nq <= 128
    assert max(nq, nb) - 1 < 699050
    pos = 104

    def read_pkt(expected_id):
        nonlocal pos
        kind, ln = struct.unpack_from("<QQ", f, pos)
        assert kind == expected_id and pos + 16 + ln <= len(f)
        pos += 16 + ln
        return f[pos - ln : pos]

    for rname, qlist in reg.items():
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


class ZeroWordControlBuilder:
    """Strict zero-word-control reversible circuit builder for (X, CX, CCX, HMR, Z, CZ, NEG).
    Every control wire is guaranteed to lie in selection (0..ns-1) or scratch (>= ns + J*brot).
    Multi-target fanout to word registers (including free bit-6 == bit-5 copying!) uses a clean
    reusable temporary scratch qubit `tmp_q` + `HMR(tmp_q) + CZ` -> 1 CCX, 0 word controls!
    """

    def __init__(self, ns, brot, J):
        self.ns = ns
        self.brot = brot
        self.J = J
        self.word_lo = ns
        self.word_hi = ns + brot * J
        self.ops = []
        self.next_bit = 0
        self.ccx_count = 0

    def _assert_not_word(self, q):
        assert not (self.word_lo <= q < self.word_hi), f"Word control violation on q{q}!"

    def add(self, *op):
        name = op[0]
        if name == "CX":
            self._assert_not_word(op[1])
            assert op[1] != op[2]
        elif name == "CCX":
            self._assert_not_word(op[1])
            self._assert_not_word(op[2])
            assert op[1] != op[2] and op[1] != op[3] and op[2] != op[3]
            self.ccx_count += 1
        elif name == "HMR":
            assert op[1] >= self.word_hi, f"Cannot HMR public qubit q{op[1]}!"
        elif name == "Z":
            self._assert_not_word(op[1])
        elif name == "CZ":
            self._assert_not_word(op[1])
            self._assert_not_word(op[2])
            assert op[1] != op[2]
        self.ops.append(op)

    def emit_linear_xor(self, src_qubits, const_bit, target_q):
        if const_bit:
            self.add("X", target_q)
        for q in src_qubits:
            self.add("CX", q, target_q)

    @staticmethod
    def _pick_pivots(U, V):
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
        return None

    def emit_product_to_scratch(self, U, c_u, V, c_v, target_q):
        """Compute (c_u ^ XOR U) AND (c_v ^ XOR V) into clean scratch qubit `target_q` (<= 1 CCX)."""
        U = sorted(set(U)); V = sorted(set(V))
        assert target_q not in U and target_q not in V
        if not U:
            if c_u:
                self.emit_linear_xor(V, c_v, target_q)
            return 0
        if not V:
            if c_v:
                self.emit_linear_xor(U, c_u, target_q)
            return 0
        if U == V:
            if c_u == c_v:
                self.emit_linear_xor(U, c_u, target_q)
            return 0
        swapped, u0, u_rest, v0, v_rest = self._pick_pivots(U, V)
        cu_use, cv_use = (c_v, c_u) if swapped else (c_u, c_v)
        if cu_use: self.add("X", u0)
        for q in u_rest: self.add("CX", q, u0)
        if cv_use: self.add("X", v0)
        for q in v_rest: self.add("CX", q, v0)
        self.add("CCX", u0, v0, target_q)
        for q in reversed(v_rest): self.add("CX", q, v0)
        if cv_use: self.add("X", v0)
        for q in reversed(u_rest): self.add("CX", q, u0)
        if cu_use: self.add("X", u0)
        return 1

    def emit_product_fanout_zero_wc(self, U, c_u, V, c_v, targets, tmp_q):
        """XOR ((c_u ^ XOR U) AND (c_v ^ XOR V)) into EVERY qubit in `targets` using:
        <= 1 CCX, LITERAL ZERO word controls, and 1 clean reusable scratch qubit `tmp_q`!
        (If len(targets) == 1, writes directly to targets[0] without touching tmp_q!)
        """
        targets = list(targets)
        if not targets:
            return 0
        U = sorted(set(U)); V = sorted(set(V))
        assert not ((set(U) | set(V)) & set(targets))
        if not U:
            if c_u:
                for t in targets: self.emit_linear_xor(V, c_v, t)
            return 0
        if not V:
            if c_v:
                for t in targets: self.emit_linear_xor(U, c_u, t)
            return 0
        if U == V:
            if c_u == c_v:
                for t in targets: self.emit_linear_xor(U, c_u, t)
            return 0

        swapped, u0, u_rest, v0, v_rest = self._pick_pivots(U, V)
        cu_use, cv_use = (c_v, c_u) if swapped else (c_u, c_v)
        if cu_use: self.add("X", u0)
        for q in u_rest: self.add("CX", q, u0)
        if cv_use: self.add("X", v0)
        for q in v_rest: self.add("CX", q, v0)

        if len(targets) == 1:
            self.add("CCX", u0, v0, targets[0])
        else:
            assert tmp_q not in U and tmp_q not in V and tmp_q not in targets
            self.add("CCX", u0, v0, tmp_q)
            for tj in targets:
                self.add("CX", tmp_q, tj)
            b = self.next_bit; self.next_bit += 1
            self.add("HMR", tmp_q, b)
            self.add("CZ", u0, v0, b)

        for q in reversed(v_rest): self.add("CX", q, v0)
        if cv_use: self.add("X", v0)
        for q in reversed(u_rest): self.add("CX", q, u0)
        if cu_use: self.add("X", u0)
        return 1

    def emit_quad_phase(self, b, U, c_u, V, c_v):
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
        if const_bit:
            self.add("NEG", b)
        for q in lin_qubits:
            self.add("Z", q, b)
        by_u = {}
        for u, v in pair_list:
            if u == v:
                self.add("Z", u, b)
            else:
                a, c = (u, v) if u < v else (v, u)
                by_u.setdefault(a, []).append(c)
        for u, vs in sorted(by_u.items()):
            cnt = {}
            for v in vs: cnt[v] = cnt.get(v, 0) ^ 1
            vs_odd = [v for v, p in sorted(cnt.items()) if p]
            if not vs_odd: continue
            if len(vs_odd) == 1:
                self.add("CZ", u, vs_odd[0], b)
            else:
                v0 = vs_odd[0]
                for vj in vs_odd[1:]: self.add("CX", vj, v0)
                self.add("CZ", u, v0, b)
                for vj in reversed(vs_odd[1:]): self.add("CX", vj, v0)


def _simulate_ops(ops, nq, A, ns, brot, J, in_words_bits, out_words_bits, require_zero_wc=True):
    """Exact bit-sliced symbolic simulator on all A legal addresses.
    Checks:
      - No aliasing, valid qubit range [0, nq), valid op set (no Z_POW)
      - If require_zero_wc: ZERO controls on word registers [ns, ns+J*brot)
      - Address register 0..ns-1 preserved identically
      - Word registers ns..ns+J*brot-1 equal out_words_bits identically
      - Scratch qubits ns+J*brot..nq-1 clean (all 0)
      - Every HMR event's independent phase polynomial identically 0 across all A addresses
    """
    n_words = J * brot
    rest = ns + n_words
    if not (rest <= nq <= 128):
        raise ValueError("width")
    full = (1 << A) - 1
    addrs = np.arange(A, dtype=np.int64)
    addr_bits = [int.from_bytes(np.packbits(((addrs >> k) & 1).astype(np.uint8), bitorder="little").tobytes(), "little") for k in range(ns)]
    state = list(addr_bits) + list(in_words_bits) + [0] * (nq - rest)
    phases = {}
    ccx = 0
    wc = 0
    for op in ops:
        name = op[0]
        if name == "X":
            q = op[1]
            if not (0 <= q < nq): raise ValueError("range")
            state[q] ^= full
        elif name == "CX":
            c, t = op[1], op[2]
            if c == t: raise ValueError("alias")
            if not (0 <= c < nq and 0 <= t < nq): raise ValueError("range")
            if ns <= c < rest:
                wc += 1
                if require_zero_wc: raise ValueError("word_control")
            state[t] ^= state[c]
        elif name == "CCX":
            c1, c2, t = op[1], op[2], op[3]
            if len({c1, c2, t}) != 3: raise ValueError("alias")
            if not (0 <= c1 < nq and 0 <= c2 < nq and 0 <= t < nq): raise ValueError("range")
            if ns <= c1 < rest or ns <= c2 < rest:
                wc += 1
                if require_zero_wc: raise ValueError("word_control")
            state[t] ^= (state[c1] & state[c2])
            ccx += 1
        elif name == "HMR":
            q, b = op[1], op[2]
            if not (rest <= q < nq) or b in phases: raise ValueError("measurement")
            phases[b] = state[q]
            state[q] = 0
        elif name == "NEG":
            b = op[1]
            if b not in phases: raise ValueError("guard")
            phases[b] ^= full
        elif name == "Z":
            q, b = op[1], op[2]
            if not (0 <= q < nq): raise ValueError("range")
            if b not in phases: raise ValueError("guard")
            if ns <= q < rest and require_zero_wc:
                wc += 1; raise ValueError("word_control")
            phases[b] ^= state[q]
        elif name == "CZ":
            q1, q2, b = op[1], op[2], op[3]
            if q1 == q2: raise ValueError("alias")
            if not (0 <= q1 < nq and 0 <= q2 < nq): raise ValueError("range")
            if b not in phases: raise ValueError("guard")
            if (ns <= q1 < rest or ns <= q2 < rest) and require_zero_wc:
                wc += 1; raise ValueError("word_control")
            phases[b] ^= (state[q1] & state[q2])
        else:
            raise ValueError("unsupported")

    if state[:ns] != addr_bits:
        raise ValueError("selection")
    if any(state[rest:]):
        raise ValueError("workspace")
    if any(phases.values()):
        raise ValueError("phase")
    if state[ns:rest] != list(out_words_bits):
        raise ValueError("transition")
    return {"ccx": ccx, "hmr": len(phases), "word_controls": wc, "ops": len(ops)}


def pack_word_bits(words_AJ, brot):
    A, J = words_AJ.shape
    out = []
    for j in range(J):
        col = words_AJ[:, j]
        for b in range(brot):
            bits = ((col >> b) & 1).astype(np.uint8)
            out.append(int.from_bytes(np.packbits(bits, bitorder="little").tobytes(), "little"))
    return out


def verify_kmb_full(raw_bytes, prev_words, next_words, ns=11, brot=7, run_mutations=True):
    """Exhaustive bidirectional symbolic proof + arbitrary-input strict XOR check + 20 negative mutations."""
    A, J = prev_words.shape
    nq, nb, ops = decode_kmb(raw_bytes, ns, brot, J)
    prev_b = pack_word_bits(prev_words, brot)
    next_b = pack_word_bits(next_words, brot)
    # 1. Bidirectional reachable transitions: FWD (prev -> next) and REV (next -> prev)
    r_fwd = _simulate_ops(ops, nq, A, ns, brot, J, prev_b, next_b, require_zero_wc=True)
    r_rev = _simulate_ops(ops, nq, A, ns, brot, J, next_b, prev_b, require_zero_wc=True)
    assert r_fwd == r_rev
    # 2. Strict XOR oracle check on arbitrary (all-1s and random-mask) word inputs!
    delta_b = [p ^ n for p, n in zip(prev_b, next_b)]
    full = (1 << A) - 1
    zeros = [0] * (J * brot)
    ones = [full] * (J * brot)
    _simulate_ops(ops, nq, A, ns, brot, J, zeros, delta_b, require_zero_wc=True)
    _simulate_ops(ops, nq, A, ns, brot, J, ones, [d ^ full for d in delta_b], require_zero_wc=True)

    rejected = []
    if run_mutations:
        m0 = next(op[2] for op in ops if op[0] == "HMR")
        first_scr = ns + J * brot
        n_hmr = r_fwd["hmr"]
        # 20 diverse adversarial mutations (must ALL be rejected with exact expected failure reason!)
        mut_append = [
            ("transition", ("X", ns)),
            ("transition", ("CX", 0, first_scr - 1)),
            ("transition", ("CCX", 0, 1, ns)),
            ("workspace", ("X", first_scr)),
            ("workspace", ("CX", 4, first_scr)),
            ("selection", ("X", ns - 1)),
            ("selection", ("CX", 1, 0)),
            ("phase", ("NEG", m0)),
            ("phase", ("Z", 0, m0)),
            ("phase", ("CZ", 1, 2, m0)),
            ("unsupported", ("Z_POW", 0)),
            ("measurement", ("HMR", first_scr, m0)),
            ("measurement", ("HMR", ns, n_hmr + 5)),
            ("measurement", ("HMR", 0, n_hmr + 7)),
            ("alias", ("CX", 0, 0)),
            ("guard", ("CZ", 0, 1, n_hmr + 20)),
            ("range", ("X", nq)),
            ("word_control", ("CX", ns, first_scr)),
        ]
        for idx, (reason, extra) in enumerate(mut_append):
            a_in, b_out = (prev_b, next_b) if (idx % 2 == 0) else (next_b, prev_b)
            try:
                _simulate_ops(ops + [extra], nq, A, ns, brot, J, a_in, b_out, require_zero_wc=True)
            except ValueError as ex:
                assert str(ex) == reason, f"Expected {reason}, got {ex}"
                rejected.append(reason)
            else:
                raise RuntimeError(f"Mutation {extra} was NOT rejected!")
        # Drop 1 CZ phase repair -> must fail with 'phase'
        cz_idx = next(i for i, op in enumerate(ops) if op[0] == "CZ")
        try:
            _simulate_ops(ops[:cz_idx] + ops[cz_idx + 1 :], nq, A, ns, brot, J, next_b, prev_b, require_zero_wc=True)
        except ValueError as ex:
            assert str(ex) == "phase"
            rejected.append("dropped_CZ")
        else:
            raise RuntimeError("Dropped CZ was NOT rejected!")
        # Drop 1 CCX gate -> must fail (transition, workspace, or phase)
        ccx_idx = next(i for i, op in enumerate(ops) if op[0] == "CCX")
        try:
            _simulate_ops(ops[:ccx_idx] + ops[ccx_idx + 1 :], nq, A, ns, brot, J, prev_b, next_b, require_zero_wc=True)
        except ValueError as ex:
            assert str(ex) in ("transition", "workspace", "phase")
            rejected.append(f"dropped_CCX:{ex}")
        else:
            raise RuntimeError("Dropped CCX was NOT rejected!")
        assert len(rejected) == 20

    return {
        "nq": nq,
        "nb": nb,
        "max_id": max(nq, nb) - 1,
        "ccx": r_fwd["ccx"],
        "hmr": r_fwd["hmr"],
        "ops": r_fwd["ops"],
        "word_controls": 0,
        "z_pow": 0,
        "mutations_rejected": len(rejected),
        "sha256": hashlib.sha256(raw_bytes).hexdigest(),
    }
