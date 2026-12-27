"""Astra bit-sliced reversible IR. Wires and registers are little endian."""
from __future__ import annotations

from collections import Counter
import heapq
import math
import numpy as np


class DirtyWire(ValueError):
    pass


def pack(bits):
    return int.from_bytes(np.packbits(bits, bitorder="little").tobytes(), "little")


def unpack(mask, size):
    b = mask.to_bytes((size + 7) // 8, "little")
    return np.unpackbits(np.frombuffer(b, np.uint8), bitorder="little", count=size)


class Simulator:
    """One Python integer per wire. Check each release and each measurement branch.

    The only use of measurement results is conditional diagonal feedback.
    Its sign is linear in independent outcome bits. Checking its coefficients
    separately proves cancellation for every outcome on the whole input batch.
    """
    def __init__(self, width, inputs):
        x = np.asarray(inputs, dtype=np.uint64)
        if not (0 < width < 64 and x.ndim == 1 and len(x) and np.all(x < 1 << width)):
            raise ValueError("invalid input register")
        self.size = len(x)
        self.ones = (1 << len(x)) - 1
        self.q = {j: pack((x >> j) & 1) for j in range(width)}
        self.initial = self.q.copy()
        self.pending = {}
        self.phases = []
        self.peak = width
        self.releases = 0

    def step(self, g):
        op, t = g[0], g[1]
        q = self.q
        if op == "X":
            q[t] ^= self.ones
        elif op == "CX":
            q[g[2]] ^= q[t]
        elif op == "CCX":
            q[g[3]] ^= q[t] & q[g[2]]
        elif op == "AND":
            if q[g[3]]:
                raise DirtyWire(f"AND needs clean target q{g[3]}")
            q[g[3]] = q[t] & q[g[2]]
        elif op == "AND_DAG":
            if q[g[3]] != q[t] & q[g[2]]:
                raise DirtyWire(f"AND_DAG wrong function on q{g[3]}")
            q[g[3]] = 0
        elif op == "ALLOC":
            if t in q:
                raise ValueError(f"duplicate allocation q{t}")
            q[t] = 0
            self.peak = max(self.peak, len(q))
        elif op == "FREE":
            if q[t]:
                lane = (q[t] & -q[t]).bit_length() - 1
                raise DirtyWire(f"dirty free q{t} on lane {lane}")
            del q[t]
            self.releases += 1
        elif op == "HMR":
            if g[2] in self.pending:
                raise ValueError("outcome overwritten before cancellation")
            self.pending[g[2]] = q[t]
            q[t] = 0
        elif op == "CZ_IF":
            self.pending[g[3]] ^= q[t] & q[g[2]]
        elif op == "CHECK":
            if self.pending.pop(t):
                raise DirtyWire(f"uncancelled HMR sign b{t}")
        elif op == "PG":
            # Eigenphase for |G_b> = sum_j exp(-2 pi i j / 2^b)|j>/sqrt(2^b).
            for i, wire in enumerate(g[1:]):
                self.phases.append((q[wire], 1 << (64 - (len(g) - 1) + i)))
        elif op in ("T", "TDG", "RZ"):
            self.phases.append((q[t], {"T": 1 << 61, "TDG": -(1 << 61)}[op]
                                if op != "RZ" else g[2]))
        else:
            raise ValueError(g)

    def finish(self):
        if self.q != self.initial or self.pending:
            raise DirtyWire("unrestored inputs, live ancilla or pending feedback")
        out = np.zeros(self.size, np.uint64)
        for mask, ticks in self.phases:
            out += unpack(mask, self.size).astype(np.uint64) * np.uint64(ticks % (1 << 64))
        return out

    def run(self, gates):
        for g in gates:
            self.step(g)
        return self.finish()


_INVERSE = {"ALLOC": "FREE", "FREE": "ALLOC", "AND": "AND_DAG",
            "AND_DAG": "AND", "X": "X", "CX": "CX", "CCX": "CCX"}


class Circuit:
    """Reusable physical IDs. Construction executes a live bit-sliced check.

    Omitting probes uses all inputs up to width 12, then 4096 low inputs plus
    high boundaries. Larger proofs use Simulator on the emitted instructions.
    """
    def __init__(self, width, probes=None):
        self.x = list(range(width))
        if probes is None:
            probes = list(range(1 << min(width, 12)))
            probes += [2**j - 1 for j in range(13, width + 1)]
        self.check = Simulator(width, probes)
        self.gates = []
        self.pool = []
        self.next = width
        self.gradient = 0
        self.gradient_peak = 0

    def emit(self, *g):
        op = g[0]
        if op == "CNOT":
            op = "CX"
            g = (op, *g[1:])
        if op == "Tdg":
            op = "TDG"
            g = (op, *g[1:])
        if op == "RZ" and g[2] % (1 << 62):
            raise ValueError("use rz or phase_turns for non-Clifford rotations")
        if op in ("CX", "CCX", "AND", "AND_DAG", "PG") and len(set(g[1:])) != len(g)-1:
            raise ValueError(f"aliased operands {g}")
        if op == "CZ_IF" and g[1] == g[2]:
            raise ValueError("aliased feedback controls")
        if op == "PG":
            b = len(g)-1
            if not 2 <= b <= 64:
                raise ValueError("invalid gradient width")
            self.gradient = max(self.gradient, b)
            self.gradient_peak = max(self.gradient_peak, len(self.check.q) + b-2)
        self.check.step(g)
        self.gates.append(g)

    def allocate(self, n=1):
        out = []
        for _ in range(n):
            if self.pool:
                t = heapq.heappop(self.pool)
            else:
                t = self.next
                self.next += 1
            self.emit("ALLOC", t)
            out.append(t)
        return out

    def free(self, wires):
        for t in wires:
            if t in self.x:
                raise ValueError("input register cannot be freed")
            self.emit("FREE", t)
            heapq.heappush(self.pool, t)

    def undo(self, block):
        """Replay a reversible region backwards, remapping temporary wires.

        Scratch IDs used in the forward pass might now hold persistent data.
        """
        mapping = {}
        for g in reversed(block):
            op = _INVERSE[g[0]]
            if op == "ALLOC":
                mapping[g[1]] = self.allocate()[0]
            elif op == "FREE":
                self.free([mapping.pop(g[1], g[1])])
            else:
                self.emit(op, *(mapping.get(t, t) for t in g[1:]))
        if mapping:
            raise ValueError("inverse block leaves a remapped wire live")

    def rz(self, wire, numerator, bits=None):
        """True RZ(theta), including global phase.

        Accept a radian float or an exact dyadic numerator and bit count in
        turns. For floats, the stored value of theta/tau is the target.
        """
        if bits is None:
            numerator, den = (numerator / math.tau).as_integer_ratio()
            bits = den.bit_length()-1
        if not 0 <= bits < 64 or not isinstance(numerator, int):
            raise ValueError("RZ needs a dyadic angle with up to 63 fractional bits")
        one, = self.allocate()
        self.emit("X", one)
        self.phase_turns(one, -numerator, bits+1)
        self.emit("X", one)
        self.free([one])
        self.phase_turns(wire, numerator, bits)

    def phase_turns(self, wire, numerator, bits):
        """Relative phase diag(1, exp(2*pi*i*numerator/2**bits)).

        Exact in turns. Fine rotations use a controlled constant and the
        gradient, so there is no extrapolated exact synthesis T count.
        """
        if not 0 <= bits <= 64:
            raise ValueError("phase resolution")
        numerator %= 1 << bits
        if not numerator:
            return
        while numerator % 2 == 0:
            numerator >>= 1
            bits -= 1
        if bits < 3:
            self.emit("RZ", wire, numerator << (64 - bits))
        elif bits == 3:
            if numerator in (3, 5):
                self.emit("RZ", wire, 1 << 63)
            self.emit("T" if numerator in (1, 5) else "TDG", wire)
        else:
            mark = len(self.gates)
            word = self.allocate(bits)
            for i, t in enumerate(word):
                if (numerator >> i) & 1:
                    self.emit("CX", wire, t)
            self.phase_gradient_add(word)
            self.undo(self.gates[mark:-1])

    def phase_gradient_add(self, wires):
        self.emit("PG", *wires)

    def counts(self):
        self.check.finish()
        hist = Counter(g[0] for g in self.gates)
        bare = hist["AND"] + hist["CCX"]
        cost = sum(len(g)-3 for g in self.gates if g[0] == "PG")
        t = hist["T"] + hist["TDG"]
        # The b-qubit phase resource remains live. Reserve b-2 clean carries
        # only during its adder. PG is a supplied catalytic resource.
        q = max(self.check.peak, self.gradient_peak) + self.gradient
        return dict(Q_peak=q, N_Toffoli=bare + cost, N_T=t,
                    C_fusion=q * (bare + cost + t/4), native_Q=self.check.peak,
                    native_Toffoli=bare, gradient_width=self.gradient,
                    histogram=dict(hist))
