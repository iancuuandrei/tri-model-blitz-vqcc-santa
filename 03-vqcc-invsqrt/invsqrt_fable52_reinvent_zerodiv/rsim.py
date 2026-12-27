"""Bit-sliced reversible-circuit tape for kickmix-style pricing.

Every wire is a packed bit-vector over ALL simulated inputs, so each emitted gate is
executed on every input at once.  Pricing follows kickmix sim.h:
  CCX / AND-compute / CSWAP           : 1 Toffoli
  AND-uncompute (HMR + CZ_IF)         : 0 Toffoli, legal only if target == a & b (asserted)
  gates under a classical HMR outcome : charged at their firing probability (weight)
  CX / X / SWAP / CZ / Z / S          : free
Width: wires come from a lowest-index-first free list, so `peak` is exactly the
`num_qubits` a real emission of the same schedule would need.
"""
import contextlib
from collections import defaultdict
import numpy as np


class Tape:
    def __init__(self, n_inputs):
        self.n = n_inputs
        self.nw = (n_inputs + 63) // 64
        self.mask = np.full(self.nw, ~np.uint64(0), dtype=np.uint64)
        if n_inputs % 64:
            self.mask[-1] = np.uint64((1 << (n_inputs % 64)) - 1)
        self.w = {}
        self.free_ids, self.next_id = [], 0
        self.peak = 0
        self.tof = 0.0
        self.by_stage = defaultdict(float)
        self._stage = "?"
        self._weight = 1.0
        self.peak_stage = {}

    # ---- bookkeeping -------------------------------------------------------
    @contextlib.contextmanager
    def stage(self, name):
        old, self._stage = self._stage, name
        try:
            yield
        finally:
            self._stage = old

    @contextlib.contextmanager
    def weight(self, p):
        """Gates emitted inside fire with classical probability p (HMR-conditioned)."""
        old, self._weight = self._weight, self._weight * p
        try:
            yield
        finally:
            self._weight = old

    def _charge(self, k=1.0):
        self.tof += k * self._weight
        self.by_stage[self._stage] += k * self._weight

    def new(self):
        if self.free_ids:
            self.free_ids.sort()
            q = self.free_ids.pop(0)
        else:
            q = self.next_id
            self.next_id += 1
        self.w[q] = np.zeros(self.nw, dtype=np.uint64)
        live = len(self.w)
        self.peak = max(self.peak, live)
        self.peak_stage[self._stage] = max(self.peak_stage.get(self._stage, 0), live)
        return q

    def free(self, q):
        assert not self.w[q].any(), f"wire {q} freed dirty"
        del self.w[q]
        self.free_ids.append(q)

    def live(self):
        return len(self.w)

    # ---- data in / out -----------------------------------------------------
    def load_int(self, values, nbits):
        """Allocate nbits wires holding the little-endian bits of `values`."""
        values = np.asarray(values, dtype=np.uint64)
        out = []
        for i in range(nbits):
            q = self.new()
            bits = ((values >> np.uint64(i)) & np.uint64(1)).astype(np.uint8)
            pad = np.zeros(self.nw * 64, dtype=np.uint8)
            pad[: self.n] = bits
            self.w[q] = np.packbits(pad, bitorder="little").view(np.uint64).copy()
            out.append(q)
        return out

    def bits(self, q):
        return np.unpackbits(self.w[q].view(np.uint8), bitorder="little")[: self.n]

    def read_int(self, wires, signed=False):
        acc = np.zeros(self.n, dtype=np.int64)
        for i, q in enumerate(wires):
            acc |= self.bits(q).astype(np.int64) << i
        if signed:
            sb = 1 << (len(wires) - 1)
            acc = (acc ^ sb) - sb
        return acc

    # ---- gates -------------------------------------------------------------
    def x(self, a):
        self.w[a] ^= self.mask

    def cx(self, a, b):
        self.w[b] ^= self.w[a]

    def swap(self, a, b):
        self.w[a], self.w[b] = self.w[b], self.w[a]

    def ccx(self, a, b, t):
        self.w[t] ^= self.w[a] & self.w[b]
        self._charge()

    def cswap(self, c, a, b):
        d = (self.w[a] ^ self.w[b]) & self.w[c]
        self.w[a] ^= d
        self.w[b] ^= d
        self._charge()

    def and_(self, a, b):
        t = self.new()
        self.w[t] = self.w[a] & self.w[b]
        self._charge()
        return t

    def unand(self, t, a, b):
        """Measurement-based AND uncompute (HMR + CZ_IF): free, needs t == a & b."""
        assert np.array_equal(self.w[t], self.w[a] & self.w[b]), "illegal AND uncompute"
        self.w[t][:] = 0
        self.free(t)

    def assert_zero(self, wires):
        for q in wires:
            assert not self.w[q].any(), f"wire {q} not clean"

    def report(self):
        return dict(Q=self.peak, tof=self.tof, stages=dict(self.by_stage),
                    peak_by_stage=dict(self.peak_stage))
