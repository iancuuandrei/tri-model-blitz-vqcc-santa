#!/usr/bin/env python3
"""
kit.py — Clean-from-source Apache-2.0 Kickmix circuit IR, bit-sliced simulator,
and .kmx text serializer for the Q<=35 m=6 (and Q=34 m=5) delta/d invsqrt architecture.

Copyright 2026 Antigravity Contributors (Apache-2.0).
Algorithmic lineage credited in NOTICE (Craig Gidney, Syed Asad Ali, Danish Ali /
ThemBones, manwithacat, Vadym Kliuchnikov et al.).
"""
from __future__ import annotations

from fractions import Fraction
import numpy as np

ANG_BITS = 64
ONE = "1"
MASK64 = (1 << 64) - 1


class Circ:
    """Reversible + measurement-based uncomputation circuit builder with strict qubit cap."""

    def __init__(self, n_fixed: int = 22, cap: int = 35):
        self.n_fixed = n_fixed
        self.cap = cap
        self.next = n_fixed
        self.free: list[int] = []
        self.live = n_fixed
        self.peak = n_fixed
        self.nbits = 0
        self.bprob: dict[int, float] = {}
        self.ops: list[tuple] = []
        self.blocks: dict[int, list[tuple] | None] = {}
        self.tags: list[tuple[int, str, int]] = []
        self.stage_peaks: dict[str, int] = {}

    def tag(self, name: str) -> None:
        self.tags.append((len(self.ops), name, self.live))
        self.stage_peaks[name] = max(self.stage_peaks.get(name, 0), self.live)

    def _bump_peak(self) -> None:
        if self.live > self.peak:
            self.peak = self.live
        if self.tags:
            nm = self.tags[-1][1]
            if self.live > self.stage_peaks.get(nm, 0):
                self.stage_peaks[nm] = self.live

    def avail(self) -> int:
        return self.cap - self.live

    def alloc(self, n: int) -> list[int]:
        out = []
        for _ in range(n):
            if self.free:
                w = self.free.pop()
            else:
                w = self.next
                self.next += 1
            self.live += 1
            self._bump_peak()
            if self.live > self.cap:
                raise RuntimeError(
                    f"Qubit cap exceeded: live={self.live} > cap={self.cap} "
                    f"(stage={self.tags[-1][1] if self.tags else 'init'})"
                )
            out.append(w)
        return out

    def free_(self, wires) -> None:
        for w in reversed(list(wires)):
            assert w not in self.free, f"Double-free of wire q{w}"
            self.free.append(w)
            self.live -= 1

    def reclaim(self, wires) -> None:
        for w in wires:
            assert w in self.free, f"Wire q{w} not in free pool for reclaim"
            self.free.remove(w)
            self.live += 1
            self._bump_peak()

    def bit(self, prob: float = 0.5) -> int:
        b = self.nbits
        self.nbits += 1
        self.bprob[b] = prob
        return b

    # ---- Basic quantum & classical ops ----
    def x(self, a: int, cond: int | None = None) -> None:
        self.ops.append(("X", a, cond))

    def cx(self, a: int, t: int, cond: int | None = None) -> None:
        assert a != t
        self.ops.append(("CX", a, t, cond))

    def ccx(self, a: int, b: int, t: int, cond: int | None = None) -> None:
        assert len({a, b, t}) == 3
        if cond is None:
            self.ops.append(("CCX", a, b, t))
        else:
            self.ops.append(("XCCX", a, b, t, cond))

    def swap(self, a: int, b: int) -> None:
        if a != b:
            self.ops.append(("SWAP", a, b))

    def cswap(self, c: int, a: int, b: int) -> None:
        assert len({c, a, b}) == 3
        self.ops.append(("CSWAP", c, a, b))

    def z(self, a: int, cond: int | None = None) -> None:
        self.ops.append(("Z", a, cond))

    def cz(self, a: int, b: int, cond: int | None = None) -> None:
        assert a != b
        self.ops.append(("CZ", a, b, cond))

    def ccz(self, a: int, b: int, c: int, cond: int | None = None) -> None:
        assert len({a, b, c}) == 3
        if cond is None:
            self.ops.append(("CCZ", a, b, c))
        else:
            self.ops.append(("XCCZ", a, b, c, cond))

    def neg(self, cond: int | None = None) -> None:
        self.ops.append(("NEG", cond))

    def zp(self, a: int, num: int, cond: int | None = None) -> int:
        idx = len(self.ops)
        self.ops.append(("ZP", a, int(num) & MASK64, cond))
        return idx

    def hmr(self, a: int, cond: int | None = None) -> int:
        if cond is None:
            b = self.bit(0.5)
            self.ops.append(("HMR", a, b))
            return b
        else:
            p = 0.5 * self.bprob.get(cond, 0.5)
            b = self.bit(p)
            self.ops.append(("XHMR", a, b, cond))
            return b

    def band(self, lits: tuple[tuple[int, int], ...]) -> int:
        """Derived classical bit d = AND_{b, pol} (b if pol else ~b). At most one negative literal."""
        lits = tuple((int(b), int(p)) for b, p in lits)
        assert sum(1 for _, p in lits if not p) <= 1 and any(p for _, p in lits)
        pr = 1.0
        for b, p in lits:
            pb = self.bprob.get(b, 0.5)
            pr *= pb if p else (1.0 - pb)
        d = self.bit(pr)
        self.ops.append(("BAND", d, lits))
        return d

    def bxor(self, bits: tuple[int, ...]) -> int:
        bits = tuple(int(b) for b in bits)
        d = self.bit(0.5)
        self.ops.append(("BXOR", d, bits))
        return d

    def and_compute(self, a: int, b: int, t: int | None = None) -> int:
        if t is None:
            t = self.alloc(1)[0]
        assert len({a, b, t}) == 3
        self.ops.append(("ANDC", a, b, t))
        return t

    def and_erase(self, a: int, b: int, t: int, free: bool = True) -> None:
        assert len({a, b, t}) == 3
        self.ops.append(("ANDE", a, b, t))
        if free:
            self.free_([t])

    def cand_compute(self, a: int, b: int, t: int, cond: int) -> None:
        assert len({a, b, t}) == 3
        self.ops.append(("CANDC", a, b, t, cond))

    def cand_erase(self, a: int, b: int, t: int, cond: int) -> None:
        assert len({a, b, t}) == 3
        self.ops.append(("CANDE", a, b, t, cond))

    def xand_erase(self, a: int, b: int, t: int, cond: int) -> None:
        assert len({a, b, t}) == 3
        m = self.bit(0.5 * self.bprob.get(cond, 0.5))
        self.ops.append(("XANDE", a, b, t, cond, m))

    # ---- Explicit undo blocks ----
    def begin_block(self) -> int:
        bid = len(self.blocks)
        self.blocks[bid] = None
        self.ops.append(("BBEG", bid))
        return bid

    def end_block(self, bid: int) -> None:
        self.ops.append(("BEND", bid))

    # ---- Mirroring ----
    @staticmethod
    def mirror_op(o: tuple) -> tuple:
        g = o[0]
        if g == "ANDC":
            return ("ANDE", o[1], o[2], o[3])
        if g == "ANDE":
            return ("ANDC", o[1], o[2], o[3])
        if g == "CANDC":
            return ("CANDE", o[1], o[2], o[3], o[4])
        if g == "CANDE":
            return ("CANDC", o[1], o[2], o[3], o[4])
        if g in ("X", "CX", "CCX", "SWAP", "CSWAP", "Z", "CZ", "CCZ", "NEG", "XCCX", "XCCZ"):
            return o
        if g == "ZP":
            return ("ZP", o[1], (-o[2]) & MASK64, o[3])
        if g in ("CBEG", "CEND"):
            return ("CEND", o[1]) if g == "CBEG" else ("CBEG", o[1])
        raise ValueError(f"Cannot mirror op {o}")

    @classmethod
    def mirror(cls, ops: list[tuple]) -> list[tuple]:
        return [cls.mirror_op(o) for o in reversed(ops)]

    @classmethod
    def mirror_blocks(cls, ops: list[tuple], blocks: dict[int, list[tuple]]) -> list[tuple]:
        out: list[tuple] = []
        i = len(ops) - 1
        while i >= 0:
            o = ops[i]
            if o[0] == "BEND":
                bid = o[1]
                depth = 1
                j = i - 1
                while depth > 0:
                    if ops[j][0] == "BEND":
                        depth += 1
                    elif ops[j][0] == "BBEG":
                        depth -= 1
                    j -= 1
                assert ops[j + 1] == ("BBEG", bid)
                out.extend(blocks[bid])
                i = j
            else:
                out.append(cls.mirror_op(o))
                i -= 1
        return out

    # ---- Cost accounting ----
    def toffolis_exp(self, ops: list[tuple] | None = None) -> float:
        ops = self.ops if ops is None else ops
        tot = 0.0
        for o in ops:
            g = o[0]
            if g in ("CCX", "CCZ", "CSWAP", "ANDC"):
                tot += 1.0
            elif g in ("CANDC", "XCCX", "XCCZ"):
                tot += self.bprob.get(o[4], 0.5)
        return tot

    def stage_counts(self) -> dict[str, float]:
        res = {}
        for i, (pos, name, _) in enumerate(self.tags):
            stop = self.tags[i + 1][0] if i + 1 < len(self.tags) else len(self.ops)
            res[name] = round(self.toffolis_exp(self.ops[pos:stop]), 2)
        return res


class Sim:
    """Vectorized bit-sliced simulator verifying all basis/ancilla/phase invariants."""

    def __init__(self, n: int, nq: int, seed: int = 12345, check: bool = True):
        self.n = n
        self.nq = nq
        self.check = check
        self.rng = np.random.default_rng(seed)
        self.q = [np.zeros(n, dtype=bool) for _ in range(nq)]
        self.bits: dict[int, np.ndarray] = {}
        self.sign = np.zeros(n, dtype=bool)
        self.ang = np.zeros(n, dtype=np.uint64)
        self.fire: list[np.ndarray] | None = None

    def set_word(self, wires: list[int], vals: np.ndarray) -> None:
        vals = np.asarray(vals, dtype=np.int64)
        for k, w in enumerate(wires):
            self.q[w] = ((vals >> k) & 1).astype(bool)

    def get_word(self, wires: list[int], signed: bool = False) -> np.ndarray:
        v = np.zeros(self.n, dtype=np.int64)
        for k, w in enumerate(wires):
            v |= self.q[w].astype(np.int64) << k
        if signed and len(wires):
            top = 1 << (len(wires) - 1)
            v = np.where(v >= top, v - 2 * top, v)
        return v

    def total_phase_u64(self) -> np.ndarray:
        return self.ang + np.where(self.sign, np.uint64(1 << 63), np.uint64(0))

    def run(self, ops: list[tuple], start: int = 0, stop: int | None = None) -> None:
        q = self.q
        bits = self.bits
        for o in ops[start:stop]:
            g = o[0]
            if g == "X":
                _, a, c = o
                q[a] ^= True if c is None else bits[c]
            elif g == "CX":
                _, a, t, c = o
                q[t] ^= q[a] if c is None else (q[a] & bits[c])
            elif g == "CCX":
                _, a, b, t = o
                q[t] ^= q[a] & q[b]
            elif g == "XCCX":
                _, a, b, t, c = o
                q[t] ^= q[a] & q[b] & bits[c]
            elif g == "SWAP":
                _, a, b = o
                q[a], q[b] = q[b].copy(), q[a].copy()
            elif g == "CSWAP":
                _, c, a, b = o
                d = (q[a] ^ q[b]) & q[c]
                q[a] ^= d
                q[b] ^= d
            elif g == "Z":
                _, a, c = o
                self.sign ^= q[a] if c is None else (q[a] & bits[c])
            elif g == "CZ":
                _, a, b, c = o
                v = q[a] & q[b]
                self.sign ^= v if c is None else (v & bits[c])
            elif g == "CCZ":
                _, a, b, c = o
                self.sign ^= q[a] & q[b] & q[c]
            elif g == "XCCZ":
                _, a, b, cc, gbit = o
                self.sign ^= q[a] & q[b] & q[cc] & bits[gbit]
            elif g == "ZP":
                _, a, num, c = o
                on = q[a] if c is None else (q[a] & bits[c])
                self.ang += np.where(on, np.uint64(num), np.uint64(0))
                if self.fire is not None:
                    self.fire.append(on.copy())
            elif g == "NEG":
                _, c = o
                self.sign ^= True if c is None else bits[c]
            elif g == "HMR":
                _, a, b = o
                m = self.rng.integers(0, 2, self.n).astype(bool)
                bits[b] = m
                self.sign ^= q[a] & m
                q[a] = np.zeros(self.n, dtype=bool)
            elif g == "XHMR":
                _, a, b, gbit = o
                gv = bits[gbit]
                m = self.rng.integers(0, 2, self.n).astype(bool) & gv
                bits[b] = m
                self.sign ^= q[a] & m
                q[a] = q[a] & ~gv
            elif g == "ANDC":
                _, a, b, t = o
                if self.check and q[t].any():
                    raise AssertionError(f"ANDC onto nonzero q{t}")
                q[t] ^= q[a] & q[b]
            elif g == "ANDE":
                _, a, b, t = o
                if self.check and (q[t] != (q[a] & q[b])).any():
                    raise AssertionError(f"ANDE mismatch on q{t} != q{a}&q{b}")
                q[t] = np.zeros(self.n, dtype=bool)
            elif g == "CANDC":
                _, a, b, t, gbit = o
                gv = bits[gbit]
                if self.check and (q[t] & gv).any():
                    raise AssertionError(f"CANDC onto nonzero q{t} under b{gbit}")
                q[t] ^= q[a] & q[b] & gv
            elif g == "CANDE":
                _, a, b, t, gbit = o
                gv = bits[gbit]
                if self.check and (q[t] != (q[a] & q[b] & gv)).any():
                    raise AssertionError(f"CANDE mismatch on q{t}")
                q[t] = np.zeros(self.n, dtype=bool)
            elif g == "XANDE":
                _, a, b, t, gbit, mb = o
                gv = bits[gbit]
                ab = q[a] & q[b]
                if self.check and ((q[t] != ab) & gv).any():
                    raise AssertionError(f"XANDE mismatch on q{t} under b{gbit}")
                m = self.rng.integers(0, 2, self.n).astype(bool) & gv
                bits[mb] = m
                self.sign ^= q[t] & m
                q[t] = q[t] & ~gv
                self.sign ^= ab & m
            elif g == "BAND":
                _, d, lits = o
                v = None
                for b, pol in lits:
                    cur = bits[b] if pol else ~bits[b]
                    v = cur.copy() if v is None else (v & cur)
                bits[d] = v
            elif g == "BXOR":
                _, d, btuple = o
                v = None
                for b in btuple:
                    v = bits[b].copy() if v is None else (v ^ bits[b])
                bits[d] = v
            elif g in ("BBEG", "BEND", "CBEG", "CEND"):
                pass
            else:
                raise ValueError(f"Unknown op {o}")


def fmt_half_turns(num: int) -> str:
    """Exact decimal half-turns representation of (num / 2^64 turns) = (2*num / 2^64 half-turns)."""
    fr = Fraction(2 * (int(num) & MASK64), 1 << ANG_BITS) % 2
    den = fr.denominator
    k = den.bit_length() - 1
    assert den == (1 << k), f"Non-dyadic denominator {den}"
    intpart = fr.numerator // den
    rem = fr.numerator % den
    digits = (rem * (10 ** k)) // den if k else 0
    return f"{intpart}." + (str(digits).rjust(k, "0") if k else "0")


def to_kmx(circ: Circ, x_wires: list[int]) -> str:
    """Emit standard Kickmix .kmx text format."""
    lines: list[str] = []
    for w in x_wires:
        lines.append(f"APPEND_TO_REGISTER q{w} r0")
    lines.append('REGISTER r0 "x"')

    bitc = [circ.nbits]

    def cnd(c: int | None) -> str:
        return "" if c is None else f" if b{c}"

    for o in circ.ops:
        g = o[0]
        if g in ("BBEG", "BEND", "CBEG", "CEND"):
            continue
        elif g == "X":
            lines.append(f"X q{o[1]}" + cnd(o[2]))
        elif g == "CX":
            lines.append(f"CX q{o[1]} q{o[2]}" + cnd(o[3]))
        elif g == "CCX":
            lines.append(f"CCX q{o[1]} q{o[2]} q{o[3]}")
        elif g == "XCCX":
            lines.append(f"CCX q{o[1]} q{o[2]} q{o[3]} if b{o[4]}")
        elif g == "SWAP":
            lines.append(f"SWAP q{o[1]} q{o[2]}")
        elif g == "CSWAP":
            lines.append(f"CSWAP q{o[1]} q{o[2]} q{o[3]}")
        elif g == "Z":
            lines.append(f"Z q{o[1]}" + cnd(o[2]))
        elif g == "CZ":
            lines.append(f"CZ q{o[1]} q{o[2]}" + cnd(o[3]))
        elif g == "CCZ":
            lines.append(f"CCZ q{o[1]} q{o[2]} q{o[3]}")
        elif g == "XCCZ":
            lines.append(f"CCZ q{o[1]} q{o[2]} q{o[3]} if b{o[4]}")
        elif g == "ZP":
            lines.append(f"Z_POW q{o[1]} {fmt_half_turns(o[2])}" + cnd(o[3]))
        elif g == "NEG":
            lines.append("NEG" + cnd(o[1]))
        elif g == "HMR":
            lines.append(f"HMR q{o[1]} b{o[2]}")
        elif g == "XHMR":
            lines.append(f"PUSH_CONDITION if b{o[3]}")
            lines.append(f"HMR q{o[1]} b{o[2]}")
            lines.append("POP_CONDITION")
        elif g == "ANDC":
            lines.append(f"CCX q{o[1]} q{o[2]} q{o[3]}")
        elif g == "ANDE":
            b = bitc[0]
            bitc[0] += 1
            lines.append(f"HMR q{o[3]} b{b}")
            lines.append(f"CZ q{o[1]} q{o[2]} if b{b}")
        elif g == "CANDC":
            lines.append(f"CCX q{o[1]} q{o[2]} q{o[3]} if b{o[4]}")
        elif g == "CANDE":
            b = bitc[0]
            bitc[0] += 1
            lines.append(f"HMR q{o[3]} b{b}")
            lines.append(f"PUSH_CONDITION if b{o[4]}")
            lines.append(f"CZ q{o[1]} q{o[2]} if b{b}")
            lines.append("POP_CONDITION")
        elif g == "XANDE":
            _, a, b, t, gbit, mb = o
            lines.append(f"PUSH_CONDITION if b{gbit}")
            lines.append(f"HMR q{t} b{mb}")
            lines.append(f"CZ q{a} q{b} if b{mb}")
            lines.append("POP_CONDITION")
        elif g == "BAND":
            d = o[1]
            pos = [b for b, p in o[2] if p]
            neg = [b for b, p in o[2] if not p]
            for b in pos:
                lines.append(f"PUSH_CONDITION if b{b}")
            lines.append(f"BIT_INVERT b{d}")
            for b in neg:
                lines.append(f"BIT_INVERT b{d} if b{b}")
            for _ in pos:
                lines.append("POP_CONDITION")
        elif g == "BXOR":
            d = o[1]
            for b in o[2]:
                lines.append(f"BIT_INVERT b{d} if b{b}")
        else:
            raise ValueError(f"Unhandled op in to_kmx: {o}")
    return "\n".join(lines) + "\n"
