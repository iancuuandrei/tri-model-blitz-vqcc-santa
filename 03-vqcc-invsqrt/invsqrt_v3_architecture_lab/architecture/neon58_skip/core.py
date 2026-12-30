# SPDX-License-Identifier: Apache-2.0
# Modified for scale flag transport on 29 December 2026.
# Modified for the December 2026 VQCC inverse square root research release.
"""A two-way assembler. A block can use different scratch sets in the two directions."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "vendor"))
import invsqrt_fc_kit as K
import invsqrt_fc_arith as A
import invsqrt_fc_narrow as NW
import root, norm_root
import numpy as np

ONE = "1"


class Tape(K.Circ):
    def __init__(self, width=36):
        super().__init__(22)
        self.cap = width
        self.narrow = True
        self.blocks = {}
        self.extra = []
        self.rows = []
        self.free = list(range(width - 1, 21, -1))
        self.next = width

    def alloc(self, k=1):
        if len(self.free) < k:
            raise ValueError(("out of space", k, self.tags[-1], self.live, self.free))
        return super().alloc(k)

    def free_(self, ws):
        ws = list(ws)
        assert not set(ws) & set(self.free) and len(ws) == len(set(ws))
        return super().free_(ws)

    def reclaim(self, ws):
        for w in ws:
            self.free.remove(w)
            self.live += 1

    def begin_block(self):
        k = len(self.blocks)
        self.blocks[k] = None
        self.ops.append(("BBEG", k))
        return k

    def end_block(self, k):
        self.ops.append(("BEND", k))

    def rev(self, ops):
        return K.Circ.mirror_blocks(ops, self.blocks)

    def toffolis_exp(self, ops=None):
        # Exact expected product count tracking BIT_STORE0 / CREDIT inhibitions
        # over the local Boolean support of each conditioned product gate.
        ops = self.ops if ops is None else ops
        cond = {}
        stack = []
        total = 0.0

        def prob(gs):
            if not gs:
                return 1.0
            def keys(x):
                return {x[1]} if x[0] == "v" else keys(x[1]) | keys(x[2])
            def ev(x, env):
                if x[0]=="inv":return not ev(x[1],env)
                return env[x[1]] if x[0] == "v" else (ev(x[1], env) and not ev(x[2], env))
            ids = sorted(set().union(*(keys(g) for g in gs)))
            hits = 0
            for m in range(1 << len(ids)):
                env = {b: (m >> i) & 1 for i, b in enumerate(ids)}
                hits += int(all(ev(g, env) for g in gs))
            return hits / float(1 << len(ids))

        def get(b):
            return cond.setdefault(b, ("v", b))

        for op in ops:
            g = op[0]
            if g == "HMR":
                cond[op[2]] = ("v", op[2])
            elif g == "INV":
                b=op[1]
                cond[b]=("inv",get(b),get(b))
            elif g == "PUSH":
                stack.append(get(op[1]))
            elif g == "POP":
                stack.pop()
            elif g == "CREDIT":
                cond[op[2]] = ("blk", get(op[2]), get(op[3]))
            elif g == "BST0":
                cond[op[1]] = ("blk", get(op[1]), get(op[2]))
            elif g in ("CCX", "CSWAP", "ANDC"):
                total += prob(stack)
            elif g == "CCZ":
                total += prob(stack + ([get(op[4])] if len(op) == 5 and op[4] is not None else []))
            elif g == "CANDC":
                total += prob(stack + [get(op[4])])
        return total

    def summary(self):
        out = []
        for (i, nm, n), (j, _, _) in zip(self.tags, self.tags[1:] + [(len(self.ops), "end", 0)]):
            f = self.ops[i:j]
            out.append(
                (
                    nm,
                    n,
                    self.stage_peaks[nm],
                    self.toffolis_exp(f),
                    self.toffolis_exp(self.rev(f)) if nm != "END" else 0,
                )
            )
        return out

    def install(self, start, func, spares=None):
        f = self.ops
        sub = f[start:]
        del f[start:]
        bid = self.begin_block()
        f.extend(sub)
        self.end_block(bid)
        state = self.free, self.live
        self.ops = []
        if spares is None and self.tags[-1][1] == "DIV1":
            spares = [self.rare] + self.free
        self.free = list(self.free if spares is None else spares)
        self.live = self.cap - len(self.free)
        func()
        assert self.live == self.cap - len(self.free)
        self.blocks[bid] = self.ops
        self.ops = f
        self.free, self.live = state

    def flip(self, wires):
        for w in wires:
            self.x(w)

    def xor(self, t, *signals):
        for w in signals:
            if w == ONE:
                self.x(t)
            elif w is not None:
                self.cx(w, t)

    def erase_later(self, w, fn):
        i = len(self.ops)
        b = self.hmr(w)

        def rebuild():
            fn()
            self.z(w, b)

        self.install(i, rebuild, self.free + self.extra)
        self.free_([w])


def _roll5_two_clean(c, src, tgt, cin, debts):
    """Two-clean reverse adder on a 7-bit upper block (L=5 carries) using cubic CCZ
    two-step carry phase repayment (8.125 T vs 8.25 T for partial6, -0.125 T per row)."""
    assert len(tgt) == 7 and len(c.free) == 2
    L = 5

    def xadd(a, t):
        if a == ONE:
            c.x(t)
        elif a is not None:
            c.cx(a, t)

    def basis(i, cw, undo=False):
        a, b = src[i], tgt[i]
        assert isinstance(a, int)
        if not undo:
            xadd(a, b)
        xadd(cw, a)
        if undo:
            xadd(a, b)

    def write_sum(i, cw):
        xadd(src[i], tgt[i])
        xadd(cw, tgt[i])

    def place(i, cw, tw, cond=None):
        k = i - 1
        basis(k, cw)
        if cond is None:
            c.and_compute(src[k], tgt[k], tw)
        else:
            c.cand_compute(src[k], tgt[k], tw, cond)
        basis(k, cw, True)
        if cw is not None:
            c.cx(cw, tw, cond)

    def clear(i, cw, tw, cond=None):
        k = i - 1
        if cw is not None:
            c.cx(cw, tw, cond)
        basis(k, cw)
        if cond is None:
            c.and_erase(src[k], tgt[k], tw, free=False)
        else:
            c.cand_erase(src[k], tgt[k], tw, cond)
        basis(k, cw, True)

    def pay(i, cw, bit, guard=None):
        # Phase (-1)^(bit * c_i) given c_{i-1} on wire cw (optionally guarded by guard).
        k = i - 1
        if cw is not None:
            if guard is not None:
                c.push_cond(guard)
            c.z(cw, bit)
            if guard is not None:
                c.pop_cond()
        basis(k, cw)
        if guard is not None:
            c.push_cond(guard)
        c.cz(src[k], tgt[k], bit)
        if guard is not None:
            c.pop_cond()
        basis(k, cw, True)

    def pay2(j, cw, bit):
        # Phase (-1)^(bit * c_j) given c_{j-2} on wire cw via one cubic CCZ:
        # c_j = c_{j-2} ^ (b^c_{j-2})(b^t) ^ (a^c_{j-2})(a^s)(1^b^t).
        i = j - 2
        v, b = tgt[i + 1], src[i + 1]
        pay(j, cw, bit)
        xadd(b, v)
        c.x(v)
        basis(i, cw)
        c.ccz(src[i], tgt[i], v, bit)
        basis(i, cw, True)
        c.x(v)
        xadd(b, v)

    # Forward sweep across the 7-bit block, rolling carries across the 2 clean wires.
    free = c.alloc(2)
    G = {}
    cw = {0: cin}
    write_sum(0, cw[0])
    for i in range(1, L + 1):
        cw[i] = free[(i - 1) % 2]
        place(i, cw[i - 1], cw[i])
        if i in debts:
            c.z(cw[i], debts[i])
        write_sum(i, cw[i])
        if 2 <= i < L:
            if i == 2:
                clear(1, cw[0], cw[1])
            else:
                G[i - 1] = c.hmr(cw[i - 1])
    # Top bit (index 6 = L + 1)
    a_top, b_top, t_top = src[L], tgt[L], tgt[L + 1]
    if a_top == ONE:
        c.x(cw[L]); c.x(b_top); c.ccx(cw[L], b_top, t_top); c.x(b_top); c.x(cw[L])
    else:
        basis(L, cw[L]); c.ccx(a_top, b_top, t_top); basis(L, cw[L], True)
    write_sum(L + 1, cw[L])
    clear(L, cw[L - 1], cw[L])
    G[L - 1] = c.hmr(cw[L - 1])
    # Highest-active-ghost switch on G = {2, 3, 4} (1 guard level, 0 recursive ghosts).
    for j in (4, 3, 2):
        g = G[j]
        L_sub = j - 2
        rc = {0: cin}
        for i in range(1, L_sub + 1):
            rc[i] = free[(i - 1) % 2]
            place(i, rc[i - 1], rc[i], cond=g)
            if i in G:
                c.z(rc[i], G[i])
        if (j - 1) in G:
            pay(j - 1, rc[L_sub], G[j - 1], guard=g)
        pay2(j, rc[L_sub], g)
        if L_sub >= 1:
            clear(L_sub, rc[L_sub - 1], rc[L_sub], cond=g)
        if L_sub >= 2:
            clear(1, rc[0], rc[1], cond=g)
        for k in (2, 3, 4):
            if k < j:
                c.bit_store0(G[k], g)
    c.free_(free)


def partial_bank(c,src,tgt,cin,debts,C):
    """Keep the low carries on the corresponding divisor positions.

    The upper 7-bit interval (L=5) runs the two-clean cubic-CCZ carry schedule
    (8.125 T vs 8.25 T), saving 0.125 T on each of the four C=2 MAIN rows.
    """
    assert cin is None and src[0]==ONE and C==2
    chain=[]
    z=tgt[0]
    start=len(tgt)-7
    for i in range(1,start):
        x,y=src[i],tgt[i]
        assert isinstance(x,int)
        c.cx(x,y)
        c.cx(x,z)
        c.ccx(z,y,x)
        if i+1 in debts:c.z(x,debts[i+1])
        chain.append((x,y,z))
        z=x
    sub={i-start:m for i,m in debts.items() if i>start}
    _roll5_two_clean(c,src[start:],tgt[start:],z,sub)
    for x,y,z in reversed(chain):
        c.ccx(z,y,x)
        c.cx(x,z)
        c.cx(z,y)
    c.x(tgt[0])


def plus(c, src, tgt, cin=None, extra=(), release=None, settle=None):
    if not tgt:
        return
    src = (list(src) + [None] * len(tgt))[: len(tgt)]
    sources = set(src) | {cin}
    assert not sources & set(tgt)
    assert not (set(tgt) | sources) & set(c.free)
    n = len(tgt)
    if n == 1:
        c.xor(tgt[0], src[0], cin)
        return
    L = max(0, n - 2 - NW.free_prefix(src, n, cin))
    bank = c.free + c.extra + list(extra)
    if c.tags[-1][1] == "DIV1":
        bank = [c.rare] + bank
    assert len(set(bank)) == len(bank) and not set(bank) & (set(tgt) | sources)
    C = len(bank)
    start = len(c.ops)
    if min(L, 2) <= len(c.free) and (
        L == 0 or NW.plan(L, C)[0] is not None or NW.cuccaro_need(src, tgt, cin) <= C
    ):
        debts = NW.fwd(c, src, tgt, cin)

        def inverse():
            c.flip(tgt)
            if L == 0:
                NW.fwd(c, src, tgt, cin)
            elif C==2 and cin is None and src[0]==ONE and L>=5 and all(isinstance(z,int) for z in src[1:len(tgt)-2]):
                partial_bank(c,src,tgt,cin,debts,C)
            elif NW.plan(L, C)[0] is not None:
                NW.game_add(c, src, tgt, cin, debts, C,release=release,settle=settle)
            else:
                NW.hybrid_add(c, src, tgt, cin, debts, C)
            c.flip(tgt)

        c.install(start, inverse, bank)
    else:
        NW.hybrid_add(c, src, tgt, cin, {}, len(c.free))
    f = c.ops[start:]
    c.rows.append(
        [
            c.tags[-1][1],
            list(tgt),
            src,
            cin,
            len(c.free),
            C,
            c.toffolis_exp(f),
            c.toffolis_exp(c.rev(f)),
        ]
    )


def row(c, s, src, tgt, cin=None, extra=()):
    def frame():
        for w in tgt:
            if s != ONE:
                c.xor(w, ONE, s)

    frame()
    plus(c, src, tgt, cin, extra)
    frame()
