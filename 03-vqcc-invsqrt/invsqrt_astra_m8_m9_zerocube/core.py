# SPDX-License-Identifier: Apache-2.0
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
        # Each smaller repair runs only when it was requested and every
        # longer repair sharing the prefix was skipped.
        ops = self.ops if ops is None else ops
        inhibited={}
        for op in ops:
            if op[0]=='CREDIT':
                inhibited.setdefault(op[2],set()).add(op[3])
        return super().toffolis_exp(ops)-sum(
            .5-2.0**(-1-len(inhibited[o[4]])) for o in ops
            if o[0]=='CANDC' and o[4] in inhibited)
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


def partial_bank(c,src,tgt,cin,debts,C):
    """Keep the low carries on the corresponding divisor positions.

    The upper interval has its own checkpoint schedule using the entire
    clean bank. The last divisor carry is the upper interval's carry-in.
    """
    assert cin is None and src[0]==ONE and C==2
    chain=[]
    z=tgt[0]
    start=len(tgt)-6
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
    NW.game_add(c,src[start:],tgt[start:],z,sub,C)
    for x,y,z in reversed(chain):
        c.ccx(z,y,x)
        c.cx(x,z)
        c.cx(z,y)
    c.x(tgt[0])


def plus(c, src, tgt, cin=None, extra=()):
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
    assert len(set(bank)) == len(bank) and not set(bank) & (set(tgt) | sources)
    C = len(bank)
    from bank import split,partial
    split_at=split(src,tgt,cin,C)
    start = len(c.ops)
    if min(L, 2) <= len(c.free) and (
        split_at or L == 0 or NW.plan(L, C)[0] is not None or NW.cuccaro_need(src, tgt, cin) <= C
    ):
        debts = NW.fwd(c, src, tgt, cin)

        def inverse():
            c.flip(tgt)
            if L == 0:
                NW.fwd(c, src, tgt, cin)
            elif split_at:
                partial(c,src,tgt,cin,debts,C,split_at)
            elif NW.plan(L, C)[0] is not None:
                NW.game_add(c, src, tgt, cin, debts, C)
            else:
                NW.hybrid_add(c, src, tgt, cin, debts, C)
            c.flip(tgt)

        c.install(start, inverse, bank)
    elif NW.cuccaro_need(src,tgt,cin)<=len(c.free):
        NW.hybrid_add(c, src, tgt, cin, {}, len(c.free))
    else:
        from narrow import monomial
        live=[w for w in range(c.cap) if w not in c.free and w not in tgt]
        for j,q in [(0,cin)]+list(enumerate(src)):
            if q is None:continue
            ctl=[] if q==ONE else [q]
            for k in range(n-1,j-1,-1):
                monomial(c,ctl+tgt[j:k],tgt[k],[w for w in live if w!=q])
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


def test(c, w, values, initial=None, n=8000):
    sim = K.Sim(n, c.cap, seed=167)
    x = np.r_[np.arange(1, 260), np.random.default_rng(42).integers(1, 3133453, n - 259)]
    if initial:
        initial(sim, x)
    else:
        sim.set_word(range(22), x)
    start = sim.q.copy()
    sim.run(c.ops)
    for wires, expected in zip(w, values(x)):
        y = sim.get_word(wires)
        a = expected & ((1 << len(wires)) - 1)
        ix = np.flatnonzero(y != a)
        if len(ix):
            print("mismatch", wires, len(ix), list(zip(x[ix[:6]], a[ix[:6]], y[ix[:6]])))
            raise AssertionError
    assert not np.any(sim.q[c.free])
    back = c.rev(c.ops)
    for pos, op in enumerate(back):
        try:
            sim.run([op])
        except Exception:
            print(
                "inverse failure",
                pos,
                back[pos - 9 : pos + 4],
                list(zip(range(c.cap), sim.q.sum(axis=1).tolist())),
            )
            raise
    assert np.array_equal(start, sim.q) and not sim.sign.any(), (
        np.nonzero(np.any(start != sim.q, axis=1)),
        np.sum(sim.sign),
    )
    print("ok", n, c.summary(), flush=True)
