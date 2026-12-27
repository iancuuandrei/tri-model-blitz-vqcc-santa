# SPDX-License-Identifier: Apache-2.0
"""Care-set and cost probe for the small XOR-AND programs of the gen2 generator.

Records, for every call of via / nested / emit_acc(lift_neg) / residue.rebuild, the input
wires and the first emitted op (by object identity), builds the whole circuit, simulates
it on all x and collects the input patterns seen at each call. Writes work/progs2.pkl.
"""
import sys, os, pickle, time
import numpy as np

G = os.environ.get("GEN", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, G)
sys.path.insert(0, os.path.join(G, "vendor"))
os.chdir(G)
import core
import program as PR
import formulae as FM
import invsqrt_fw_chiprog as CP
import bm, endpoint, folded, nested as NS
import build

K = core.K
NAMES = {id(getattr(FM, n)): n for n in dir(FM) if isinstance(getattr(FM, n), dict) and "gates" in getattr(FM, n)}
REC = []
STACK = []


def tof(ops):
    n = 0.0
    for o in ops:
        g = o[0]
        if g in ("CCX", "ANDC", "CSWAP", "CCZ"):
            n += 1
        elif g == "CANDC":
            n += 0.5
    return n


def recorder(label_of, inputs_of):
    def deco(fn):
        def w(c, *a, **kw):
            ops = c.ops
            n0 = len(ops)
            STACK.append(1)
            r = fn(c, *a, **kw)
            STACK.pop()
            if STACK:
                return r
            first = ops[n0] if len(ops) > n0 else None
            REC.append(dict(label=label_of(a, kw), inputs=list(inputs_of(a, kw)), first=first,
                            cost=tof(ops[n0:]), free=len(c.free), tag=c.tags[-1][1] if c.tags else None))
            return r
        return w
    return deco


def via_label(a, kw):
    return NAMES.get(id(a[2]), "?prog")


via_w = recorder(via_label, lambda a, kw: a[0])(PR.via)
bm.via = via_w
endpoint.via = via_w
PR.via = via_w
NS.nested = recorder(lambda a, kw: "nested_" + a[2], lambda a, kw: a[0])(NS.nested)
_emit_acc = CP.emit_acc


def emit_acc_w(c, prog, inputs, targets, nfree, **kw):
    name = NAMES.get(id(prog), None)
    if name is None or STACK:
        return _emit_acc(c, prog, inputs, targets, nfree, **kw)
    ops = c.ops
    n0 = len(ops)
    r = _emit_acc(c, prog, inputs, targets, nfree, **kw)
    REC.append(dict(label="emit_" + name, inputs=list(inputs), first=ops[n0] if len(ops) > n0 else None,
                    cost=tof(ops[n0:]), free=nfree, tag=c.tags[-1][1]))
    return r


CP.emit_acc = emit_acc_w
folded.rebuild = recorder(lambda a, kw: "residue", lambda a, kw: a[0])(folded.rebuild)

from oracle import config

coef = config("root")
coef.setdefault("complement", False)
c, data = build.make(coef, "root")
print("estimate", data["estimate"], "records", len(REC), flush=True)
ops = c.ops
pos = {}
for i, o in enumerate(ops):
    pos.setdefault(id(o), i)
for r in REC:
    r["index"] = pos.get(id(r["first"]), None)
    print(r["label"], r["tag"], "idx", r["index"], "cost", r["cost"], "free", r["free"], "n_in", len(r["inputs"]))

# Simulate all x in chunks and collect patterns.
probes = sorted([(r["index"], j) for j, r in enumerate(REC) if r["index"] is not None])
pats = [set() for _ in REC]
MAXX = 3133452
CH = 1 << 20
t0 = time.time()
for lo in range(1, MAXX + 1, CH):
    x = np.arange(lo, min(MAXX, lo + CH - 1) + 1, dtype=np.int64)
    s = K.Sim(len(x), c.cap)
    s.set_word(range(22), x)
    cur = 0
    for idx, j in probes:
        s.run(ops, cur, idx)
        cur = idx
        w = REC[j]["inputs"]
        vals = np.zeros(len(x), np.int64)
        for k, q in enumerate(w):
            if q == "1":
                vals |= 1 << k
            else:
                vals |= s.q[q].astype(np.int64) << k
        for v in np.unique(vals):
            pats[j].add(int(v))
    print("chunk", lo, "%.1fs" % (time.time() - t0), flush=True)
out = []
for r, p in zip(REC, pats):
    d = {k: v for k, v in r.items() if k != "first"}
    d["patterns"] = sorted(p)
    out.append(d)
pickle.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "progs2.pkl"), "wb"))
for d in out:
    print(d["label"], d["tag"], "n_in", len(d["inputs"]), "care", len(d["patterns"]), "cost", d["cost"])
