# SPDX-License-Identifier: Apache-2.0
"""Small reversible XOR/AND circuits. A borrowed line is returned unchanged."""

from core import *
from logic import evaluate
import json
import invsqrt_fw_chiprog as CP
from functools import lru_cache


@lru_cache(None)
def program(nm):
    if nm.startswith("1"):
        return json.loads((ROOT / "analysis/signs.json").read_text())[nm]
    if nm == "w22":
        file = "w22_k6_m7_fc16"
    elif nm.startswith("w"):
        file = "m7_prog_" + nm
    else:
        file = "sc8_" + nm + ".prog"
    d = json.loads((ROOT / "vendor" / (file + ".json")).read_text())
    if "stages" in d:
        s = d["stages"][0]
        d["gates"] = s["gates"]
        d["outputs"] = [
            s["out"] + [len(d["inputs"]) + i for i in range(s["internal"], len(s["gates"]))]
        ]
    return d


def via(c, inputs, target, prog, borrow=(), initial_zero=True):
    """Expand a product DAG, borrowing a data line for a product if its influence is affine."""
    n = len(inputs)
    sched = (
        CP.schedule_acc(prog, n, len(c.free)) if initial_zero else CP.schedule(prog, n, len(c.free))
    )
    if sched:
        fun = CP.emit_acc if initial_zero else CP.emit
        fun(c, prog, inputs, [target], len(c.free), sched=sched)
        return
    gates = prog["gates"]
    k = 0
    for g in gates:
        k = max(k, *g["left"], *g["right"])
    outputs = prog["outputs"][0]

    # Materialize only the internal gates. An output-only AND can go straight into target.
    def emit(g, seq, t, kind):
        evaluate(c, seq, g["left"], g["right"], lambda a, b: kind(a, b, t))

    internal = {i for g in gates for i in g["left"] + g["right"] if i >= n}

    def recurse(i, seq, dirty, callback=None):
        if i == len(gates):
            if callback is not None:
                callback(seq)
                return
            for j in outputs:
                if j < 0:
                    c.x(target)
                elif j < n or j in internal:
                    c.cx(seq[j], target)
                else:
                    emit(gates[j - n], seq, target, c.ccx)
            return
        g = gates[i]
        if n + i not in internal:
            return recurse(i + 1, seq + [None], dirty, callback)
        if c.free:
            w = c.alloc()[0]
            emit(g, seq, w, c.and_compute)
            recurse(i + 1, seq + [w], dirty, callback)
            emit(g, seq, w, c.and_erase)
            return
        # The last internal AND can be carried on an arbitrary dirty qubit.
        # The Boolean derivative wrt that gate is affine when no other internal AND follows.
        if max(internal) > n + i:
            if prog == program("16after"):
                assert i == 0
                d, e = dirty[:2]
                emit(g, seq, d, c.ccx)
                recurse(i + 1, seq + [d], dirty[1:], callback)
                emit(g, seq, d, c.ccx)
                # d_out/d_g0 = 1 + (1+3+g0) + (2+3+g0+g1) + 1
                for a in (1, 2):
                    c.ccx(d, inputs[a], target)

                def product(a, b):
                    for _ in range(2):
                        c.ccx(a, b, e)
                        c.ccx(e, d, target)

                evaluate(c, seq, [0], [2, 4], product)
                return
            # m7 w23. Its last two hidden products can both borrow a dirty line.
            assert prog == program("w23") and i == 1 and len(dirty) >= 2
            d, e = dirty[:2]
            emit(g, seq, d, c.ccx)
            recurse(i + 1, seq + [d], dirty[1:], callback)
            emit(g, seq, d, c.ccx)
            c.cx(d, target)

            # Difference under toggling g1 is 1 + (0+1+3+4+5+g0)(1+2+3+5).
            def diff(a, b):
                for _ in range(2):
                    c.ccx(a, b, e)
                    c.ccx(e, d, target)

            evaluate(c, seq, [0, 1, 3, 4, 5, 6], [1, 2, 3, 5], diff)
            return
        assert dirty and max(internal) == n + i, (n, len(c.free), i, internal)
        w = dirty[0]
        l = set()
        if n + i in outputs:
            l.add(-1)
        for j in outputs:
            if j < n or j in internal:
                continue
            u, v = gates[j - n]["left"], gates[j - n]["right"]
            if n + i in u:
                l.symmetric_difference_update(v)
            if n + i in v:
                l.symmetric_difference_update(u)
            if n + i in u and n + i in v:
                l.symmetric_difference_update([-1])
        l.discard(n + i)
        # Standard dirty toggle, plus the offset g=0. Combine the two affine products.
        emit(g, seq, w, c.ccx)
        recurse(i + 1, seq + [w], dirty[1:], callback)
        emit(g, seq, w, c.ccx)
        if -1 in l:
            c.cx(w, target)
        l.discard(-1)
        if l:
            f = min(l)
            others = sorted(l - {f})
            for a in others:
                c.cx(seq[a], seq[f])
            c.ccx(w, seq[f], target)
            for a in others:
                c.cx(seq[a], seq[f])
        return

    recurse(0, inputs, borrow)


def check():
    from prefix import states

    v, W, S = states()
    w = {f"w{i}": 1 - S[i - 9] for i in range(20, 26)}
    sig = {f"q{i + 15}": v >> i & 1 for i in range(7)}
    sig.update(w)
    for name in ["w22", "w23", "w24", "q18", "q19", "q20", "q21"]:
        p = program(name)
        a = [sig[t] for t in p["inputs"]]

        def val(s):
            z = np.zeros_like(v)
            for j in s:
                z ^= 1 if j == -1 else a[j]
            return z

        for g in p["gates"]:
            a.append(val(g["left"]) & val(g["right"]))
        res = val(p["outputs"][0])
        bad = np.flatnonzero(res != sig[name])
        print(name, len(bad), np.unique(v[bad])[:14])


if __name__ == "__main__":
    check()
