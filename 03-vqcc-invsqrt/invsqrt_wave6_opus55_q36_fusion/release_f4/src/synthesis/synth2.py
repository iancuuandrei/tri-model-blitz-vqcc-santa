# SPDX-License-Identifier: Apache-2.0
"""Budgeted min-AND synthesis for the gen2 programs (runs under WSL with pysat).

usage: synth2.py <label> <k,k,...> <T> [mode]
  label : a record label from progs2.pkl (frame16, w22, q18, residue, emit_lift_neg, ...)
  T     : at most T internal gates (gates read by other gates); with T clean temporaries
          such a program costs exactly k Toffolis (internal gates first, output-only gates
          XORed straight into the target, internal ones erased by measurement)
Writes work/s2_<label>_k<k>_t<T>.json with the program in polynomial-graph form.
"""
import sys, os, pickle, json, time

W = os.path.dirname(os.path.abspath(__file__))
G = os.path.dirname(W)
sys.path.insert(0, W)
from minand_struct import solve_cegar
sys.path.insert(0, G)
import formulae as FM


def ev_graph(g, bits):
    vals = list(bits)
    for gate in g["gates"]:
        l = 0
        for i in gate["left"]:
            l ^= 1 if i < 0 else vals[i]
        r = 0
        for i in gate["right"]:
            r ^= 1 if i < 0 else vals[i]
        vals.append(l & r)
    out = []
    for o in g["outputs"]:
        v = 0
        for i in o:
            v ^= 1 if i < 0 else vals[i]
        out.append(v)
    return out


def target(label, bits):
    if label == "residue":
        f0 = FM.cofactor0(*bits) & 1
        f1 = FM.cofactor1(*bits) & 1
        return (f1 if bits[5] else f0,)
    name = label.replace("emit_", "").replace("nested_", "")
    g = getattr(FM, name)
    return tuple(ev_graph(g, bits))


def care(label):
    recs = pickle.load(open(os.path.join(W, "progs2.pkl"), "rb"))
    pats = {}
    n = None
    for r in recs:
        if r["label"] != label:
            continue
        n = len(r["inputs"])
        for p in r["patterns"]:
            bits = tuple((p >> i) & 1 for i in range(n))
            pats[bits] = target(label, bits)
    return pats, n


if __name__ == "__main__":
    label = sys.argv[1]
    ks = [int(x) for x in sys.argv[2].split(",")]
    T = int(sys.argv[3])
    pats, n = care(label)
    m = len(next(iter(pats.values())))
    print(label, "n", n, "m", m, "care", len(pats), flush=True)
    for k in ks:
        allowed = {i: set(range(min(i, T))) for i in range(k)}
        t0 = time.time()
        prog, used = solve_cegar(pats, n, m, k, "cadical195", allowed=allowed)
        print(label, "k", k, "T", T, "found" if prog else "infeasible", "%.1fs" % (time.time() - t0), flush=True)
        desc = len(ks) > 1 and ks[0] > ks[-1]
        if prog:
            print("  ", json.dumps(prog), flush=True)
            json.dump(prog, open(os.path.join(W, "s2_%s_k%d_t%d.json" % (label, k, T)), "w"))
            if not desc:
                break
        elif desc:
            break
