"""Shared helpers: load puzzles / submissions, exact referee, SSA value-DAG, liveness."""
import csv, json, math, os, sys
csv.field_size_limit(1 << 30)
ROOT = r"D:\tri-model-blitz\03-santa-2026-elf-calc"
PUZ = os.path.join(ROOT, "data", "official", "puzzles.csv")
REF = os.path.join(ROOT, "sota_strike", "santa_opus55_crosscone_22_lns", "submission_crosscone_22.csv")

def load_puzzles(path=PUZ):
    out = {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            out[r["id"]] = dict(starts=tuple(json.loads(r["starting_values"])),
                                targets=tuple(sorted(json.loads(r["targets"]))),
                                limit=int(r["value_limit"]), registers=int(r["registers"]))
    return out

def load_sub(path=REF):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return {r["id"]: json.loads(r["program"]) for r in csv.DictReader(f)}

def replay(P, prog):
    K = P["registers"]
    R = list(P["starts"]) + [None] * (K - len(P["starts"]))
    need = set(P["targets"]) - set(P["starts"])
    for step, ins in enumerate(prog, 1):
        op, i, j, d = ins
        a, b = R[i], R[j]
        if a is None or b is None:
            raise ValueError(f"step {step}: empty source")
        if op == "+": c = a + b
        elif op == "-": c = a - b
        elif op == "*": c = a * b
        else:
            if a % b: raise ValueError(f"step {step}: inexact division")
            c = a // b
        if not 0 < c <= P["limit"]:
            raise ValueError(f"step {step}: value {c} out of range")
        R[d] = c
        need.discard(c)
    if need:
        raise ValueError(f"{len(need)} targets never reached")
    return len(prog)

def ssa(P, prog):
    """value DAG: der[v] = (op, a, b) for every first-computed value, in program order."""
    S = set(P["starts"]); R = list(P["starts"]) + [None] * (P["registers"] - len(P["starts"]))
    der, order = {}, []
    for op, a, b, c in prog:
        x, y = R[a], R[b]
        v = x + y if op == "+" else x - y if op == "-" else x * y if op == "*" else x // y
        R[c] = v
        if v not in der and v not in S:
            der[v] = (op, x, y); order.append(v)
    return der, order

def peak_live(prog):
    live, peak = set(), 0
    for op, i, j, d in reversed(prog):
        live_out = set(live)
        live.discard(d); live.update((i, j))
        peak = max(peak, len(live_out), len(live))
    return peak

def bits(v):
    return math.log2(v) if v > 0 else 0.0

def family_guess(P):
    """cheap proxy for the 'independent' family: all targets in the top decade, large starts."""
    T = P["targets"]; L = P["limit"]
    top = all(t * 10 >= L // 2 for t in T)   # loose
    return top
