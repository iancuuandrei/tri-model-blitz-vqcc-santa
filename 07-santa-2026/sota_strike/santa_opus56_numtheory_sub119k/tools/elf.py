"""Independent exact referee + I/O helpers (pure Python integers)."""
import csv, json, hashlib, os, sys
csv.field_size_limit(1 << 30)
ROOT = r"D:\tri-model-blitz\03-santa-2026-elf-calc"
HERE = os.path.join(ROOT, "sota_strike", "santa_opus56_numtheory_sub119k")
PUZ = os.path.join(ROOT, "data", "official", "puzzles.csv")
FRONT = os.path.join(ROOT, "sota_strike", "santa_opus55_crosscone_22_lns", "submission_crosscone_22.csv")
CLEAN = r"D:\tri-model-blitz\00-alphaevolve-arena\corroborated_final\santa_cleanroom_corroborated.csv"
VERIFIER = os.path.join(ROOT, "target", "release", "elf-calc.exe")

class Puzzle:
    __slots__ = ("id", "starts", "targets", "L", "R")
    def __init__(s, id, starts, targets, L, R): s.id, s.starts, s.targets, s.L, s.R = id, starts, targets, L, R

def load_puzzles(path=PUZ):
    out = {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            out[r["id"]] = Puzzle(r["id"], json.loads(r["starting_values"]), json.loads(r["targets"]), int(r["value_limit"]), int(r["registers"]))
    return out

def replay(p, prog):
    """Exact replay. Returns (length, list of computed values). Raises ValueError on any rule break."""
    if not isinstance(prog, list) or len(prog) > 4096: raise ValueError("bad program")
    R = list(p.starts) + [None] * (p.R - len(p.starts)); need = set(p.targets) - set(p.starts); vals = []
    for n, ins in enumerate(prog):
        if not isinstance(ins, list) or len(ins) != 4: raise ValueError(f"{n}: malformed")
        op, i, j, d = ins
        for k in (i, j, d):
            if type(k) is not int or not 0 <= k < p.R: raise ValueError(f"{n}: register")
        a, b = R[i], R[j]
        if a is None or b is None: raise ValueError(f"{n}: empty source")
        if op == "+": v = a + b
        elif op == "-": v = a - b
        elif op == "*": v = a * b
        elif op == "/":
            if a % b: raise ValueError(f"{n}: inexact")
            v = a // b
        else: raise ValueError(f"{n}: op")
        if not 1 <= v <= p.L: raise ValueError(f"{n}: range")
        R[d] = v; need.discard(v); vals.append(v)
    if need: raise ValueError(f"missing {len(need)} targets")
    return len(prog), vals

def read_sub(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return {r["id"]: r["program"] for r in csv.DictReader(f)}

def load_progs(path, puz=None, strict=True):
    puz = puz or load_puzzles(); raw = read_sub(path); out = {}
    for k, cell in raw.items():
        if k not in puz: continue
        try:
            if len(cell.encode()) > 131072: raise ValueError("cell too long")
            prog = json.loads(cell); replay(puz[k], prog); out[k] = prog
        except ValueError:
            if strict: raise
    return out

def write_sub(path, progs, puz=None):
    puz = puz or load_puzzles()
    tmp = path + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(["id", "program"])
        for k in puz: w.writerow([k, json.dumps(progs[k], separators=(",", ":"))])
    os.replace(tmp, path)

def ssa(p, prog):
    """Value graph: dict value -> (op, a, b) by first computation, plus order."""
    R = list(p.starts) + [None] * (p.R - len(p.starts)); S = set(p.starts); der, order = {}, []
    for op, i, j, d in prog:
        a, b = R[i], R[j]; v = a + b if op == "+" else a - b if op == "-" else a * b if op == "*" else a // b
        R[d] = v
        if v not in der and v not in S: der[v] = (op, a, b); order.append(v)
    return der, order

def peak_live(p, prog):
    live, peak = set(), 0
    for op, i, j, d in reversed(prog):
        out = set(live) | {d}; live.discard(d); live.update((i, j)); peak = max(peak, len(out), len(live))
    return peak

def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()
