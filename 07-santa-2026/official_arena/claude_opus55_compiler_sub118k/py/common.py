import csv, json, sys, os
csv.field_size_limit(1 << 30)
ROOT = r"D:\tri-model-blitz\03-santa-2026-elf-calc"
WS = ROOT + r"\official_arena\claude_opus55_compiler_sub118k"
PUZ = ROOT + r"\data\official\puzzles.csv"

def load_puzzles(path=PUZ):
    P = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            P[r["id"]] = (json.loads(r["starting_values"]), json.loads(r["targets"]), int(r["value_limit"]))
    return P

def load_sub(path):
    S = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            S[r["id"]] = json.loads(r["program"])
    return S

def check(p, prog):
    """Return True if prog valid for puzzle p=(S,T,L)."""
    s, t, L = p
    if len(prog) > 4096: return False
    reg = [0]*48
    reg[:len(s)] = s
    rem = set(t) - set(s)
    for ins in prog:
        op, i, j, k = ins
        if not (0 <= i < 48 and 0 <= j < 48 and 0 <= k < 48): return False
        a, b = reg[i], reg[j]
        if a == 0 or b == 0: return False
        if op == '+': v = a + b
        elif op == '-':
            if a <= b: return False
            v = a - b
        elif op == '*': v = a * b
        elif op == '/':
            if a % b: return False
            v = a // b
        else: return False
        if v < 1 or v > L: return False
        reg[k] = v
        rem.discard(v)
    return not rem

def write_sub(path, P, S):
    with open(path, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "program"])
        for i in P:
            w.writerow([i, json.dumps(S[i], separators=(",", ":"))])

def classify(p):
    s, t, L = p
    n = len(t)
    import statistics
    med = statistics.median(v.bit_length() for v in t)
    lb = L.bit_length()
    if n <= 5 and max(t).bit_length() <= 12: return 'tiny'
    hi_frac = sum(1 for x in t if x >= 0.1*max(t))/n
    if max(s) > 40 and hi_frac >= 0.99:
        return 'indep_%d' % (40 if lb <= 42 else 50 if lb <= 52 else 60) if lb >= 38 else 'indep_med'
    return 'other'
