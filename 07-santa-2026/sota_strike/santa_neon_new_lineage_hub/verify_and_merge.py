import csv, json, os, sys, hashlib, subprocess, glob

BASE = r"D:\tri-model-blitz\03-santa-2026-elf-calc\sota_strike\santa_neon_new_lineage_hub"
PUZ_PATH = r"D:\tri-model-blitz\03-santa-2026-elf-calc\data\official\puzzles.csv"
SUB_BASE = r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\zikuanqi-santa\submission.csv"
ELF_EXE = r"D:\tri-model-blitz\03-santa-2026-elf-calc\target\release\elf-calc.exe"

def load_puzzles():
    P = {}
    with open(PUZ_PATH, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            P[r["id"]] = (json.loads(r["starting_values"]), json.loads(r["targets"]), int(r["value_limit"]), int(r["registers"]))
    return P

def load_sub(path):
    with open(path, encoding="utf-8") as f:
        return {r["id"]: json.loads(r["program"]) for r in csv.DictReader(f)}

def replay_valid(starts, targets, limit, regs, prog):
    if len(prog) > 4096: return False, set()
    R = list(starts) + [None] * (regs - len(starts))
    vals = set()
    prod = set(starts)
    for ins in prog:
        op, a, b, d = ins
        if not (0 <= a < regs and 0 <= b < regs and 0 <= d < regs): return False, set()
        x, y = R[a], R[b]
        if x is None or y is None: return False, set()
        if op == "+": v = x + y
        elif op == "-":
            if x <= y: return False, set()
            v = x - y
        elif op == "*": v = x * y
        elif op == "/":
            if y == 0 or x % y != 0: return False, set()
            v = x // y
        else: return False, set()
        if v <= 0 or v > limit: return False, set()
        R[d] = v
        vals.add(v)
        prod.add(v)
    if not all(t in prod for t in targets):
        return False, set()
    return True, vals

def parse_r_file(path):
    cur = None; pid = None; tag = ""
    with open(path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            w = line.split()
            if not w: continue
            if w[0] == "R":
                if cur is not None:
                    yield pid, cur, tag
                pid = w[1]
                tag = w[5] if len(w) > 5 else os.path.basename(path)
                cur = []
            elif cur is not None and len(w) >= 4 and w[0] in ("+", "-", "*", "/"):
                cur.append([w[0], int(w[1]), int(w[2]), int(w[3])])
    if cur is not None:
        yield pid, cur, tag

def main():
    r_files = sys.argv[1:] if len(sys.argv) > 1 else sorted(glob.glob(os.path.join(BASE, "wins_*.txt")))
    P = load_puzzles()
    S0 = load_sub(SUB_BASE)
    S = dict(S0)
    win_src = {}
    win_ov = {}

    # Precompute baseline value sets
    base_vals = {}
    for pid, prog in S0.items():
        ok, vs = replay_valid(*P[pid], prog)
        assert ok, f"Baseline invalid on {pid}"
        base_vals[pid] = vs

    for rf in r_files:
        if not os.path.exists(rf): continue
        for pid, prog, tag in parse_r_file(rf):
            if pid not in P: continue
            if len(prog) >= len(S[pid]): continue
            ok, vs = replay_valid(*P[pid], prog)
            if not ok:
                print(f"REJECT invalid candidate {pid} from {rf} len={len(prog)}")
                continue
            ov = len(vs & base_vals[pid]) / max(1, len(vs))
            S[pid] = prog
            win_src[pid] = tag
            win_ov[pid] = ov

    out_csv = os.path.join(BASE, "submission_new_lineage.csv")
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "program"])
        for pid in sorted(P):
            w.writerow([pid, json.dumps(S[pid], separators=(",", ":"))])

    base_tot = sum(len(p) for p in S0.values())
    new_tot = sum(len(p) for p in S.values())
    saved = base_tot - new_tot
    wins = [(len(S0[pid]) - len(S[pid]), pid, len(S0[pid]), len(S[pid]), win_ov[pid], win_src[pid])
            for pid in win_src]
    wins.sort(reverse=True)
    new_lin_wins = [x for x in wins if x[4] < 0.50]
    big_wins = [x for x in wins if x[0] >= 5]

    print(f"Baseline: {base_tot} -> New: {new_tot} (SAVED: {saved} ops across {len(wins)} puzzles)")
    print(f"  <50%-overlap new-lineage wins: {len(new_lin_wins)} puzzles, {sum(x[0] for x in new_lin_wins)} ops saved")
    print(f"  >=5-op breakthroughs: {len(big_wins)} puzzles, {sum(x[0] for x in big_wins)} ops saved")
    if wins:
        print("  Top 25 wins:")
        for d, pid, b, n, ov, src in wins[:25]:
            print(f"    {pid}: {b:3d} -> {n:3d} (-{d:2d} ops) ov={ov:.2f} src={src}")

    sha = hashlib.sha256(open(out_csv, "rb").read()).hexdigest()
    print(f"SHA-256: {sha}")
    res = subprocess.run([ELF_EXE, "verify", "--input", PUZ_PATH, "--submission", out_csv], capture_output=True, text=True)
    print("ELF-CALC VERIFY rc=", res.returncode)
    print(res.stdout.strip())
    if res.stderr.strip(): print("STDERR:", res.stderr.strip())

if __name__ == "__main__":
    main()
