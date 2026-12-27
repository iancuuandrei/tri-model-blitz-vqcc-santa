import csv, json, os, sys, hashlib, subprocess, collections

BASE = r"D:\tri-model-blitz\03-santa-2026-elf-calc\sota_strike\santa_neon_new_lineage_hub"
PUZ_PATH = r"D:\tri-model-blitz\03-santa-2026-elf-calc\data\official\puzzles.csv"
REF_ORACLE = r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\zikuanqi-santa\submission.csv"
ELF_EXE = r"D:\tri-model-blitz\03-santa-2026-elf-calc\target\release\elf-calc.exe"
FORENSIC = os.path.join(BASE, "forensic_1000.json")

def load_puzzles():
    P = {}
    with open(PUZ_PATH, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            P[r["id"]] = (json.loads(r["starting_values"]), json.loads(r["targets"]), int(r["value_limit"]), int(r["registers"]))
    return P

def load_oracle_stats(P):
    # READ-ONLY oracle: used strictly for length comparison and overlap diagnostics (NEVER copied!)
    ref_len = {}
    ref_vals = {}
    with open(REF_ORACLE, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            pid = r["id"]
            prog = json.loads(r["program"])
            ref_len[pid] = len(prog)
            ok, vs = replay_valid(*P[pid], prog)
            assert ok, f"Oracle invalid on {pid}"
            ref_vals[pid] = vs
    return ref_len, ref_vals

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
                tag = os.path.basename(path) + ":" + (w[5] if len(w) > 5 else "")
                cur = []
            elif cur is not None and len(w) >= 4 and w[0] in ("+", "-", "*", "/"):
                cur.append([w[0], int(w[1]), int(w[2]), int(w[3])])
    if cur is not None:
        yield pid, cur, tag

def main():
    args = sys.argv[1:]
    write_csv = False
    out_csv = os.path.join(BASE, "submission_clean_new_lineage.csv")
    r_files = []
    i = 0
    while i < len(args):
        if args[i] == "--write":
            write_csv = True
        elif args[i] == "--out" and i + 1 < len(args):
            i += 1
            out_csv = args[i]
        else:
            r_files.append(args[i])
        i += 1

    P = load_puzzles()
    ref_len, ref_vals = load_oracle_stats(P)
    cat_map = {}
    if os.path.exists(FORENSIC):
        for r in json.load(open(FORENSIC)):
            mb = r["max_b"]
            if mb <= 10: c = "tiny"
            elif r["min_b"] >= mb - 5 and r["min_diff_bits"] >= mb - 14 and r["near_mult_pairs"] == 0: c = f"true_indep_{(mb//10)*10}b"
            elif r["near_mult_pairs"] >= 15: c = "mult_rich"
            elif r["small_diffs_20"] >= 2 or r["max_gcd_b"] >= 16: c = "shared_structured"
            else: c = "mixed_other"
            cat_map[r["id"]] = c

    best_prog = {}
    best_vals = {}
    best_src = {}
    invalid_cnt = 0

    for rf in r_files:
        if not os.path.exists(rf):
            print(f"WARN: missing {rf}")
            continue
        for pid, prog, tag in parse_r_file(rf):
            if pid not in P: continue
            if pid in best_prog and len(prog) >= len(best_prog[pid]): continue
            ok, vs = replay_valid(*P[pid], prog)
            if not ok:
                invalid_cnt += 1
                print(f"REJECT invalid clean candidate {pid} from {rf} len={len(prog)}")
                continue
            best_prog[pid] = prog
            best_vals[pid] = vs
            best_src[pid] = tag

    n_have = len(best_prog)
    tot_clean = sum(len(best_prog[p]) for p in best_prog)
    tot_ref = sum(ref_len[p] for p in best_prog)
    print(f"=== 100% CLEAN-ROOM SUMMARY ({n_have}/1000 puzzles covered, invalid_rejected={invalid_cnt}) ===")
    if n_have > 0:
        ratio = tot_clean / max(1, tot_ref)
        print(f"  Covered Clean Total : {tot_clean} vs Ref Oracle : {tot_ref} (diff={tot_clean - tot_ref:+d}, ratio={ratio:.4f}, proj_1000={int(round(123788 * ratio))})")

    beats = []
    ties = []
    near = []
    cat_stats = collections.defaultdict(lambda: [0, 0, 0, 0, 0]) # cnt, clean, ref, beats, ties
    ovs = []
    for pid in sorted(best_prog):
        cl = len(best_prog[pid])
        rl = ref_len[pid]
        vs = best_vals[pid]
        ov = len(vs & ref_vals[pid]) / max(1, len(vs))
        ovs.append(ov)
        c = cat_map.get(pid, "unknown")
        st = cat_stats[c]
        st[0] += 1; st[1] += cl; st[2] += rl
        if cl < rl:
            st[3] += 1
            beats.append((rl - cl, pid, rl, cl, ov, best_src[pid], c))
        elif cl == rl:
            st[4] += 1
            ties.append((pid, rl, ov, c))
        elif cl <= rl + 3:
            near.append((cl - rl, pid, rl, cl, ov, c))

    beats.sort(reverse=True)
    avg_ov = sum(ovs) / max(1, len(ovs))
    lt50_ov = sum(1 for x in ovs if x < 0.50)
    print(f"  Strict BEATS (< ref): {len(beats)} puzzles, {sum(x[0] for x in beats)} ops below 123,788!")
    print(f"  Exact TIES  (== ref): {len(ties)} puzzles")
    print(f"  Near-Ref (+1..+3)   : {len(near)} puzzles")
    print(f"  Lineage Independence: avg_overlap={avg_ov:.3f}, <50%_overlap={lt50_ov}/{n_have} ({100.0*lt50_ov/max(1,n_have):.1f}%)")
    print("\n  By category:")
    for c, st in sorted(cat_stats.items(), key=lambda kv: -kv[1][2]):
        print(f"    {c:18s}: n={st[0]:3d} clean={st[1]:6d} ref={st[2]:6d} diff={st[1]-st[2]:+6d} ratio={st[1]/max(1,st[2]):.4f} beat={st[3]:3d} tie={st[4]:3d}")

    if beats:
        print(f"\n  Top {min(40, len(beats))} Strict Clean-Room Beats (< 123,788):")
        for d, pid, rl, cl, ov, src, c in beats[:40]:
            print(f"    {pid} [{c:17s}]: ref={rl:3d} -> clean={cl:3d} (-{d:2d} ops) ov={ov:.2f} src={src}")

    if write_csv:
        if n_have != len(P):
            missing = sorted(set(P) - set(best_prog))
            print(f"ERROR: Cannot write full clean-room submission: missing {len(missing)} puzzles (first 10: {missing[:10]})")
            sys.exit(1)
        with open(out_csv, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["id", "program"])
            for pid in sorted(P):
                w.writerow([pid, json.dumps(best_prog[pid], separators=(",", ":"))])
        sha = hashlib.sha256(open(out_csv, "rb").read()).hexdigest()
        print(f"\nWrote 100% Clean-Room CSV: {out_csv}")
        print(f"SHA-256: {sha}")
        res = subprocess.run([ELF_EXE, "verify", "--input", PUZ_PATH, "--submission", out_csv], capture_output=True, text=True)
        print("ELF-CALC VERIFY rc=", res.returncode)
        print(res.stdout.strip())
        if res.stderr.strip():
            print("STDERR:", res.stderr.strip())

if __name__ == "__main__":
    main()
