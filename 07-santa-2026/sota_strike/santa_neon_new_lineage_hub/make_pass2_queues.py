import csv, json, os, sys
from collections import defaultdict

BASE = r"D:\tri-model-blitz\03-santa-2026-elf-calc\sota_strike\santa_neon_new_lineage_hub"
PUZ_PATH = r"D:\tri-model-blitz\03-santa-2026-elf-calc\data\official\puzzles.csv"
REF_ORACLE = r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\zikuanqi-santa\submission.csv"

def load_puzzles():
    P = {}
    with open(PUZ_PATH, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            P[r["id"]] = (json.loads(r["starting_values"]), json.loads(r["targets"]), int(r["value_limit"]), int(r["registers"]))
    return P

def load_ref_len():
    ref = {}
    with open(REF_ORACLE, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            ref[r["id"]] = len(json.loads(r["program"]))
    return ref

def replay_valid(starts, targets, limit, regs, lines):
    R = [0] * regs
    dfn = [False] * regs
    for i, v in enumerate(starts):
        if i < regs: R[i] = v; dfn[i] = True
    need = set(targets) - set(starts)
    for ln in lines:
        op, a, b, d = ln[0], ln[1], ln[2], ln[3]
        if not (0 <= a < regs and 0 <= b < regs and 0 <= d < regs): return False
        if not dfn[a] or not dfn[b]: return False
        x, y = R[a], R[b]
        if op == '+': v = x + y
        elif op == '-':
            if x <= y: return False
            v = x - y
        elif op == '*': v = x * y
        elif op == '/':
            if y == 0 or x % y != 0: return False
            v = x // y
        else: return False
        if v <= 0 or v > limit: return False
        R[d] = v; dfn[d] = True; need.discard(v)
    return len(need) == 0

def main():
    P = load_puzzles()
    ref = load_ref_len()
    rfiles = sys.argv[1:]
    if not rfiles:
        # Default: ALL our own 100% clean-room R-files
        cands = [
            "clean_all1000_pass1.txt", "clean_v12_all1000.txt",
            "strat30_v7_out.txt", "strat30_v8_out.txt", "strat30_v9_out.txt",
            "strat30_v11_out.txt", "test_bilin_v11_out.txt", "test_v12_out.txt",
            "clean9_v7_out.txt", "test6_v10_out.txt",
            "clean_v12_pass2_near.txt", "clean_v12_pass2_gap.txt",
        ]
        rfiles = [os.path.join(BASE, fn) for fn in cands if os.path.exists(os.path.join(BASE, fn))]

    best = {} # pid -> (len, lines)
    for rf in rfiles:
        cur_id = None; cur_lines = []
        def flush():
            if not cur_id or cur_id not in P or not cur_lines: return
            if cur_id in best and len(cur_lines) >= best[cur_id][0]: return
            if replay_valid(*P[cur_id], cur_lines):
                best[cur_id] = (len(cur_lines), list(cur_lines))
        with open(rf, encoding="utf-8", errors="ignore") as f:
            for ln in f:
                ln = ln.strip()
                if not ln: continue
                if ln.startswith("R "):
                    flush()
                    cur_id = ln.split()[1]; cur_lines = []
                elif cur_id and ln[0] in "+-*/":
                    parts = ln.split()
                    if len(parts) == 4:
                        try: cur_lines.append((parts[0], int(parts[1]), int(parts[2]), int(parts[3])))
                        except ValueError: pass
        flush()

    # Write consolidated clean-room warm-start file!
    warm_out = os.path.join(BASE, "clean_best_warm.txt")
    with open(warm_out, "w", encoding="utf-8") as fw:
        for pid in sorted(best.keys()):
            blen, lines = best[pid]
            fw.write(f"R {pid} {ref.get(pid, 0)} {blen}\n")
            for op, a, b, d in lines:
                fw.write(f"{op} {a} {b} {d}\n")

    # Queue 2A: Near-ref puzzles (diff in 0..+5, ref >= 25, sorted by diff ascending then ref ascending)
    near_q = []
    for pid, (blen, _) in best.items():
        rl = ref.get(pid, 0)
        diff = blen - rl
        if 0 <= diff <= 5 and rl >= 22:
            near_q.append((diff, rl, pid))
    near_q.sort()
    near_ids = [pid for _, _, pid in near_q[:120]]
    with open(os.path.join(BASE, "ids_pass2_near_ref.txt"), "w") as f:
        for pid in near_ids: f.write(pid + "\n")

    # Queue 2B: Top 200 highest absolute excess (clean - ref), sorted descending!
    gap_q = []
    for pid, (blen, _) in best.items():
        rl = ref.get(pid, 0)
        diff = blen - rl
        if diff >= 6:
            gap_q.append((-diff, pid))
    gap_q.sort()
    gap_ids = [pid for _, pid in gap_q[:200]]
    with open(os.path.join(BASE, "ids_pass2_high_gap.txt"), "w") as f:
        for pid in gap_ids: f.write(pid + "\n")

    tot_c = sum(v[0] for v in best.values())
    tot_r = sum(ref[pid] for pid in best)
    beats = sum(1 for pid, (blen, _) in best.items() if blen < ref[pid])
    ties  = sum(1 for pid, (blen, _) in best.items() if blen == ref[pid])
    print(f"Consolidated {len(best)}/1000 clean-room programs -> clean_best_warm.txt")
    print(f"  Covered: {tot_c} vs ref {tot_r} (diff={tot_c-tot_r:+d}, ratio={tot_c/tot_r:.4f}, proj1000={123788*tot_c/tot_r:.0f})")
    print(f"  Strict beats (<ref): {beats} | Exact ties (==ref): {ties}")
    print(f"  Queue 2A (near-ref 0..+5): {len(near_ids)} puzzles -> ids_pass2_near_ref.txt")
    print(f"  Queue 2B (top excess)    : {len(gap_ids)} puzzles (top excess={-gap_q[0][0] if gap_q else 0}, #200={-gap_q[min(199,len(gap_q)-1)][0] if gap_q else 0}) -> ids_pass2_high_gap.txt")

if __name__ == "__main__":
    main()
