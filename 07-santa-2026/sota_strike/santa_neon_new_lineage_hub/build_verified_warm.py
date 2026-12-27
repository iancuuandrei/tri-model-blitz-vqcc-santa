import csv, json, math, os, subprocess

BASE = r"D:\tri-model-blitz\03-santa-2026-elf-calc\sota_strike\santa_neon_new_lineage_hub"
PUZ_PATH = r"D:\tri-model-blitz\03-santa-2026-elf-calc\data\official\puzzles.csv"
REF_ORACLE = r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\zikuanqi-santa\submission.csv"
ELF_EXE = r"D:\tri-model-blitz\03-santa-2026-elf-calc\target\release\elf-calc.exe"

VERIFIED_CLEANROOM_CSVS = [
    ("corrob_136915",   r"D:\tri-model-blitz\00-alphaevolve-arena\corroborated_final\santa_cleanroom_corroborated.csv"),
    ("opus55_138225",   r"D:\tri-model-blitz\03-santa-2026-elf-calc\sota_strike\santa_opus55_cleanroom_construct\submission_cleanroom_opus55.csv"),
    ("forensic_138477", r"D:\tri-model-blitz\03-santa-2026-elf-calc\sota_strike\santa_neon_forensic_pt_lll\submission_forensic_pt.csv"),
    ("steiner_138825",  r"D:\tri-model-blitz\03-santa-2026-elf-calc\sota_strike\santa_neon_egraph_steiner\submission_egraph_steiner.csv"),
    ("astra_138930",    r"D:\tri-model-blitz\03-santa-2026-elf-calc\sota_strike\santa_astra_cleanroom_grandmaster\submission_cleanroom_astra.csv"),
]

P = {}
with open(PUZ_PATH, encoding="utf-8") as f:
    for r in csv.DictReader(f):
        P[r["id"]] = (json.loads(r["starting_values"]), json.loads(r["targets"]), int(r["value_limit"]), int(r["registers"]))

ref_prog_str = {}
ref_len = {}
with open(REF_ORACLE, encoding="utf-8") as f:
    for r in csv.DictReader(f):
        ref_prog_str[r["id"]] = r["program"].strip()
        ref_len[r["id"]] = len(json.loads(r["program"]))

def replay_valid(starts, targets, limit, regs, lines):
    R = [0] * regs; dfn = [False] * regs
    for i, v in enumerate(starts):
        if i < regs: R[i] = v; dfn[i] = True
    need = set(targets) - set(starts)
    for op, a, b, d in lines:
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

best = {} # pid -> (len, lines, src)

# 1. Load the 4 elf-calc-verified clean-room CSVs (checking 0 public matches!)
for name, path in VERIFIED_CLEANROOM_CSVS:
    pub_m = 0; bad = 0; cnt = 0
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            pid = r["id"]
            if r["program"].strip() == ref_prog_str[pid]:
                pub_m += 1; continue
            prog = json.loads(r["program"])
            lines = [(ins[0], int(ins[1]), int(ins[2]), int(ins[3])) for ins in prog]
            if not replay_valid(*P[pid], lines):
                bad += 1; continue
            cnt += 1
            if pid not in best or len(lines) < best[pid][0]:
                best[pid] = (len(lines), lines, name)
    print(f"  Loaded {name:16s}: valid={cnt}, bad={bad}, pub_matches={pub_m}")

team_only_tot = sum(v[0] for v in best.values())
print(f"4-Way Verified Clean-Room Team Merge: n={len(best)}, total={team_only_tot}")

# 2. Load ALL our own clean-room R-files!
own_files = [
    "clean_v14_wave2a_ties.txt", "clean_v14_wave2b_mid.txt",
    "clean_v14_wall31.txt", "clean_v14_highroi.txt",
    "clean_v13_wave1_136873.txt", "clean_v13_wave2_136873.txt", "clean_v13_highroi_136341.txt",
    "clean_v12_all1000.txt", "clean_all1000_pass1.txt", "clean_v13_wave1_sniper.txt",
    "strat30_v7_out.txt", "strat30_v8_out.txt", "strat30_v9_out.txt",
    "strat30_v11_out.txt", "test_bilin_v11_out.txt", "test_v12_out.txt",
    "clean9_v7_out.txt", "test6_v10_out.txt",
]
own_wins = 0; own_saved = 0; own_win_list = []
for fn in own_files:
    fp = os.path.join(BASE, fn)
    if not os.path.exists(fp): continue
    cid = None; clines = []
    def fl():
        global own_wins, own_saved
        if not cid or cid not in P or not clines: return
        if cid in best and len(clines) >= best[cid][0]: return
        if replay_valid(*P[cid], clines):
            prog_json = json.dumps([[op, a, b, d] for op, a, b, d in clines], separators=(",", ":"))
            if prog_json == ref_prog_str[cid]: return
            old_l = best[cid][0] if cid in best else 99999
            old_s = best[cid][2] if cid in best else "none"
            if old_s != "own_v12":
                own_wins += 1
                own_saved += (old_l - len(clines))
            else:
                own_saved += (old_l - len(clines))
            best[cid] = (len(clines), list(clines), "own_v12")
    with open(fp, encoding="utf-8", errors="ignore") as f:
        for ln in f:
            ln = ln.strip()
            if ln.startswith("R "):
                fl(); cid = ln.split()[1]; clines = []
            elif cid and ln and ln[0] in "+-*/":
                sp = ln.split()
                if len(sp) == 4:
                    try: clines.append((sp[0], int(sp[1]), int(sp[2]), int(sp[3])))
                    except ValueError: pass
    fl()

merged_tot = sum(v[0] for v in best.values())
src_cnt = {}
for pid, (l, _, s) in best.items(): src_cnt[s] = src_cnt.get(s, 0) + 1
print(f"After adding OUR OWN solo V11/V12 wins: total={merged_tot} (our solo saved -{own_saved} ops on {own_wins} puzzles!)")
print(f"  Source breakdown: {src_cnt}")

# Write clean_verified_warm.txt (R-format) AND checkpoint CSV verified by elf-calc.exe!
warm_path = os.path.join(BASE, "clean_verified_warm.txt")
with open(warm_path, "w", encoding="utf-8") as fw:
    for pid in sorted(best.keys()):
        blen, lines, _ = best[pid]
        fw.write(f"R {pid} {ref_len[pid]} {blen}\n")
        for op, a, b, d in lines:
            fw.write(f"{op} {a} {b} {d}\n")

ckpt_csv = os.path.join(BASE, "submission_clean_new_lineage.csv")
with open(ckpt_csv, "w", newline="", encoding="utf-8") as fc:
    w = csv.writer(fc)
    w.writerow(["id", "program"])
    for pid in sorted(P.keys()):
        _, lines, _ = best[pid]
        w.writerow([pid, json.dumps([[op, a, b, d] for op, a, b, d in lines], separators=(",", ":"))])

# Run elf-calc.exe verify on checkpoint CSV!
out = subprocess.check_output([ELF_EXE, "verify", "--input", PUZ_PATH, "--submission", ckpt_csv], text=True)
print("ELF-CALC VERIFY CHECKPOINT:\n" + out.strip())

# Rebuild Strike Wave 1 (Sniper + LCM-Hub) and Strike Wave 2 (Top 350 Gap) and Strike Wave 3 (Rest)!
lcm_hub_ids = []
for pid, (starts, targets, L, regs) in P.items():
    ts = sorted(set(targets) - set(starts))
    best_cl = 0
    for i in range(len(ts)):
        cur_lcm = ts[i]; cnt = 1
        for j in range(len(ts)):
            if j == i: continue
            nl = math.lcm(cur_lcm, ts[j])
            if nl <= L: cur_lcm = nl; cnt += 1
        if cnt > best_cl: best_cl = cnt
    if best_cl >= 3 and best[pid][0] > ref_len[pid]:
        lcm_hub_ids.append((best_cl, best[pid][0] - ref_len[pid], pid))
lcm_hub_ids.sort(reverse=True)

seen = set(); sniper_set = []
cands_12 = sorted([(best[pid][0] - ref_len[pid], -ref_len[pid], pid) for pid in P if 1 <= best[pid][0] - ref_len[pid] <= 2 and ref_len[pid] >= 25])
for _, _, pid in cands_12:
    if pid not in seen: seen.add(pid); sniper_set.append(pid)
for cl, diff, pid in lcm_hub_ids:
    if (cl >= 4 or diff <= 10) and pid not in seen and len(sniper_set) < 140:
        seen.add(pid); sniper_set.append(pid)
cands_3 = sorted([(-ref_len[pid], pid) for pid in P if pid not in seen and best[pid][0] - ref_len[pid] == 3 and ref_len[pid] >= 50])
for _, pid in cands_3:
    if len(sniper_set) >= 140: break
    seen.add(pid); sniper_set.append(pid)

rem_gap = sorted([(-(best[pid][0] - ref_len[pid]), -best[pid][0], pid) for pid in P if pid not in seen and best[pid][0] > ref_len[pid]])
wave2_ids = [pid for _, _, pid in rem_gap[:350]]
wave3_ids = [pid for _, _, pid in rem_gap[350:]]

with open(os.path.join(BASE, "ids_sniper_beat123k.txt"), "w") as f:
    for pid in sniper_set: f.write(pid + "\n")
with open(os.path.join(BASE, "ids_crush_wave2.txt"), "w") as f:
    for pid in wave2_ids: f.write(pid + "\n")
with open(os.path.join(BASE, "ids_crush_wave3.txt"), "w") as f:
    for pid in wave3_ids: f.write(pid + "\n")

# Print exact headroom distribution of current verified clean-room floor!
hist = [0]*8
for pid in P:
    d = best[pid][0] - ref_len[pid]
    if d < 0: hist[0] += 1
    elif d == 0: hist[1] += 1
    elif d <= 2: hist[2] += 1
    elif d <= 5: hist[3] += 1
    elif d <= 10: hist[4] += 1
    elif d <= 20: hist[5] += 1
    elif d <= 35: hist[6] += 1
    else: hist[7] += 1
print(f"Headroom dist vs 123,788: <0:{hist[0]} ==0:{hist[1]} 1..2:{hist[2]} 3..5:{hist[3]} 6..10:{hist[4]} 11..20:{hist[5]} 21..35:{hist[6]} >35:{hist[7]}")
# High-ROI Strike Queue:
# Tier 1: All >= 4-target LCM hub puzzles + all >= 3-target LCM hub puzzles with diff >= 4
# Tier 2: Top 320 highest excess (best - ref) puzzles (preferring high excess where crossover + V13 fresh lineages + L2-Bloom save 2-15 ops each!)
hi_seen = set(); hi_ids = []
for cl, diff, pid in lcm_hub_ids:
    if (cl >= 4 or diff >= 5) and pid not in hi_seen and len(hi_ids) < 60:
        hi_seen.add(pid); hi_ids.append(pid)
all_gap = sorted([(-(best[pid][0] - ref_len[pid]), -best[pid][0], pid) for pid in P if pid not in hi_seen and best[pid][0] - ref_len[pid] >= 4])
for _, _, pid in all_gap[:320]:
    hi_seen.add(pid); hi_ids.append(pid)
with open(os.path.join(BASE, "ids_v13_highroi.txt"), "w") as f:
    for pid in hi_ids: f.write(pid + "\n")
top15 = [(pid, best[pid][0], ref_len[pid], best[pid][0]-ref_len[pid]) for _, _, pid in all_gap[:15]]
print(f"High-ROI queue: {len(hi_ids)} puzzles -> ids_v13_highroi.txt | Top 15 excess: {top15[:10]}")
ties = sum(1 for pid in P if best[pid][0] == ref_len[pid])
beats = sum(1 for pid in P if best[pid][0] < ref_len[pid])
print(f"Starting Verified Clean-Room Floor: {merged_tot} | Ties vs 123,788: {ties} | Beats vs 123,788: {beats}")
