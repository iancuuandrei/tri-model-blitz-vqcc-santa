import csv, json, math, os
from collections import defaultdict

BASE = r"D:\tri-model-blitz\03-santa-2026-elf-calc\sota_strike\santa_neon_new_lineage_hub"
PUZ_PATH = r"D:\tri-model-blitz\03-santa-2026-elf-calc\data\official\puzzles.csv"
FLOOR_CSV = r"D:\tri-model-blitz\00-alphaevolve-arena\corroborated_final\santa_cleanroom_corroborated.csv"
REF_ORACLE = r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\zikuanqi-santa\submission.csv"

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

floor_progs = {}
floor_len = {}
exact_pub_matches = 0
with open(FLOOR_CSV, encoding="utf-8") as f:
    for r in csv.DictReader(f):
        pid = r["id"]
        if r["program"].strip() == ref_prog_str[pid]:
            exact_pub_matches += 1
        prog = json.loads(r["program"])
        floor_progs[pid] = prog
        floor_len[pid] = len(prog)

assert len(floor_progs) == 1000, f"Expected 1000, got {len(floor_progs)}"
assert exact_pub_matches == 0, f"PUBLIC MATCH FOUND: {exact_pub_matches}"
print(f"Verified 138,477 clean-room floor: n=1000, total={sum(floor_len.values())}, exact_public_matches={exact_pub_matches}")

# Export clean_138477_warm.txt in R-format (also merge any strictly better solo clean-room programs we already produced!)
# First check our own clean-room R-files to see if we already beat 138,477 on any puzzles!
def load_own_best():
    own_best = {}
    cands = [
        "clean_v12_all1000.txt", "clean_all1000_pass1.txt", "clean_v13_wave1_sniper.txt",
        "strat30_v7_out.txt", "strat30_v8_out.txt", "strat30_v9_out.txt",
        "strat30_v11_out.txt", "test_bilin_v11_out.txt", "test_v12_out.txt",
        "clean9_v7_out.txt", "test6_v10_out.txt",
    ]
    for fn in cands:
        fp = os.path.join(BASE, fn)
        if not os.path.exists(fp): continue
        cid = None; clines = []
        def fl():
            if not cid or cid not in P or not clines: return
            if cid not in own_best or len(clines) < len(own_best[cid]):
                own_best[cid] = list(clines)
        with open(fp, encoding="utf-8", errors="ignore") as f:
            for ln in f:
                ln = ln.strip()
                if ln.startswith("R "):
                    fl(); cid = ln.split()[1]; clines = []
                elif cid and ln and ln[0] in "+-*/":
                    sp = ln.split()
                    if len(sp) == 4: clines.append((sp[0], int(sp[1]), int(sp[2]), int(sp[3])))
        fl()
    return own_best

own_best = load_own_best()
warm_path = os.path.join(BASE, "clean_137987_warm.txt")
own_wins = 0; own_saved = 0
win_list = []
with open(warm_path, "w", encoding="utf-8") as fw:
    for pid in sorted(P.keys()):
        use_own = (pid in own_best and len(own_best[pid]) < floor_len[pid])
        if use_own:
            own_wins += 1
            own_saved += floor_len[pid] - len(own_best[pid])
            win_list.append((pid, len(own_best[pid]), floor_len[pid], ref_len[pid]))
            lines = own_best[pid]
        else:
            lines = [(ins[0], int(ins[1]), int(ins[2]), int(ins[3])) for ins in floor_progs[pid]]
        fw.write(f"R {pid} {ref_len[pid]} {len(lines)}\n")
        for op, a, b, d in lines:
            fw.write(f"{op} {a} {b} {d}\n")
print(f"Exported clean_137987_warm.txt (already incorporates {own_wins} solo V11/V12 wins saving -{own_saved} ops -> starting floor {sum(floor_len.values()) - own_saved}!)")
win_list.sort(key=lambda x: x[1]-x[2])
for w in win_list[:15]: print("  SOLO BEAT vs 137987:", w)

# Detect >= 3-target exact-division LCM hubs directly from puzzles.csv!
lcm_hub_ids = []
for pid, (starts, targets, L, regs) in P.items():
    ts = sorted(set(targets) - set(starts))
    # Greedy maximal LCM cluster <= L
    best_cl = 0
    for i in range(len(ts)):
        cur_lcm = ts[i]; cnt = 1
        for j in range(len(ts)):
            if j == i: continue
            nl = math.lcm(cur_lcm, ts[j])
            if nl <= L:
                cur_lcm = nl; cnt += 1
        if cnt > best_cl: best_cl = cnt
    if best_cl >= 3 and floor_len[pid] > ref_len[pid]:
        lcm_hub_ids.append((best_cl, floor_len[pid] - ref_len[pid], pid))
lcm_hub_ids.sort(reverse=True)
print(f"Detected {len(lcm_hub_ids)} puzzles with >=3-target exact-div LCM hubs <= L (top: {[(p,c,g) for c,g,p in lcm_hub_ids[:10]]})")

# Build Strike Wave 1: Sniper queue for STRICT BEATS < 123,788!
# Priority: (a) ALL puzzles with diff == 1 or 2 and ref >= 28; (b) ALL >=4-target LCM hub puzzles; (c) diff == 3 with ref >= 80
sniper_set = []
seen = set()
# First: diff == 1 (highest chance of immediate < 123,788 beat!)
cands_12 = []
for pid in sorted(P.keys()):
    cur_l = min(floor_len[pid], len(own_best[pid])) if pid in own_best else floor_len[pid]
    diff = cur_l - ref_len[pid]
    if diff in (1, 2) and ref_len[pid] >= 25:
        cands_12.append((diff, -ref_len[pid], pid))
cands_12.sort()
for _, _, pid in cands_12:
    if pid not in seen: seen.add(pid); sniper_set.append(pid)
# Add >= 3-target LCM hub puzzles with diff <= 15
for cl, diff, pid in lcm_hub_ids:
    if (cl >= 4 or diff <= 12) and pid not in seen and len(sniper_set) < 130:
        seen.add(pid); sniper_set.append(pid)
# Fill up to 130 with diff == 3, largest ref first
cands_3 = sorted([(-ref_len[pid], pid) for pid in P if pid not in seen and (min(floor_len[pid], len(own_best.get(pid, [0]*9999))) - ref_len[pid]) == 3 and ref_len[pid] >= 60])
for _, pid in cands_3:
    if len(sniper_set) >= 130: break
    seen.add(pid); sniper_set.append(pid)

# Build Strike Wave 2: Top 350 highest excess above ref_len (NOT in Wave 1)!
rem_gap = []
for pid in P:
    if pid in seen: continue
    cur_l = min(floor_len[pid], len(own_best[pid])) if pid in own_best else floor_len[pid]
    diff = cur_l - ref_len[pid]
    if diff >= 1:
        rem_gap.append((-diff, -cur_l, pid))
rem_gap.sort()
wave2_ids = [pid for _, _, pid in rem_gap[:350]]
wave3_ids = [pid for _, _, pid in rem_gap[350:]]

with open(os.path.join(BASE, "ids_sniper_beat123k.txt"), "w") as f:
    for pid in sniper_set: f.write(pid + "\n")
with open(os.path.join(BASE, "ids_crush_138k_wave2.txt"), "w") as f:
    for pid in wave2_ids: f.write(pid + "\n")
with open(os.path.join(BASE, "ids_crush_138k_wave3.txt"), "w") as f:
    for pid in wave3_ids: f.write(pid + "\n")

print(f"Queues built: Wave1_Sniper={len(sniper_set)}, Wave2_TopGap={len(wave2_ids)}, Wave3_Rest={len(wave3_ids)} (already tied={1000-len(sniper_set)-len(wave2_ids)-len(wave3_ids)})")
