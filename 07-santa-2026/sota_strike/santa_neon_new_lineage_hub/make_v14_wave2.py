import csv, json, os

BASE = r"D:\tri-model-blitz\03-santa-2026-elf-calc\sota_strike\santa_neon_new_lineage_hub"
REF_ORACLE = r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\zikuanqi-santa\submission.csv"
CUR_CSV = os.path.join(BASE, "submission_clean_new_lineage.csv")
DONE_V14 = os.path.join(BASE, "clean_v14_highroi.txt")

ref_len = {r["id"]: len(json.loads(r["program"])) for r in csv.DictReader(open(REF_ORACLE, encoding="utf-8"))}
cur_len = {r["id"]: len(json.loads(r["program"])) for r in csv.DictReader(open(CUR_CSV, encoding="utf-8"))}

done_v14 = set()
if os.path.exists(DONE_V14):
    for ln in open(DONE_V14):
        if ln.startswith("R "): done_v14.add(ln.split()[1])

# Wave 2A: Largest exact-tie puzzles (cur == ref, ref >= 55) — 1 single -1 op = STRICT BEAT < 123,788!
ties_big = sorted([(-ref_len[pid], pid) for pid in cur_len if cur_len[pid] == ref_len[pid] and ref_len[pid] >= 55])
tie_ids = [pid for _, pid in ties_big[:55]]

# Wave 2B: ALL untouched puzzles with excess >= 4 (not yet run in clean_v14_highroi.txt!), sorted by excess descending
untouched = sorted([(-(cur_len[pid] - ref_len[pid]), -cur_len[pid], pid)
                    for pid in cur_len if pid not in done_v14 and cur_len[pid] - ref_len[pid] >= 4])
untouched_ids = [pid for _, _, pid in untouched[:220]]

with open(os.path.join(BASE, "ids_v14_beat123k_ties.txt"), "w") as f:
    for pid in tie_ids: f.write(pid + "\n")
with open(os.path.join(BASE, "ids_v14_untouched_mid.txt"), "w") as f:
    for pid in untouched_ids: f.write(pid + "\n")

print(f"Wave 2A (Exact-Tie >=55 ops, hunting STRICT BEATS < 123,788): {len(tie_ids)} puzzles (top ref={-ties_big[0][0] if ties_big else 0}, #55={-ties_big[min(54,len(ties_big)-1)][0] if ties_big else 0})")
print(f"  Sample top 10 ties: {[(pid, ref_len[pid]) for _, pid in ties_big[:10]]}")
print(f"Wave 2B (Untouched excess >=4 puzzles for V14): {len(untouched_ids)} puzzles (excess range: {-untouched[0][0] if untouched else 0}..{-untouched[min(219,len(untouched)-1)][0] if untouched else 0})")
print(f"  Sample top 10 untouched: {[(pid, cur_len[pid], ref_len[pid], cur_len[pid]-ref_len[pid]) for _, _, pid in untouched[:10]]}")
