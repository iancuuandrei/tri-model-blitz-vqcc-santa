import csv, json, os

w2 = r'D:\tri-model-blitz\03-santa-2026-elf-calc\sota_strike\santa_neon_cleanroom_grandmaster\wave2'
puzp = r'D:\tri-model-blitz\03-santa-2026-elf-calc\data\official\puzzles.csv'
seedp = os.path.join(w2, 'submission_grandmaster_wave2.csv')
refp = r'D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\zikuanqi-santa\submission.csv'

puz = {}
with open(puzp, newline='') as f:
    for r in csv.DictReader(f):
        puz[r['id']] = (json.loads(r['starting_values']), set(json.loads(r['targets'])), int(r['value_limit']), int(r['registers']))

seed = {r['id']: json.loads(r['program']) for r in csv.DictReader(open(seedp, newline=''))}
ref = {r['id']: len(json.loads(r['program'])) for r in csv.DictReader(open(refp, newline=''))}

remat = []
hp_all = []
med_all = []
for pid in sorted(puz):
    st, tset, vl, nreg = puz[pid]
    pr = seed[pid]; L = len(pr); gap = L - ref[pid]
    regs = {i: v for i, v in enumerate(st)}; seen = set(st); dups = 0
    for op, s1, s2, d in pr:
        a, b = regs[s1], regs[s2]
        v = a+b if op=='+' else a-b if op=='-' else a*b if op=='*' else a//b
        if v in seen: dups += 1
        seen.add(v); regs[d] = v
    n = len(pr)
    live_after = [set() for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        op, s1, s2, d = pr[i]
        cur = set(live_after[i + 1]); cur.discard(d); cur.add(s1); cur.add(s2); live_after[i] = cur
    pk = max((len(live_after[i + 1] | {pr[i][1], pr[i][2], pr[i][3]}) for i in range(n)), default=len(st))
    if dups > 0: remat.append((dups, gap, pid, L, pk))
    if pk >= nreg - 2 and L >= 190 and gap >= 10:
        hp_all.append((gap, L, pid, dups, pk))
    elif 95 <= L <= 215 and gap >= 8:
        med_all.append((gap, L, pid, dups, pk))

remat.sort(reverse=True); hp_all.sort(reverse=True); med_all.sort(reverse=True)
print(f'Remaining remat={len(remat)} (dups={sum(x[0] for x in remat)}), HP(pk>=46,L>=190,gap>=10)={len(hp_all)}, MED(95..215,gap>=8)={len(med_all)}')
for x in remat: print(f'  REMAT {x[2]}: L={x[3]} dups={x[0]} gap={x[1]} pk={x[4]}')

# Batch 1: all remat + top 36 HP (especially 200..275 op sweet spot where OrderTriWalk v4.2 runs 180K+ steps!)
b1 = []; seen1 = set()
for x in remat:
    if x[2] not in seen1: seen1.add(x[2]); b1.append(x[2])
# Prioritize 200..280 op pk=48 high-gap puzzles (highest win-rate sweet spot!) + top 60-bit monsters
hp_sweet = sorted(hp_all, key=lambda x: (-(x[0]) + (0 if x[1] <= 275 else 6)))
for x in hp_sweet:
    if len(b1) >= 42: break
    if x[2] not in seen1: seen1.add(x[2]); b1.append(x[2])

b2 = [x[2] for x in hp_sweet if x[2] not in seen1][:60]
b3 = [x[2] for x in med_all[:60]]

def wlist(name, lst):
    with open(os.path.join(w2, name), 'w') as f:
        for pid in lst: f.write(pid + '\n')

wlist('ids_hp_b1.txt', b1)
wlist('ids_hp_b2.txt', b2)
wlist('ids_med_b1.txt', b3)
print(f'Wrote ids_hp_b1.txt ({len(b1)}), ids_hp_b2.txt ({len(b2)}), ids_med_b1.txt ({len(b3)})')
