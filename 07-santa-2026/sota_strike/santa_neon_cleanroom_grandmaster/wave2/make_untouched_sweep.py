import csv, json, os

w = r'D:\tri-model-blitz\03-santa-2026-elf-calc\sota_strike\santa_neon_cleanroom_grandmaster\wave2'
puzp = r'D:\tri-model-blitz\03-santa-2026-elf-calc\data\official\puzzles.csv'
seedp = os.path.join(w, 'submission_grandmaster_wave2.csv')
refp = r'D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\zikuanqi-santa\submission.csv'

puz = {}
with open(puzp, newline='') as f:
    for r in csv.DictReader(f):
        puz[r['id']] = (json.loads(r['starting_values']), set(json.loads(r['targets'])), int(r['value_limit']), int(r['registers']))

seed = {r['id']: json.loads(r['program']) for r in csv.DictReader(open(seedp, newline=''))}
ref = {r['id']: len(json.loads(r['program'])) for r in csv.DictReader(open(refp, newline=''))}

# Already swept by HC5 in task-949
already = set()
for fn in ['ids_moved_hp.txt']:
    fp = os.path.join(w, fn)
    if os.path.exists(fp):
        for line in open(fp):
            s = line.strip()
            if s: already.add(s)

hp_untouched = []
hp_all = []
med_untouched = []
for pid in sorted(puz):
    st, tset, vl, nreg = puz[pid]
    pr = seed[pid]; L = len(pr); gap = L - ref[pid]
    if gap <= 0: continue
    n = len(pr)
    live_after = [set() for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        op, s1, s2, d = pr[i]
        cur = set(live_after[i + 1]); cur.discard(d); cur.add(s1); cur.add(s2); live_after[i] = cur
    pk = max((len(live_after[i + 1] | {pr[i][1], pr[i][2], pr[i][3]}) for i in range(n)), default=len(st))
    # Prioritize 180..275 op HIGH-PEAK puzzles (fastest HC5 L1-ModDiv hit rate!) + top gap 60b puzzles
    prio = gap - (0 if 170 <= L <= 265 else 4)
    if pk >= nreg - 3:
        hp_all.append((prio, gap, L, pid, pk))
        if pid not in already:
            hp_untouched.append((prio, gap, L, pid, pk))
    elif gap >= 8:
        med_untouched.append((gap, L, pid, pk))

hp_untouched.sort(reverse=True); hp_all.sort(reverse=True); med_untouched.sort(reverse=True)
def wlist(name, lst):
    with open(os.path.join(w, name), 'w') as f:
        for pid in lst: f.write(pid + '\n')

wlist('ids_hc51_waveA.txt', [x[3] for x in hp_untouched[:90]])
wlist('ids_hc51_waveB.txt', [x[3] for x in hp_untouched[90:180]])
wlist('ids_hc51_medA.txt',  [x[2] for x in med_untouched[:90]])
print(f'Prepared Wave A ({min(90,len(hp_untouched))} untouched HP), Wave B ({max(0,min(90,len(hp_untouched)-90))} untouched HP), Med A ({min(90,len(med_untouched))} MED gap>=8)')
print('Top 10 Wave A:', [(x[3], f'L={x[2]}', f'gap={x[1]}', f'pk={x[4]}') for x in hp_untouched[:10]])
