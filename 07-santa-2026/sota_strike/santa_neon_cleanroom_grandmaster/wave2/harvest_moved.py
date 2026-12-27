import csv, json, os

w = r'D:\tri-model-blitz\03-santa-2026-elf-calc\sota_strike\santa_neon_cleanroom_grandmaster\wave2'
puz = {r['id']: (json.loads(r['starting_values']), set(json.loads(r['targets'])), int(r['value_limit']), int(r['registers']))
       for r in csv.DictReader(open(r'D:\tri-model-blitz\03-santa-2026-elf-calc\data\official\puzzles.csv'))}
a = {r['id']: json.loads(r['program']) for r in csv.DictReader(open(w + r'\seed_134470.csv'))}
b = {r['id']: json.loads(r['program']) for r in csv.DictReader(open(w + r'\submission_grandmaster_wave2.csv'))}
ref = {r['id']: len(json.loads(r['program'])) for r in csv.DictReader(open(r'D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\zikuanqi-santa\submission.csv'))}

def analyze(pid, pr):
    st, tset, vl, nreg = puz[pid]
    R = {i: v for i, v in enumerate(st)}; seen = set(st); dups = 0; vals = []
    ops = {'+':0, '-':0, '*':0, '/':0}
    for op, i, j, k in pr:
        x, y = R[i], R[j]; ops[op] += 1
        v = x+y if op=='+' else x-y if op=='-' else x*y if op=='*' else x//y
        if v in seen: dups += 1
        else: seen.add(v); vals.append(v)
        R[k] = v
    bits = [0]*6
    for v in vals: bits[min(5, v.bit_length()//10)] += 1
    return len(pr), dups, ops, bits, set(vals)

remats = []
moved_hp = []
moved_med = []
for pid in sorted(puz):
    L, dups, ops, bits, vb = analyze(pid, b[pid])
    if dups > 0: remats.append((dups, L - ref[pid], pid, L))
    if L < len(a[pid]):
        d = len(a[pid]) - L
        if L >= 160 and L - ref[pid] >= 4:
            moved_hp.append((d, L - ref[pid], pid, L))
        elif L >= 70 and L - ref[pid] >= 3:
            moved_med.append((d, L - ref[pid], pid, L))

remats.sort(reverse=True); moved_hp.sort(reverse=True); moved_med.sort(reverse=True)
print(f'REMATS IN 134165 ({len(remats)}, total dups={sum(x[0] for x in remats)}):')
for x in remats: print(f'  {x[2]}: len={x[3]} dups={x[0]} gap={x[1]}')

for pid in ['scored_1000', 'scored_0840', 'scored_0374', 'scored_0573']:
    sa = analyze(pid, a[pid]); sb = analyze(pid, b[pid])
    print(f'{pid}: {sa[0]}->{sb[0]} | OLD ops={sa[2]} bits={sa[3]} | NEW ops={sb[2]} bits={sb[3]}')

with open(os.path.join(w, 'ids_moved_hp.txt'), 'w') as f:
    for x in moved_hp[:45]: f.write(x[2] + '\n')
with open(os.path.join(w, 'ids_remat_now.txt'), 'w') as f:
    for x in remats: f.write(x[2] + '\n')
with open(os.path.join(w, 'ids_moved_med.txt'), 'w') as f:
    for x in moved_med[:60]: f.write(x[2] + '\n')
print(f'Wrote ids_moved_hp.txt ({min(45,len(moved_hp))}), ids_remat_now.txt ({len(remats)}), ids_moved_med.txt ({min(60,len(moved_med))})')
