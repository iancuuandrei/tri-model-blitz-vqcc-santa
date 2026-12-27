import csv, json
w = r'D:\tri-model-blitz\03-santa-2026-elf-calc\sota_strike\santa_neon_cleanroom_grandmaster\wave2'
puz = {r['id']: (json.loads(r['starting_values']), set(json.loads(r['targets'])), int(r['value_limit']), int(r['registers']))
       for r in csv.DictReader(open(r'D:\tri-model-blitz\03-santa-2026-elf-calc\data\official\puzzles.csv'))}
a = {r['id']: json.loads(r['program']) for r in csv.DictReader(open(w + r'\seed_134470.csv'))}
b = {r['id']: json.loads(r['program']) for r in csv.DictReader(open(w + r'\submission_grandmaster_wave2.csv'))}
ref = {r['id']: len(json.loads(r['program'])) for r in csv.DictReader(open(r'D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\zikuanqi-santa\submission.csv'))}

def vals(pid, pr):
    st,_,_,_ = puz[pid]; R={i:v for i,v in enumerate(st)}; s=set()
    for op,i,j,k in pr:
        x,y=R[i],R[j]; v=x+y if op=='+' else x-y if op=='-' else x*y if op=='*' else x//y
        R[k]=v; s.add(v)
    return s

diffs = []
for k in a:
    if len(b[k]) < len(a[k]):
        va, vb = vals(k, a[k]), vals(k, b[k])
        jc = len(va & vb) / max(1, len(va | vb))
        diffs.append((len(a[k]) - len(b[k]), k, len(a[k]), len(b[k]), ref[k], jc, max(puz[k][1]).bit_length()))
diffs.sort(reverse=True)
print(f'134470 -> {sum(len(v) for v in b.values())} (delta={sum(len(v) for v in b.values())-sum(len(v) for v in a.values())}, changed={len(diffs)})')
for d, k, la, lb, rl, jc, mb in diffs[:30]:
    print(f'  {k}: {la} -> {lb} (-{d:2d}) ref={rl} gap={lb-rl:2d} jacc={jc:.2f} maxB={mb}')
by_len = [0,0,0,0]
for d, k, la, lb, rl, jc, mb in diffs:
    by_len[0 if lb<120 else 1 if lb<180 else 2 if lb<230 else 3] += d
print(f'Savings by len bucket (<120, 120-179, 180-229, 230+): {by_len}')
