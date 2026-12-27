import csv, json
puz = {r['id']: (json.loads(r['starting_values']), set(json.loads(r['targets'])), int(r['value_limit']), int(r['registers']))
       for r in csv.DictReader(open(r'D:\tri-model-blitz\03-santa-2026-elf-calc\data\official\puzzles.csv'))}
a = {r['id']: json.loads(r['program']) for r in csv.DictReader(open(r'D:\tri-model-blitz\03-santa-2026-elf-calc\sota_strike\santa_neon_cleanroom_grandmaster\wave2\seed_134707.csv'))}
b = {r['id']: json.loads(r['program']) for r in csv.DictReader(open(r'D:\tri-model-blitz\00-alphaevolve-arena\corroborated_final\santa_cleanroom_corroborated.csv'))}
ref = {r['id']: len(json.loads(r['program'])) for r in csv.DictReader(open(r'D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\zikuanqi-santa\submission.csv'))}

def vals(pid, prog):
    st, _, _, _ = puz[pid]; regs = {i: v for i, v in enumerate(st)}; s = set()
    for op, i, j, k in prog:
        x, y = regs[i], regs[j]
        v = x+y if op=='+' else x-y if op=='-' else x*y if op=='*' else x//y
        regs[k] = v; s.add(v)
    return s

diffs = []
for k in a:
    if len(b[k]) < len(a[k]):
        va, vb = vals(k, a[k]), vals(k, b[k])
        jacc = len(va & vb) / max(1, len(va | vb))
        diffs.append((len(a[k]) - len(b[k]), k, len(a[k]), len(b[k]), ref[k], jacc))
diffs.sort(reverse=True)
print(f'134707 -> {sum(len(v) for v in b.values())} (delta={sum(len(v) for v in b.values()) - sum(len(v) for v in a.values())}, changed={len(diffs)})')
for d, k, la, lb, rl, jc in diffs[:25]:
    print(f'  {k}: {la} -> {lb} (-{d}) ref={rl} gap={lb-rl} jacc={jc:.2f}')
by_len = [0,0,0,0]
for d, k, la, lb, rl, jc in diffs:
    by_len[0 if lb<100 else 1 if lb<160 else 2 if lb<220 else 3] += d
print(f'Savings by len bucket (<100, 100-159, 160-219, 220+): {by_len}')
