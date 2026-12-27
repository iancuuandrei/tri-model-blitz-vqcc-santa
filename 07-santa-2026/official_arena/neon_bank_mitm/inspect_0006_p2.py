import csv, json, math

off = {r['id']: (json.loads(r['starting_values']), json.loads(r['targets'])) for r in csv.DictReader(open(r'D:\tri-model-blitz\03-santa-2026-elf-calc\data\official\puzzles.csv'))}
p2 = {r['id']: json.loads(r['program']) for r in csv.DictReader(open(r'D:\tri-model-blitz\03-santa-2026-elf-calc\competitors\neon_gen2_mitm_lll\submission_official_1000_p2_170626.csv'))}

# Check how p2 built T[25], T[28], T[29], T[30], T[31] in scored_0006!
ss, ts = off['scored_0006']
prog = p2['scored_0006']
regs = [0]*48
for i, v in enumerate(ss): regs[i] = v
tset = set(ts)
print('=== scored_0006 p2 FULL PROGRAM (153 ops) — showing hits and big values ===')
for pc, (op, a, b, c) in enumerate(prog):
    va, vb = regs[a], regs[b]
    v = va+vb if op=='+' else va-vb if op=='-' else va*vb if op=='*' else va//vb
    if v in tset or pc < 30 or pc >= 98:
        tag = f'  <== T[{ts.index(v)}]' if v in tset else ''
        print(f'  pc={pc+1:3d}: r{c:2d} = r{a:2d}({va}) {op} r{b:2d}({vb}) = {v}{tag}')
    regs[c] = v
