import csv, json

off = {r['id']: (json.loads(r['starting_values']), json.loads(r['targets'])) for r in csv.DictReader(open(r'D:\tri-model-blitz\03-santa-2026-elf-calc\data\official\puzzles.csv'))}
sf = {r['id']: json.loads(r['program']) for r in csv.DictReader(open(r'D:\tri-model-blitz\03-santa-2026-elf-calc\results\official\sub_official_superfusion_v2.csv'))}

for pid in ['scored_0002', 'scored_0001', 'scored_0010', 'scored_0006', 'scored_0007']:
    ss, ts = off[pid]
    prog = sf[pid]
    regs = [0]*48
    for i, v in enumerate(ss): regs[i] = v
    tset = set(ts)
    print(f'\n================ {pid}: starts={ss}, n_t={len(ts)}, sf2_len={len(prog)} ({len(prog)/len(ts):.2f}/tgt) ================')
    # Show first 25 ops AND last 25 ops AND per-target spacing!
    prev = 0
    hits = []
    for pc, (op, a, b, c) in enumerate(prog):
        va, vb = regs[a], regs[b]
        v = va+vb if op=='+' else va-vb if op=='-' else va*vb if op=='*' else va//vb
        tag = f'  <== T[{ts.index(v)}]' if v in tset else ''
        if pc < 25 or pc >= len(prog) - 25:
            print(f'  pc={pc+1:3d}: r{c:2d} = r{a:2d}({va}) {op} r{b:2d}({vb}) = {v}{tag}')
        if v in tset and v not in [x[2] for x in hits]:
            hits.append((pc+1, pc+1 - prev, v, ts.index(v)))
            prev = pc + 1
        regs[c] = v
    print('  Target op deltas:', [(ti, d) for _, d, _, ti in hits])
