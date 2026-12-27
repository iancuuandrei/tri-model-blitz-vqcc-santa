import csv, json, math

off = {}
with open(r'D:\tri-model-blitz\03-santa-2026-elf-calc\data\official\puzzles.csv', 'r', encoding='utf-8') as f:
    for r in csv.DictReader(f):
        off[r['id']] = (json.loads(r['starting_values']), json.loads(r['targets']), int(r['value_limit']))

p2 = {}
with open(r'D:\tri-model-blitz\03-santa-2026-elf-calc\competitors\neon_gen2_mitm_lll\submission_official_1000_p2_170626.csv', 'r', encoding='utf-8') as f:
    for r in csv.DictReader(f):
        p2[r['id']] = json.loads(r['program'])

def trace_prog(pid):
    ss, ts, lim = off[pid]
    prog = p2[pid]
    regs = [0]*48
    for i, v in enumerate(ss):
        regs[i] = v
    tset = set(ts)
    hit_step = {}
    for v in ss:
        if v in tset: hit_step[v] = 0
    print(f'\n=== TRACE {pid}: starts={ss}, n_t={len(ts)}, prog_len={len(prog)} ===')
    target_hits = []
    for pc, (op, a, b, c) in enumerate(prog):
        va, vb = regs[a], regs[b]
        if op == '+': v = va + vb
        elif op == '-': v = va - vb
        elif op == '*': v = va * vb
        else: v = va // vb
        regs[c] = v
        if v in tset and v not in hit_step:
            hit_step[v] = pc + 1
            target_hits.append((pc+1, ts.index(v), v))
    prev = 0
    for step, ti, v in target_hits:
        print(f'  pc={step:3d} (+{step-prev:2d} ops) -> T[{ti:2d}] = {v} ({v.bit_length()}b)')
        prev = step

for pid in ['scored_0001', 'scored_0002', 'scored_0006', 'scored_0007', 'scored_0010']:
    trace_prog(pid)
