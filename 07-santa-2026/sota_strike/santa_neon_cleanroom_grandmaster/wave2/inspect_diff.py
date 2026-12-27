import csv, json

puz = {r['id']: (json.loads(r['starting_values']), set(json.loads(r['targets'])), int(r['value_limit']), int(r['registers']))
       for r in csv.DictReader(open(r'D:\tri-model-blitz\03-santa-2026-elf-calc\data\official\puzzles.csv'))}
a = {r['id']: json.loads(r['program']) for r in csv.DictReader(open(r'D:\tri-model-blitz\03-santa-2026-elf-calc\sota_strike\santa_neon_cleanroom_grandmaster\wave2\seed_134707.csv'))}
b = {r['id']: json.loads(r['program']) for r in csv.DictReader(open(r'D:\tri-model-blitz\00-alphaevolve-arena\corroborated_final\santa_cleanroom_corroborated.csv'))}

def dump(pid, label, prog, lim=30):
    st, tset, vl, nreg = puz[pid]
    regs = {i: v for i, v in enumerate(st)}
    print(f'--- {pid} {label} (len={len(prog)}, starts={st}) ---')
    for idx, (op, i, j, k) in enumerate(prog[:lim]):
        x, y = regs[i], regs[j]
        v = x+y if op=='+' else x-y if op=='-' else x*y if op=='*' else x//y
        regs[k] = v
        tag = ' [T]' if v in tset else ''
        print(f'  {idx:3d}: {v:18d} = {x} {op} {y} ({v.bit_length()}b){tag}')

dump('scored_0893', 'OLD_121', a['scored_0893'], 35)
dump('scored_0893', 'NEW_111', b['scored_0893'], 35)
dump('scored_0744', 'OLD_305', b['scored_0744'], 40)
