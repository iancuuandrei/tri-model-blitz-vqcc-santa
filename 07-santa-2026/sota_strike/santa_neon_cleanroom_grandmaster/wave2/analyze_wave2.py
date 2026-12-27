import csv, json, os

w2 = r'D:\tri-model-blitz\03-santa-2026-elf-calc\sota_strike\santa_neon_cleanroom_grandmaster\wave2'
puzp = r'D:\tri-model-blitz\03-santa-2026-elf-calc\data\official\puzzles.csv'
seedp = os.path.join(w2, 'seed_wave2_init.csv')
w1p = r'D:\tri-model-blitz\03-santa-2026-elf-calc\sota_strike\santa_neon_cleanroom_grandmaster\submission_cleanroom_grandmaster.csv'
refp = r'D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\zikuanqi-santa\submission.csv'

puz = {}
with open(puzp, newline='') as f:
    for r in csv.DictReader(f):
        puz[r['id']] = (json.loads(r['starting_values']), set(json.loads(r['targets'])), int(r['value_limit']), int(r['registers']))

def load_lens(path):
    return {r['id']: json.loads(r['program']) for r in csv.DictReader(open(path, newline=''))}

seed = load_lens(seedp)
w1 = load_lens(w1p)
ref_len = {r['id']: len(json.loads(r['program'])) for r in csv.DictReader(open(refp, newline=''))}

def analyze_prog(pid, prog):
    st, tset, vl, nreg = puz[pid]
    regs = {i: v for i, v in enumerate(st)}
    seen = set(st)
    dups = 0
    used_regs = set(regs.keys())
    # compute peak live values using register occupancy
    # exact live count: count how many distinct registers are alive at each step? Better: count how many distinct register indices used and max live value-set
    val_seq = []
    for op, s1, s2, d in prog:
        a, b = regs[s1], regs[s2]
        if op == '+': v = a + b
        elif op == '-': v = a - b
        elif op == '*': v = a * b
        elif op == '/': v = a // b
        if v in seen: dups += 1
        seen.add(v)
        regs[d] = v
        used_regs.add(d)
        val_seq.append((s1, s2, d))
    # Compute exact live register count along execution
    last_use = {}
    # actually just track max live registers among currently defined regs that are read later
    n = len(prog)
    # backward liveness on reg indices
    live_after = [set() for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        op, s1, s2, d = prog[i]
        cur = set(live_after[i + 1])
        cur.discard(d)
        cur.add(s1)
        cur.add(s2)
        live_after[i] = cur
    pk = max((len(s) for s in live_after), default=len(st))
    # Also peak including dst written before dead inputs freed? Exact max registers simultaneously needed is max(len(live_after[i] | {d}))
    pk_reg = max(len(used_regs), pk)
    pk_live = 0
    for i in range(n):
        op, s1, s2, d = prog[i]
        pk_live = max(pk_live, len(live_after[i + 1] | {s1, s2, d}))
    return len(prog), dups, pk_live, len(used_regs), nreg

tot_seed = sum(len(v) for v in seed.values())
tot_w1 = sum(len(v) for v in w1.values())
tot_ref = sum(ref_len.values())
ties = sum(1 for pid in puz if len(seed[pid]) <= ref_len[pid])
beats = sum(1 for pid in puz if len(seed[pid]) < ref_len[pid])
print(f'SEED TOTAL={tot_seed} (vs W1={tot_w1}, delta={tot_seed - tot_w1}; vs REF={tot_ref}, gap={tot_seed - tot_ref}; ties/beats={ties}, strict_beats={beats})')

remat_list = []
moved_list = []
hp_list = []
lp_list = []
all_gap = []

for pid in sorted(puz):
    L, dups, pk_live, ureg, nreg = analyze_prog(pid, seed[pid])
    gap = L - ref_len[pid]
    all_gap.append((gap, pid, L, ref_len[pid], dups, pk_live, ureg, nreg))
    if dups > 0:
        remat_list.append((dups, gap, pid, L, ref_len[pid], pk_live))
    if L != len(w1[pid]):
        moved_list.append((len(w1[pid]) - L, gap, pid, len(w1[pid]), L, ref_len[pid], dups, pk_live))
    if pk_live >= nreg - 3 and gap > 0:
        hp_list.append((gap, pid, L, ref_len[pid], dups, pk_live, nreg))
    elif gap >= 6:
        lp_list.append((gap, pid, L, ref_len[pid], dups, pk_live, nreg))

remat_list.sort(reverse=True)
moved_list.sort(reverse=True)
hp_list.sort(reverse=True)
lp_list.sort(reverse=True)

print(f'\nREMAT PUZZLES ({len(remat_list)}, total dups={sum(x[0] for x in remat_list)}):')
for x in remat_list:
    print(f'  {x[2]} len={x[3]} ref={x[4]} gap={x[1]} dups={x[0]} pk={x[5]}')

print(f'\nMOVED SINCE W1 ({len(moved_list)}, net={sum(x[0] for x in moved_list)}):')
for x in moved_list[:25]:
    print(f'  {x[2]} w1={x[3]}->seed={x[4]} (d={x[0]:+d}) ref={x[5]} gap={x[1]} dups={x[6]} pk={x[7]}')

print(f'\nHIGH-PEAK (pk >= nreg-3) count={len(hp_list)}, total_gap={sum(x[0] for x in hp_list)} ({100.0*sum(x[0] for x in hp_list)/max(1,tot_seed-tot_ref):.1f}% of gap):')
for x in hp_list[:25]:
    print(f'  {x[1]} len={x[2]} ref={x[3]} gap={x[0]} dups={x[4]} pk={x[5]}/{x[6]}')

print(f'\nLOW-PEAK (pk < nreg-3, gap>=6) count={len(lp_list)}, total_gap={sum(x[0] for x in lp_list)}:')
for x in lp_list[:15]:
    print(f'  {x[1]} len={x[2]} ref={x[3]} gap={x[0]} dups={x[4]} pk={x[5]}/{x[6]}')

def write_ids(name, ids):
    with open(os.path.join(w2, name), 'w') as f:
        for pid in ids: f.write(pid + '\n')

# Strike 1 priority list: all remat + known high-sf + top newly-moved + top 10 highest-gap HP
s1_seen = set(); s1 = []
for pid in ([x[2] for x in remat_list] +
            ['scored_0941', 'scored_0106', 'scored_0107', 'scored_0249', 'scored_0333', 'scored_0698', 'scored_0859'] +
            [x[2] for x in moved_list if x[0] > 0 and x[1] >= 12][:15] +
            [x[1] for x in hp_list[:15]]):
    if pid not in s1_seen:
        s1_seen.add(pid); s1.append(pid)

write_ids('ids_remat.txt', [x[2] for x in remat_list])
write_ids('ids_strike1.txt', s1)
write_ids('ids_top60_hp.txt', [x[1] for x in hp_list[:60]])
write_ids('ids_top220_hp.txt', [x[1] for x in hp_list[:220]])
write_ids('ids_lowpk_gap.txt', [x[1] for x in lp_list])
print(f'\nWrote ids_remat.txt ({len(remat_list)}), ids_strike1.txt ({len(s1)}), ids_top60_hp.txt (60), ids_top220_hp.txt ({min(220,len(hp_list))}), ids_lowpk_gap.txt ({len(lp_list)})')
