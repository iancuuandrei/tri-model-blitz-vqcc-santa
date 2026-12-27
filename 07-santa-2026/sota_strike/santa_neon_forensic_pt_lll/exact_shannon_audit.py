import csv, ast, json, math
from collections import defaultdict

with open(r'D:\tri-model-blitz\03-santa-2026-elf-calc\sota_strike\santa_neon_forensic_pt_lll\official_profile.json') as f:
    prof = json.load(f)
prof_map = {r['id']: r for r in prof}

puz = {}
with open(r'D:\tri-model-blitz\03-santa-2026-elf-calc\data\official\puzzles.csv') as f:
    for r in csv.DictReader(f):
        puz[r['id']] = (ast.literal_eval(r['starting_values']), ast.literal_eval(r['targets']), int(r['value_limit']), int(r['registers']))

pub = {}
with open(r'D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\zikuanqi-santa\submission.csv') as f:
    for r in csv.DictReader(f):
        pub[r['id']] = len(ast.literal_eval(r['program']))

def seq_lb(H, k, R):
    cap = 0.0
    for n in range(1, 1000):
        a = min(R, k + n - 1)
        cap += math.log2(3.0 * a * a)
        if cap >= H:
            return n
    return 1000

fam_stats = defaultdict(lambda: {'n':0, 'pub':0, 'H_tight':0.0, 'H_L':0.0, 'lb_seq_tight':0, 'lb_seq_L':0, 'pert_hits':0, 'tgts':0})
ind_bins = defaultdict(lambda: {'n':0, 'pub':0, 'H_tight':0.0, 'lb_seq_tight':0, 'tgts':0})

for pid, (st, tg, L, regs) in puz.items():
    fam = prof_map[pid]['fam']
    pl = pub[pid]
    m = len(tg)
    t_max = max(tg); t_min = min(tg)
    span = max(m, t_max - t_min + 1)
    H_tight = sum(math.log2(span - i) for i in range(m)) - math.lgamma(m + 1) / math.log(2)
    H_L = sum(math.log2(L - i) for i in range(m)) - math.lgamma(m + 1) / math.log(2)
    lb_t = seq_lb(H_tight, len(st), regs)
    lb_l = seq_lb(H_L, len(st), regs)

    ts = sorted(set(tg))
    ph = 0
    for j in range(1, len(ts)):
        tj = ts[j]; hit = False
        for i in range(j):
            ti = ts[i]
            if ti < 1000: continue
            q = (tj + ti // 2) // ti
            if 1 <= q <= 65536:
                rem = tj - q * ti
                s = round(rem / q)
                if abs(s) <= 4096 and abs(tj - q * (ti + s)) <= 4096:
                    hit = True; break
        if hit: ph += 1

    d = fam_stats[fam]
    d['n'] += 1; d['pub'] += pl; d['H_tight'] += H_tight; d['H_L'] += H_L
    d['lb_seq_tight'] += lb_t; d['lb_seq_L'] += lb_l; d['pert_hits'] += ph; d['tgts'] += m

    if fam == 'independent':
        b = ((t_max.bit_length() + 4) // 10) * 10
        ib = ind_bins[b]
        ib['n'] += 1; ib['pub'] += pl; ib['H_tight'] += H_tight; ib['lb_seq_tight'] += lb_t; ib['tgts'] += m

print('=== EXACT SHANNON ENTROPY & PERTURBED-MULTIPLE RATE BY FAMILY ===')
for fam in ['independent', 'mixed', 'shared', 'multiplicative', 'tiny']:
    d = fam_stats[fam]
    bpo = d['H_tight'] / d['pub']
    pct = 100.0 * d['pert_hits'] / d['tgts']
    print(f"{fam:15s} n={d['n']:3d} pub={d['pub']:5d} H_tight/op={bpo:5.2f} seqLB_tight={d['lb_seq_tight']:5d} excess={d['pub']-d['lb_seq_tight']:5d} pertMult={d['pert_hits']:4d}/{d['tgts']:4d} ({pct:4.1f}%)")

print('\n=== INDEPENDENT BIT-BIN EXACT SHANNON BOUNDS ===')
for b in sorted(ind_bins):
    ib = ind_bins[b]
    print(f"{b:2d}b: n={ib['n']:2d} avgPub={ib['pub']/ib['n']:6.1f} avgSeqLB={ib['lb_seq_tight']/ib['n']:5.1f} ratio={ib['pub']/ib['lb_seq_tight']:.2f}x H_tight/op={ib['H_tight']/ib['pub']:.2f} totalHeadroom={ib['pub']-ib['lb_seq_tight']:5d}")
