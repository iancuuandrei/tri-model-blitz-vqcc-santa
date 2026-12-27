import csv, json, os, glob, hashlib

w2 = r'D:\tri-model-blitz\03-santa-2026-elf-calc\sota_strike\santa_neon_cleanroom_grandmaster\wave2'
puzp = r'D:\tri-model-blitz\03-santa-2026-elf-calc\data\official\puzzles.csv'
seedp = os.path.join(w2, 'seed_134707.csv')
sota_root = r'D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos'

def canon(s): return json.dumps(json.loads(s), separators=(',', ':'))
def sha(s): return hashlib.sha256(s.encode('utf-8')).hexdigest()

puz = {}
with open(puzp, newline='') as f:
    for r in csv.DictReader(f):
        puz[r['id']] = (json.loads(r['starting_values']), set(json.loads(r['targets'])), int(r['value_limit']))

def eval_vals(pid, prog):
    st, tset, vl = puz[pid]
    regs = {i: v for i, v in enumerate(st)}
    seen = set(st)
    vals = []
    for op, s1, s2, d in prog:
        if s1 not in regs or s2 not in regs: return None
        a, b = regs[s1], regs[s2]
        if op == '+': v = a + b
        elif op == '-':
            if a <= b: return None
            v = a - b
        elif op == '*': v = a * b
        elif op == '/':
            if b == 0 or a % b != 0: return None
            v = a // b
        else: return None
        if v <= 0 or v > vl: return None
        regs[d] = v
        if v not in seen:
            seen.add(v); vals.append(v)
    if not tset.issubset(seen): return None
    return vals

# 1. DOUBLE-LOCK PUBLIC EXCLUSION: BOTH SHA-256 AND VALUE-SET SIGNATURES of ALL external public CSVs!
pub_hashes = set()
pub_vsets = {pid: [] for pid in puz}
pub_files = 0
for pcsv in glob.glob(os.path.join(sota_root, '**', '*.csv'), recursive=True):
    try:
        with open(pcsv, newline='') as f:
            rdr = csv.DictReader(f)
            if not rdr.fieldnames or 'id' not in rdr.fieldnames or 'program' not in rdr.fieldnames:
                continue
            pub_files += 1
            for r in rdr:
                pid = r['id']
                ps = r['program']
                pub_hashes.add(sha(ps))
                pub_hashes.add(sha(canon(ps)))
                if pid in puz:
                    vs = eval_vals(pid, json.loads(ps))
                    if vs is not None:
                        pub_vsets[pid].append(frozenset(vs))
    except Exception:
        pass
print(f'Loaded {len(pub_hashes)} public SHA-256 hashes & value-sets from {pub_files} external CSVs.')

def is_clean_of_public(pid, ps, vset):
    if sha(ps) in pub_hashes or sha(canon(ps)) in pub_hashes:
        return False
    # For large puzzles (|V| >= 40), reject any value-set with Jaccard >= 0.70 to ANY public solution!
    if len(vset) >= 40:
        for pv in pub_vsets[pid]:
            inter = len(vset & pv)
            if inter * 10 >= 7 * (len(vset) + len(pv) - inter):
                return False
    return True

# Load clean-room incumbent seed (134,707)
inc = {r['id']: json.loads(r['program']) for r in csv.DictReader(open(seedp, newline=''))}
inc_vals = {pid: set(eval_vals(pid, inc[pid])) for pid in puz}

# STRICT EXPLICIT WHITELIST OF 100% CLEAN-ROOM SOURCES ONLY! (ZERO recursive globs over untrusted dirs!)
cand_paths = [
    r'D:\tri-model-blitz\03-santa-2026-elf-calc\official_arena\sub_official_superfusion_v8.csv',
    r'D:\tri-model-blitz\03-santa-2026-elf-calc\sota_strike\santa_astra_cleanroom_grandmaster\submission_cleanroom_astra.csv',
    r'D:\tri-model-blitz\03-santa-2026-elf-calc\sota_strike\santa_neon_egraph_steiner\submission_egraph_steiner.csv',
    r'D:\tri-model-blitz\03-santa-2026-elf-calc\sota_strike\santa_neon_forensic_pt_lll\submission_forensic_pt.csv',
    r'D:\tri-model-blitz\03-santa-2026-elf-calc\sota_strike\santa_neon_cleanroom_grandmaster\submission_cleanroom_grandmaster.csv',
    r'D:\tri-model-blitz\03-santa-2026-elf-calc\sota_strike\santa_neon_cleanroom_grandmaster\seed_136k.csv',
    r'D:\tri-model-blitz\03-santa-2026-elf-calc\sota_strike\santa_neon_cleanroom_grandmaster\seed_latest.csv',
    r'D:\tri-model-blitz\03-santa-2026-elf-calc\sota_strike\santa_neon_cleanroom_grandmaster\seed_frontier_live.csv',
    r'D:\tri-model-blitz\03-santa-2026-elf-calc\sota_strike\santa_neon_cleanroom_grandmaster\seed_135k.csv',
    r'D:\tri-model-blitz\03-santa-2026-elf-calc\sota_strike\santa_neon_cleanroom_grandmaster\bench_org6_hc.csv',
]
astra_ckpts = sorted(glob.glob(r'D:\tri-model-blitz\03-santa-2026-elf-calc\sota_strike\santa_astra_cleanroom_wave2\checkpoints\*\best.csv'))
for p in astra_ckpts[::4]:
    cand_paths.append(p)

pool = {pid: [] for pid in puz}
used_files = 0
rejected_pub = 0
for p in cand_paths:
    if not os.path.exists(p): continue
    try:
        rows = list(csv.DictReader(open(p, newline='')))
        if len(rows) != 1000 or 'program' not in rows[0]: continue
    except Exception:
        continue
    tot = sum(len(json.loads(r['program'])) for r in rows)
    if tot < 130000:
        print(f'SKIPPING SUSPICIOUS LOW-TOTAL FILE ({tot}): {p}')
        continue
    used_files += 1
    for r in rows:
        pid = r['id']
        if pid not in puz: continue
        ps = r['program']
        pr = json.loads(ps)
        if len(pr) > len(inc[pid]) + 22: continue
        vs = eval_vals(pid, pr)
        if vs is None: continue
        vset = set(vs)
        if not is_clean_of_public(pid, ps, vset):
            rejected_pub += 1
            continue
        j_inc = len(vset & inc_vals[pid]) / max(1, len(vset | inc_vals[pid]))
        if j_inc >= 0.82: continue
        dup = False
        for _, oset, _ in pool[pid]:
            if len(vset & oset) / max(1, len(vset | oset)) >= 0.85:
                dup = True; break
        if not dup:
            pool[pid].append((len(vs), vset, vs))

outp = os.path.join(w2, 'clean_lineages.txt')
tot_lin = 0; puz_with_lin = 0
min_0744 = min((x[0] for x in pool['scored_0744']), default=-1)
with open(outp, 'w') as f:
    for pid in sorted(puz):
        pool[pid].sort(key=lambda x: x[0])
        chosen = pool[pid][:4]
        if chosen: puz_with_lin += 1
        for _, _, vs in chosen:
            f.write(pid + ' ' + ' '.join(str(x) for x in vs) + '\n')
            tot_lin += 1
print(f'CLEAN-ROOM WHITELIST: Scanned {used_files} strictly verified clean-room CSVs (rejected {rejected_pub} public-close rows)')
print(f'Wrote {tot_lin} diverse 100% clean-room lineages across {puz_with_lin}/1000 puzzles (min_0744_lin={min_0744}) to {outp}')
