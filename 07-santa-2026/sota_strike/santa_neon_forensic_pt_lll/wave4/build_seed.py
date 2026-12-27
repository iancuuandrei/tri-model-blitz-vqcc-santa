import csv, ast, os, subprocess, json
from collections import defaultdict

root = r'D:\tri-model-blitz\03-santa-2026-elf-calc'
puz_p = root + r'\data\official\puzzles.csv'
pub_p = r'D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\zikuanqi-santa\submission.csv'
w4 = root + r'\sota_strike\santa_neon_forensic_pt_lll\wave4'
prof = {r['id']: r['fam'] for r in json.load(open(root + r'\sota_strike\santa_neon_forensic_pt_lll\official_profile.json'))}

def load(p):
    with open(p) as f: return {r['id']: ast.literal_eval(r['program']) for r in csv.DictReader(f)}

pub = load(pub_p)
order = [r['id'] for r in csv.DictReader(open(puz_p))]
sources = [
    ('corrob_136873', r'D:\tri-model-blitz\00-alphaevolve-arena\corroborated_final\santa_cleanroom_corroborated.csv'),
    ('astra_w2_137475', root + r'\sota_strike\santa_astra_cleanroom_wave2\submission_cleanroom_wave2.csv'),
    ('opus55_138225', root + r'\sota_strike\santa_opus55_cleanroom_construct\submission_cleanroom_opus55.csv'),
    ('neon_smoke_138472', w4 + r'\smoke_gcg.csv'),
]
loaded = []
for nm, p in sources:
    if os.path.exists(p):
        d = load(p)
        ex = sum(1 for k in d if d[k] == pub[k])
        print(f'Source {nm:20s}: score={sum(len(v) for v in d.values()):,} exact_pub={ex}')
        assert ex == 0, f'Non-cleanroom source {nm}!'
        loaded.append((nm, d))

best = {}; src_cnt = defaultdict(int)
for pid in order:
    best_p = None; best_nm = ''
    for nm, d in loaded:
        pr = d[pid]
        if best_p is None or len(pr) < len(best_p):
            best_p = pr; best_nm = nm
    best[pid] = best_p; src_cnt[best_nm] += 1

out_csv = w4 + r'\wave4_seed.csv'
with open(out_csv, 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['id', 'program'])
    for pid in order:
        s = '[' + ','.join(f'["{op}",{a},{b},{d}]' for op,a,b,d in best[pid]) + ']'
        w.writerow([pid, s])

print('Source wins:', dict(src_cnt))
fam_t = defaultdict(lambda: [0,0,0,0,0])
for pid in order:
    f = prof[pid]; lo, lp = len(best[pid]), len(pub[pid])
    fam_t[f][0]+=1; fam_t[f][1]+=lo; fam_t[f][2]+=lp
    if lo < lp: fam_t[f][3]+=1
    elif lo == lp: fam_t[f][4]+=1
print(f'WAVE4 CLEAN-ROOM SEED TOTAL: {sum(len(v) for v in best.values()):,} (exact_pub=0!)')
for f in ['tiny','multiplicative','shared','mixed','independent']:
    n,lo,lp,bt,ti = fam_t[f]
    print(f'  {f:15s}: n={n:3d} seed={lo:6d} pub={lp:6d} gap={lo-lp:+6d} beats={bt} ties={ti}')
