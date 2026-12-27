import csv, json
from collections import defaultdict

FORENSIC = r"D:\tri-model-blitz\03-santa-2026-elf-calc\sota_strike\santa_neon_new_lineage_hub\forensic_1000.json"
REF = r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\zikuanqi-santa\submission.csv"
V11 = r"D:\tri-model-blitz\03-santa-2026-elf-calc\sota_strike\santa_neon_new_lineage_hub\strat30_v11_out.txt"
V8  = r"D:\tri-model-blitz\03-santa-2026-elf-calc\sota_strike\santa_neon_new_lineage_hub\strat30_v8_out.txt"

forensic = json.load(open(FORENSIC))
cat_of = {r['id']: r['cat'] if 'cat' in r else r.get('category', r.get('bucket', '?')) for r in forensic}
# Check actual keys of forensic_1000.json
print("forensic keys:", list(forensic[0].keys()))
# Infer category key
ck = [k for k in forensic[0].keys() if 'cat' in k.lower() or 'fam' in k.lower() or 'type' in k.lower()][0]
cat_of = {r['id']: r[ck] for r in forensic}

ref_len = {}
with open(REF, encoding="utf-8") as f:
    for r in csv.DictReader(f):
        ref_len[r['id']] = len(json.loads(r['program']))

def load_r(path):
    res = {}
    for ln in open(path):
        if ln.startswith("R "):
            p = ln.split()
            pid, cl = p[1], int(p[3])
            if pid not in res or cl < res[pid]: res[pid] = cl
    return res

v11 = load_r(V11)
v8 = load_r(V8)

cat_ref1000 = defaultdict(int)
cat_n1000 = defaultdict(int)
for pid, rl in ref_len.items():
    c = cat_of[pid]
    cat_ref1000[c] += rl
    cat_n1000[c] += 1

print("\n=== STRAT30 V8 vs V11 BY CATEGORY + EXACT WEIGHTED 1,000-PUZZLE PROJECTION ===")
proj_v8 = 0.0
proj_v11 = 0.0
for c in sorted(cat_ref1000.keys(), key=lambda x: -cat_ref1000[x]):
    ids_c = [pid for pid in v11 if cat_of[pid] == c]
    r_sub = sum(ref_len[pid] for pid in ids_c)
    v8_sub = sum(v8[pid] for pid in ids_c)
    v11_sub = sum(v11[pid] for pid in ids_c)
    rat8 = v8_sub / r_sub if r_sub else 1.0
    rat11 = v11_sub / r_sub if r_sub else 1.0
    p8 = cat_ref1000[c] * rat8
    p11 = cat_ref1000[c] * rat11
    proj_v8 += p8
    proj_v11 += p11
    print(f"  {c:18s} | N1000={cat_n1000[c]:3d} ref1000={cat_ref1000[c]:5d} | sub(n={len(ids_c):2d}): V8={v8_sub:4d} ({100*(rat8-1):+5.1f}%) -> V11={v11_sub:4d} ({100*(rat11-1):+5.1f}%) [d={v11_sub-v8_sub:+4d}] | proj1000={p11:7.0f}")
print(f"\nEXACT STRATIFIED 1,000-PUZZLE PROJECTION:")
print(f"  V8  (10s polish): {proj_v8:8.0f}  ({100*(proj_v8/123788-1):+.2f}% vs 123,788)")
print(f"  V11 (10s polish): {proj_v11:8.0f}  ({100*(proj_v11/123788-1):+.2f}% vs 123,788)  [vs 138,692 floor: {proj_v11 - 138692:+.0f} ops!]")
