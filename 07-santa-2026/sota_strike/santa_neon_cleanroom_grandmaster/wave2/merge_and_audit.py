import csv, json, os, sys, glob, hashlib, subprocess

w2 = r'D:\tri-model-blitz\03-santa-2026-elf-calc\sota_strike\santa_neon_cleanroom_grandmaster\wave2'
puzp = r'D:\tri-model-blitz\03-santa-2026-elf-calc\data\official\puzzles.csv'
verifier = r'D:\tri-model-blitz\03-santa-2026-elf-calc\target\release\elf-calc.exe'
sota_root = r'D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos'
refp = r'D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\zikuanqi-santa\submission.csv'
corrob = r'D:\tri-model-blitz\00-alphaevolve-arena\corroborated_final\santa_cleanroom_corroborated.csv'

def canon(s): return json.dumps(json.loads(s), separators=(',', ':'))
def sha(s): return hashlib.sha256(s.encode('utf-8')).hexdigest()

puz = {}
puz_order = []
with open(puzp, newline='') as f:
    for r in csv.DictReader(f):
        puz_order.append(r['id'])
        puz[r['id']] = (json.loads(r['starting_values']), set(json.loads(r['targets'])), int(r['value_limit']), int(r['registers']))

ref_len = {r['id']: len(json.loads(r['program'])) for r in csv.DictReader(open(refp, newline=''))}

# Load public hash & value-set blacklist
pub_hashes = set()
for pcsv in glob.glob(os.path.join(sota_root, '**', '*.csv'), recursive=True):
    try:
        with open(pcsv, newline='') as f:
            rdr = csv.DictReader(f)
            if not rdr.fieldnames or 'id' not in rdr.fieldnames or 'program' not in rdr.fieldnames: continue
            for r in rdr:
                pub_hashes.add(sha(r['program']))
                pub_hashes.add(sha(canon(r['program'])))
    except Exception:
        pass

out_csv = sys.argv[1]
inputs = sys.argv[2:]
if corrob not in inputs and os.path.exists(corrob):
    inputs = [corrob] + inputs

best = {}
best_src = {}
for p in inputs:
    if not os.path.exists(p): continue
    rows = list(csv.DictReader(open(p, newline='')))
    if len(rows) != 1000: continue
    for r in rows:
        pid = r['id']; ps = r['program']
        if sha(ps) in pub_hashes or sha(canon(ps)) in pub_hashes:
            print(f'BLOCKED PUBLIC HASH MATCH in {p} on {pid}!')
            continue
        L = len(json.loads(ps))
        if pid not in best or L < best[pid][0]:
            best[pid] = (L, ps)
            best_src[pid] = os.path.basename(p)

tmp = out_csv + '.tmp'
with open(tmp, 'w', newline='') as f:
    wr = csv.writer(f)
    wr.writerow(['id', 'program'])
    for pid in puz_order:
        wr.writerow([pid, best[pid][1]])
os.replace(tmp, out_csv)

tot = sum(best[pid][0] for pid in puz_order)
ties = sum(1 for pid in puz_order if best[pid][0] <= ref_len[pid])
beats = sum(1 for pid in puz_order if best[pid][0] < ref_len[pid])

# Strict public SHA-256 overlap check
raw_m = 0; can_m = 0
for pid in puz_order:
    ps = best[pid][1]
    if sha(ps) in pub_hashes: raw_m += 1
    if sha(canon(ps)) in pub_hashes: can_m += 1

# Compare against corroborated baseline
cor = {r['id']: len(json.loads(r['program'])) for r in csv.DictReader(open(corrob, newline=''))}
wins = [(cor[pid] - best[pid][0], pid, cor[pid], best[pid][0], best_src[pid]) for pid in puz_order if best[pid][0] < cor[pid]]
wins.sort(reverse=True)
print(f'MERGED TOTAL={tot} (corrob={sum(cor.values())}, net_vs_corrob={tot - sum(cor.values()):+d}, ties={ties}, strict_beats={beats})')
print(f'PUBLIC OVERLAP AUDIT: raw={raw_m}/1000, canon={can_m}/1000 (checked against {len(pub_hashes)} external public hashes)')
if wins:
    print(f'STRICT WINS OVER CORROBORATED ({len(wins)} puzzles, -{sum(w[0] for w in wins)} ops):')
    for d, pid, cL, bL, src in wins:
        print(f'  {pid}: {cL} -> {bL} (-{d}) [{src}]')

res = subprocess.run([verifier, 'verify', '--input', puzp, '--submission', out_csv], capture_output=True, text=True)
print('VERIFIER:', res.stdout.strip(), res.stderr.strip())
sys.exit(res.returncode)
