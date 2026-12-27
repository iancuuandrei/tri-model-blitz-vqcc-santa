import csv, json
w = r'D:\tri-model-blitz\03-santa-2026-elf-calc\sota_strike\santa_neon_cleanroom_grandmaster\wave2'
puz = {r['id']: (json.loads(r['starting_values']), set(json.loads(r['targets'])), int(r['value_limit']), int(r['registers']))
       for r in csv.DictReader(open(r'D:\tri-model-blitz\03-santa-2026-elf-calc\data\official\puzzles.csv'))}
a = {r['id']: json.loads(r['program']) for r in csv.DictReader(open(w + r'\seed_wave2_init.csv'))}
b = {r['id']: json.loads(r['program']) for r in csv.DictReader(open(w + r'\submission_grandmaster_wave2.csv'))}
def val_seq(pid, pr):
    st,_,_,_ = puz[pid]; R={i:v for i,v in enumerate(st)}; out=[]
    for op,i,j,k in pr:
        x,y=R[i],R[j]; v=x+y if op=='+' else x-y if op=='-' else x*y if op=='*' else x//y
        R[k]=v; out.append(v)
    return out
for pid in ['scored_1000', 'scored_0848', 'scored_0916', 'scored_0941', 'scored_0182']:
    va, vb = val_seq(pid, a[pid]), val_seq(pid, b[pid])
    sa, sb = set(va), set(vb)
    pref = 0
    while pref < min(len(va), len(vb)) and va[pref] == vb[pref]: pref += 1
    q = [sum(1 for v in va[i*len(va)//4:(i+1)*len(va)//4] if v in sb) for i in range(4)]
    qs = [len(va[i*len(va)//4:(i+1)*len(va)//4]) for i in range(4)]
    print(f'{pid}: {len(va)}->{len(vb)} exact_pref={pref} kept_by_quartile={[f"{q[i]}/{qs[i]}" for i in range(4)]}')
