import sys, os, csv, json, math
sys.path.insert(0, os.path.dirname(__file__))
from common import *
src = open(ROOT + r"\official_arena\theorem_lab_b_breakthrough\poc_bilinear_v2.py").read()
src = src[:src.index("test_ids = [")].replace("with open(SUB_V2, newline='') as f:\n    sub_v2 = {r['id']: json.loads(r['program']) for r in csv.DictReader(f)}", "")
ns = {}; exec(compile(src, "poc", "exec"), ns)
recover = ns['recover_bilinear_canonical']
rows = {r['id']: r for r in csv.DictReader(open(ROOT + r"\data\official\practice_puzzles.csv"))}
pid = sys.argv[1]
r = rows[pid]; S = json.loads(r['starting_values']); T = json.loads(r['targets'])
print(pid, r['family'], 'S=', S, 'n=', len(T))
U, cov = recover(T)
print("U=", U, "cov", len(cov))
for i, t in enumerate(T):
    if i in cov:
        a, b, q, rr = cov[i]
        print(f"{t:>22d}  = {q}*U{a}*U{b} {'+' if rr>=0 else '-'} {abs(rr)}")
    else:
        print(f"{t:>22d}  ?")
