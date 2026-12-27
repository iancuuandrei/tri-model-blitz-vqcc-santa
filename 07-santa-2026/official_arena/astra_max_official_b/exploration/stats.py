import csv,json,collections,math
from pathlib import Path
root=Path(r"D:\tri-model-blitz\03-santa-2026-elf-calc")/"data"/"official"
def puzzles(pr=False):
 for p in csv.DictReader(open(root/("practice_puzzles.csv" if pr else "puzzles.csv"))):
  yield p['id'],json.loads(p['starting_values']),json.loads(p['targets']),int(p['value_limit']),p.get('family','?'),p.get('design_tier','?')
if __name__=="__main__":
 for pr in [True,False]:
  A=list(puzzles(pr));print(len(A), sum(len(t) for i,s,t,l,f,d in A))
  for fam in sorted({p[4] for p in A}):
   a=[p for p in A if p[4]==fam]
   print(fam,len(a),collections.Counter(d for i,s,t,l,f,d in a))
   for key in [lambda p:len(p[2]),lambda p:max(p[1]),lambda p:math.log10(p[2][-1]),lambda p:math.log10(p[2][0]),lambda p:math.log10(p[3])]:
    b=sorted(map(key,a));print([round(b[int((len(a)-1)*j/10)],2) for j in range(11)])
   if pr:
    for i,s,t,l,f,d in a[:(16 if fam=='tiny' else 3)]:print(i,s,t,l,d)
