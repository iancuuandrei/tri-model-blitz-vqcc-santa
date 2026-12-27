import pathlib, csv, json
from collections import Counter
with open('../../data/official/puzzles.csv') as f: p={r['id']:r for r in csv.DictReader(f)}
with open('gap.csv') as f: rank=[r['id'] for r in csv.DictReader(f) if int(r['gap'])>0]
with open('fresh.puzzles','w',newline='\n') as f:
 for i in rank:
  r=p[i]; s,t=map(json.loads,(r['starting_values'],r['targets']))
  print(i,r['value_limit'],len(s),len(t),*s,*t,file=f)
