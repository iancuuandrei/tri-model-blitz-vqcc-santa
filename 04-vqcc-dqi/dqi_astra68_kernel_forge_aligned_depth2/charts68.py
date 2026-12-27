import safety,json
from aligned68 import rowdata
from pathlib import Path
C=json.load(open('clean/stack/placement.json'))
order=C['order']
rows=[]
for r in rowdata():
    if r['reverse']:continue
    a,j=r['a'],r['j']
    rows.append(' '.join(map(str,[a,j,r['kind'],order[a],order[j],*C['charts'][str(a)]['t']])))
assert len(rows)==len(set(rows))==180
Path('charts.txt').write_text('\n'.join(rows)+'\n')
