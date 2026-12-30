# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import collections,json, sys, os, psutil
psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
root=Path(__file__).resolve().parents[1]
lab=root.parent
sys.path.insert(0,str(lab/'binary_divsteps_01'/'chair'))
import archive36 as b
d,p=b.count()
assert d==b.read(b.ROOT/'receipts'/'census.json')['VERIFIED']
rows=b.ledger()
tot=collections.Counter()
for stage,t,path,attr in rows:
    if 'extract' in stage:
        tot[stage,' > '.join(path[-5:])]+=t
m,d,c,j,g,p,s=b.raw()
for (stage,path),t in sorted(tot.items(),key=lambda x:-x[1])[:24]:
    print(stage,t,round(t/166,3),path)
print(str(d)[:1000],str(c)[:1100])
print('all paired')
for a,x in [(k,v) for k,v in m.items() if 'extract' in k]:print(a[:210],x)
