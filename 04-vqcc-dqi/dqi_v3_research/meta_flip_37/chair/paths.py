# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import collections,json, sys, os, psutil,zipfile
psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
root=Path(__file__).resolve().parents[1]
lab=root.parent
sys.path.insert(0,str(lab/'binary_divsteps_01'/'chair'))
import archive36 as b
with zipfile.ZipFile(b.OLD/'evidence.zip')as z:
    print([x for x in z.namelist() if any(y in x for y in ('chart','placement','orders','layout','aligned','fusion_count'))])
    for n in z.namelist():
        if n.endswith(('placement.json','chart_choices.json','fusion_counts.json')):print(n,z.read(n)[:350])
x=collections.Counter()
for stage,t,p,a in b.ledger():
    if 'extract' in stage or t%62==0:
        q=' > '.join(p[-4:])
        x[stage,q]+=t
for (stage,path),t in x.items():
    if t%62==0 or "paired_phase62" in path or t==29880:print(stage,t,path)
print(str(b.raw()[2])[:1000])
