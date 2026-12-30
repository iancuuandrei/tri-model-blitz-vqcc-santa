# SPDX-License-Identifier: Apache-2.0
"""Code transfer and independent check of 96's optional same-grid comparison."""
from working_set import limit_rss
limit_rss(1038)
from receipt92 import *
import shutil, ast
checkenv()
parent=HERE.parent/'chem_astra_gpu96_2xcont_shl1280_disjoint_sub255m'
pins=dict((n,h) for h,n in (s.split('  ',1) for s in (parent/'SHA256SUMS.txt').read_text().splitlines() if s))
paths={}
def copy(name,dest=None):
    f=parent/name
    assert digest(f)==pins[name],name
    to=HERE/(dest or name)
    if not to.exists():shutil.copyfile(f,to)
    assert digest(to)==pins[name]
    paths[name]=pins[name]
    return to
stack='apex device92 states physics readback receipt92 fcicache90 costs90 evaluate95 working_set guided94 lock96 ledger96 endgame96 project96 trial96 arms96 rebase96 jointfit96 deep96 fixed96 scale96 lambda96 leader96 batch96 queue96 unit96 masks96 layout96 vectors96 replay96'.split()
while stack:
    k=stack.pop()
    if k+'.py' in paths:continue
    dest=copy(k+'.py')
    for v in ast.walk(ast.parse(dest.read_text(encoding="utf-8-sig"))):
        mods=([v.module] if isinstance(v,ast.ImportFrom) else [x.name for x in v.names] if isinstance(v,ast.Import) else [])
        for m in mods:
            if m and m+'.py' in pins:stack.append(m)
for name in pins:
    if '/' not in name and (name.endswith('.cpp') or name in ('build96.ps1','env94.ps1','gpu95.ps1','LICENSE','NOTICE') or 'NOTICE' in name):copy(name)
savejson(HERE/'import98.json',dict(parent=parent.name,code=paths))
dest=HERE/'runs/anchor96'
dest.mkdir(exist_ok=True)
inputs=load()
for name,h in [('base','de8596dedcace11524a1d291fc60fefc7b026ae8952155d97186e044cb1e4d1b'),('joint0_0','da01bd853e8f17b9324340480281e2bb4a3c8c7c5de35d0ea22fbab351303017')]:
    p=copy('runs/endgame/'+name+'.npz',dest/(name+'.npz'))
    assert digest(p)==h
    rec=table(p,inputs)
    assert rec['passes'] and rec['official']==json.loads((parent/'runs/endgame'/(name+'.cpu.json')).read_text())['official']
    savejson(dest/(name+'.cpu.json'),rec)
    print(name,rec['official'],flush=True)
for k in ('angle_words','tree_edges'):
    assert np.array_equal(np.load(dest/'base.npz')[k],np.load(dest/'joint0_0.npz')[k])
print('All source files authenticated.',len(paths))
