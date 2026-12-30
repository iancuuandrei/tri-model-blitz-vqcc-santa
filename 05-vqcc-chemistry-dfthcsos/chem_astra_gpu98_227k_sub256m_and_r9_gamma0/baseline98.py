# SPDX-License-Identifier: Apache-2.0
"""Bring in only the two identified cold-start comparison grids and pinned #96 score receipt."""
from receipt92 import *
from pathlib import Path
import shutil
checkenv()
parent=HERE.parent/'chem_astra_gpu96_2xcont_shl1280_disjoint_sub255m'
pins={'base':'de8596dedcace11524a1d291fc60fefc7b026ae8952155d97186e044cb1e4d1b','joint0_0':'da01bd853e8f17b9324340480281e2bb4a3c8c7c5de35d0ea22fbab351303017'}
def pin(x,h):
    assert digest(x)==h,x
    return json.loads(x.read_text())
incumbent=pin(parent/'independent_best.json','7913ec27a726e6716b1b7eab3ba05f292617c0a5c88879d3218b9c84458b84a0')
assert incumbent['reference_reparsed'] and incumbent['passes'] and incumbent['symbolic']['ccx']==3675
out=HERE/'runs/anchor96'
out.mkdir(parents=True,exist_ok=True)
inputs=load()
for name,h in pins.items():
    source=parent/'runs/endgame'/(name+'.npz')
    assert digest(source)==h
    p=out/source.name
    if not p.exists():shutil.copyfile(source,p)
    assert digest(p)==h
    rc=table(p,inputs)
    assert rc['passes']
    orig=p.with_suffix('.cpu.json')
    if not orig.exists():savejson(orig,rc)
    else:assert json.loads(orig.read_text())['official']==rc['official']
for k in ('angle_words','tree_edges'):
    assert np.array_equal(np.load(out/'base.npz')[k],np.load(out/'joint0_0.npz')[k])
prev=pin(parent/'runs/SHL1280_early/cpu.json',dict((s.split('  ',1)[1],s.split('  ',1)[0]) for s in (parent/'SHA256SUMS.txt').read_text().splitlines() if s)['runs/SHL1280_early/cpu.json'])
savejson(HERE/'baseline98.json',dict(reference96=incumbent,receipt=digest(parent/'independent_best.json'),parent=parent.name,anchor_pins=pins,lock_receipt=digest(parent/'runs/SHL1280_early/cpu.json'),lock_curve=[dict(wave=v['wave'],locked=v['locked'],fit_mHa=v['fit_mHa'],e2_mHa=v['e2_mHa']) for v in prev['rows']],process=cpu_info()))
print('Verified',incumbent['projected_score'],incumbent['symbolic']['ccx'])
