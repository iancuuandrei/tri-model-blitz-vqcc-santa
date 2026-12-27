# SPDX-License-Identifier: Apache-2.0
"""Fit exact leading ten-bit shapes after necessary physical filters."""
from launch import run
from sweep import stages
from joint import Physics,train_case
from pathlib import Path
import json
def top():
    ranks=json.loads(Path('top.json').read_text())['rankings']
    names=[]
    for rec in ranks['10_calibrated'][:3]+ranks['requested_calibrated'][:1]+ranks['9_calibrated'][:1]:
        r,b,c,bits=[rec[k] for k in ('R','B','C','brot')]
        name=f'r{r}b{b}c{c}'
        if not Path(name+'.npz').exists():run(r,b,c,2200,3200+r)
        stages(name,bits,quick=True)
        names.append((name+'_d'+str(bits),bits))
    phys=Physics()
    for path,bits in names:
        if not Path(path+'_joint.json').exists(): train_case(phys,path,bits,steps=17)
if __name__=='__main__':top()

