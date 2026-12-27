# SPDX-License-Identifier: Apache-2.0
"""Cost a rejected direct architecture as an arithmetic stage model only."""
from search import *
from predict import run
from lift import emit,config
from front import emit as frontend
from core import Tape
def main():
    ch=Chart(5,0,5,2,4)
    code=[0,1,2,3]
    ch.code(code)
    L,g=8,1
    t,h,bias,km,y=series(5,0,L,g)
    options=[]
    for off in range(-10,6):
        H=(h+bias+off)>>g;H^=(H^t)&1
        pad=max(0,-int(H.min()))
        ext=3<<(27-5-L-2)
        H+=pad*(1-(((t>>(27-5-L-2))^(t>>(27-5-L-1)))&1))
        ch.prepare(H,L,mode=4)
        if ch.bady or ch.range[1]>=1<<21:continue
        options.append((off,pad))
    off,pad=max(options)
    H=(h+bias+off)>>g;H^=(H^t)&1
    H+=pad*(1-(((t>>(27-5-L-2))^(t>>(27-5-L-1)))&1))
    ch.prepare(H,L,mode=4)
    row=dict(s=ch.spec,L=L,g=g,par=1,off=off,code=code,mode=4,C=[int(H.min()),int(H.max())],terms={**km,ext:km[ext]-(pad<<g)},bias=bias+off+(pad<<g))
    print(ch.range,row['C'],flush=True)
    tag=Path('analysis/sel5052_81.json')
    tag.write_text(json.dumps(row,indent=2))
    run(tag)
    selected=config('5052_81')
    c=Tape(34);F,v,P=frontend(c,ch.spec)
    c.free_([F[-1]])
    emit(c,P,selected)
    print(c.summary(),flush=True)
    selected['stage_counts']=c.summary()
    selected['trials']=[]
    for nrot in [33,32,31]:
        r=ch.opt(nrot,stop=False)
        selected['trials'].append(r)
        print(quick(r),flush=True)
    Path('analysis/direct5_price.json').write_text(json.dumps(selected,indent=2))
if __name__=='__main__':main()
