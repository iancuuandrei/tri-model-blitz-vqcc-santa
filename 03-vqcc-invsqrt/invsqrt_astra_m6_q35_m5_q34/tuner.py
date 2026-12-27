# SPDX-License-Identifier: Apache-2.0
from search import *
def tryall(m,cr,f1,f2,f,L,g,offs,mos=[4,0],code=[0,1,2,3],mode1=0,mode2=0):
    ch=Chart(m,cr,f1,f2,f,mode1,mode2)
    ch.code(code)
    key=-1e30
    t,h,bias,km,y=series(m,cr,L,g)
    opts=[]
    for off in offs:
        H=(h+bias+off)>>g
        H^=(H^t)&1
        for md in mos:
            ch.prepare(H,L,mode=md)
            if ch.bady or ch.range[1]>=(1<<(26-m)):continue
            R,_=ch.fit(33,free=True)
            score=R.get('margin',R['upper'])
            row=dict(s=ch.spec,L=L,g=g,par=1,off=off,code=code,mode=md,score=int(score),C=[int(H.min()),int(H.max())])
            if score>key:print('best',row,flush=True);key=score
            if score>50:opts.append((score,row))
            if score>1e8:break
        if key>1e8:break
    for _,row in sorted(opts,key=lambda x:-x[0])[:3]:
        H,_,_=table(m,cr,L,g,row['off'],1)
        ch.prepare(H,L,mode=row['mode'])
        results=[]
        for nr in [33,32,31]:
            r=ch.opt(nr)
            print('r',nr,quick(r),flush=True)
            results.append(r)
        good=[r for r in results if r.get('margin',-1)>0]
        if not good: continue
        row.update(angles=min(good,key=lambda r:r['charge']),trials=results)
        Path(f"analysis/sel{m}{cr}{f1}{f2}_{L}{g}.json").write_text(json.dumps(row,indent=2))
        return True

if __name__=='__main__':
 for m in (6,5):
    offs=[-1,0,1,-2,2,-3,3,-4,-5,4,-6,-7]
    if m==5:offs=[3,2,1,0,-1,-2,-3,-4,-5,-6,4]
    for g in ([0,1] if m==6 else [1,2]):
        if tryall(m,1,6,2,4,m+2,g,offs):break
 for m in (6,5):
    for cr,f1,f2,g in [(0,5,2,1),(1,5,1,1),(1,6,1,1)]:
        tryall(m,cr,f1,f2,4,m+1 if not cr else m+2,g,[1,0,-1,2,3,-2,-3,-4,-5,-6])
