# SPDX-License-Identifier: Apache-2.0
from search import series
from sieve import *
import time
def census(ch):
    care=np.zeros((4,6,3,2048),np.uint8)
    C.CDLL(str(ROOT/'care.dll')).census(ch.m,ptr(ch.d),ptr(ch.u),ptr(care))
    out={}
    for W,rows in enumerate(care,21):
        stages={}
        for j,r in enumerate(rows):
            for o,a in zip(['delta','sign','exit'],r):
                if not np.any(a):continue
                level=None
                for h in range(1,ch.m+1):
                    proj=np.bitwise_or.reduce(a[:2<<ch.m].reshape(1<<h,-1,2),axis=1)
                    if proj.max()<3:level=h;break
                stages[str(23-j)+'_'+o]=dict(conflicts=int((a==3).sum()),keys=int(np.count_nonzero(a)),divisor_bits=level)
        out[W]=dict(implicit=27-W,Q=W+5+ch.m,conflicts=sum(r['conflicts'] for n,r in stages.items() if not n.endswith('sign')),stages=stages)
    return out

def poly(m,cr,L,g=0,off=0,degree=2):
    t,h,bias,km,y=series(m,cr,L,g,degree)
    bias+=off
    a=(h+bias)>>g
    a^=(a^t)&1
    return dict(L=L,g=g,bias=bias,terms=km,off=off,degree=degree,H=[int(a.min()),int(a.max())]),a
def run(m,cr,f1,f2,Llist,gs,offsets,modes=(4,0),suffix='',degree=2,limit=1):
    tag=('cr' if cr else 'dd')+str(m)+suffix
    print(tag, f1,f2,flush=True)
    ch=Chart(m,cr,f1,f2,4)
    start=time.time()
    best=-1e30;keep=None;valid=0
    for L,g,off,mo in itertools.product(Llist,gs,offsets,modes):
        sp,H=poly(m,cr,L,g,off,degree)
        ch.prepare(H,L,mode=mo)
        if ch.bady or ch.range[1]>=(1<<(26-m)) or ch.range[0]<-(1<<(26-m)):continue
        if not keep:
            keep=census(ch);print('fields',[a['conflicts'] for a in keep.values()],ch.range,flush=True)
        r,_=ch.fit(33,free=True)
        score=r.get('margin',r['upper'])
        if score>best:
            best=score
            print('screen',tag,L,g,off,mo,sp['H'],int(score),round(time.time()-start,1),flush=True)
        if score<1:continue
        opts=[ch.opt(n,False) for n in (33,32)]
        good=[a for a in opts if a.get('margin',-1)>0]
        if not good: continue
        a=min(good,key=lambda r:r['charge']);a['mode']=4
        sp.update(s=ch.spec,mode=mo,code=ch.codes,angles=a,lp=opts,fields=census(ch),tag=tag)
        print('fit',tag,L,g,off,mo,sp['H'],[quick(r) for r in opts],flush=True)
        fn=tag if not valid else tag+'_'+str(valid)
        Path('analysis/'+fn+'.json').write_text(json.dumps(sp,indent=2)+'\n')
        valid+=1
        if valid>=limit:return True
    return bool(valid)
if __name__=='__main__':
    for m in (9,10,8):
        for cr in [0,1]:
            L=max(8,26-2*m+(1-cr))
            if not run(m,cr,5+cr,2,[L,L-1],[0],[0,1,-1,2,-2,-3]):
                run(m,cr,6,3,[L-1,L-2],[1,0],[1,0,-1,2,-2,-3,-4,-5])
