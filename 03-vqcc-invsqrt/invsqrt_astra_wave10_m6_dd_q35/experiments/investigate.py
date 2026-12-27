# SPDX-License-Identifier: Apache-2.0
from polynomial_dd import *
from predict import domain
from lift import packed
from collections import Counter
import sys
def probe(m,L,g,off,cb):
    cfg=derive(m,L,g,cb);cfg['bias']+=off
    p,u,b,L=domain(cfg)
    t=p>>L;U=u>>L;C=U-t
    print(m,L,g,'C',C.min(),C.max(),'bits',len(bin(int(C.max())))-2)
    print(Counter(cfg['terms'].values()))
    for n in (L+1+g,L+2+g):
        rows=packed(cfg['terms'],cfg['bias'],b-L,n)
        print('rows',n,len(rows),'starts',Counter(next(i for i,v in enumerate(w) if v) for w,a in rows))
    for k in (1,2,3,4):
        for kind in ['both','post','drop']:
            res=[]
            for n in range(2,12):
                for al in range(0,min(4,n-1)):
                    for sg in range(2):
                        v=n-al-sg
                        if v<1 or v>b-L-1:continue
                        key=[]
                        for h in ([t,U] if kind=='both' else [U]):
                            r=(h^(h>>(b-L-1)))>>(b-L-1-v)
                            if sg:r=r*2+(h<0)
                            if al:r=(r<<al)+((u>>(L-al))&((1<<al)-1))
                            key.append((r<<k)+(C&((1<<k)-1)))
                        if kind=='drop':y=(C>>k)&1
                        else:y=C>>k
                        out=np.full(1<<(n+k),-99)
                        for r in key:out[r]=y
                        if all(np.array_equal(out[r],y) for r in key):
                            res.append((v,al,sg,int(np.count_nonzero(out!=-99))))
                if res:break
            print(k,kind,res,flush=True)
if __name__=='__main__':
    probe(7,8,1,-3,6)
    probe(7,7,1,1,6)
    probe(6,7,1,2,8)
