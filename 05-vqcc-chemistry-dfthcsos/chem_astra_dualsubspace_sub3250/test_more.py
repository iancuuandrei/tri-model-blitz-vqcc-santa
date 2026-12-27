from defect import *
from support38 import setup
from functools import reduce
from itertools import product
from time import time
def scan(path,ks):
    z=dict(np.load(path));w=z['angle_words'];dead=deadmask(w,z['tree_edges'])
    for k in ks:
        print('k',k)
        for j in range(5):print(j,list(map(int,dead[:1216,5*k+j].reshape(152,8).sum(axis=0))))
        r,_=data(k,w);_,B,_,_=setup()
        for skip in [1,2]:
            holes=[list(map(int,np.flatnonzero(dead[:1216,5*k+j])))for j in range(5)]
            sparse=sorted(range(5),key=lambda j:len(holes[j]))[:skip]
            X=[sum(((v>>i)&1)<<(j+1) for j,v in enumerate(r[:-1]))for i in range(210) if i//7%6<2 or i//42 in sparse]
            K=perp([a&((1<<152)-1)for a in B]+X,152)
            print('size',skip,len(K),'frozen',sparse)
            if len(K)<3:continue
            groups=[]
            for j,H in enumerate(holes):
                if j in sparse:continue
                s={l:[]for l in range(8)}
                for a in H:s[a%8].append(a//8)
                for l in s:
                    print(j,l,len(s[l]),end=' ')
                groups.append([s[l]for l in range(8)])
                print()
            for nr in [3,2]:
                rng=Random(31121+37*k+1231*nr)
                start=time()
                for it in range(8000):
                    Z=[mul(rng.getrandbits(len(K)),K)for _ in range(nr)]
                    for g in groups:
                        test={}
                        for l,h in enumerate(g):
                            y=1<<(l-1) if l else 127
                            for b in h:
                                x=sum(((z>>b)&1)<<(7*j)for j,z in enumerate(Z))
                                add(test,x*y,0)
                        if len(test)<7*nr:break
                    else:print('found',k,nr,skip,it,round(time()-start,2),flush=True);break
                else:print('none',k,nr,skip,round(time()-start,2),flush=True)
scan('current47/factor.npz',[11,7])