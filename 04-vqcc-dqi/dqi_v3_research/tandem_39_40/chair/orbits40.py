# SPDX-License-Identifier: Apache-2.0
from paired40 import *
from itertools import product
def get(r=17):
    d=4;n=16;H=8;P=np.array([[((x&i).bit_count()&1)for i in range(n)]for x in range(n)],dtype=np.int16)
    W=1-2*P;req=np.array([0]+[8]*15,dtype=np.int16)
    for par in (0,1):
        w=req+((req^P[par])&1)
        left=H*r-int(w.sum())
        from itertools import islice
        it=combinations_with_replacement(range(1,n),left//2)
        while True:
            batch=list(islice(it,8000))
            if not batch:break
            a=np.repeat(w[None,:],len(batch),axis=0)
            for i in range(left//2):a[np.arange(len(batch)),[b[i] for b in batch]]+=2
            f=a@W
            ok=((f[:,1:]<=0)&(f[:,1:]%H==0)).all(axis=1)
            for v,wv in zip((-f[ok]//H),a[ok]):
                tight=[x for x in range(1,n)if wv[x]==8]
                allowed=[];bad=False
                for u in range(1,n):
                    if v[u]==0:continue
                    rows=[inv(x,d) for x in tight if P[u,x]]
                    if rank(rows)!=rank([x|n for x in rows]):bad=True;break
                if bad:continue
                yield par,tuple(map(int,wv)),tuple(j for j in range(1,16) for _ in range(v[j]))
def linear(wv,z):
    # z_i dot (1/s) = 1 for every tight active i.  sum_(i active s) z_i = 0 for each s.
    eq=[]
    for i,c in enumerate(z):
        for x,r in enumerate(wv):
            if r==8 and (x&c).bit_count()&1:
                eq.append((inv(x,4)<<(4*i))|(1<<68))
    for j in range(4):
        for k in range(4):eq.append(sum(1<<(4*i+j)for i,c in enumerate(z)if(c>>k)&1))
    v=rank(eq)
    return 68-v if v==rank([a&((1<<68)-1)for a in eq])else -1
def orbit(w):
    inds=set()
    for a in range(1,16):
        for j in range(4):
            q=[]
            for x in range(16):
                for _ in range(j):x=mul(x,x,4)
                q.append(w[mul(x,a,4)])
            inds.add(tuple(q))
    return inds
def unique():
    done=set()
    for p,w,z in get():
        if w in done:continue
        fam=orbit(w)
        yield w,z,len(fam),linear(w,z)
        done.update(fam)
if __name__=='__main__':
    A=[]
    for i,(w,z,m,l) in enumerate(unique()):
        print(i,m,l,w,z)
        A.append([w,z,m,l])
    print('total',sum(m for w,z,m,l in A),'left',sum(m for w,z,m,l in A if l!=-1))
    Path('../results/orbits40.json').write_text(json.dumps(A,indent=2)+'\n')
