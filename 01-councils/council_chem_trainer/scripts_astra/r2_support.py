"""Necessary mixed ranks and b0 additive constraints. These tests are independent of synthesis heuristics."""
from r2_price import *
def rank(M):
    p={}
    for row in M:
        a=int.from_bytes(np.packbits(row).tobytes(),'little')
        while a:
            i=a.bit_length()
            if i not in p:p[i]=a;break
            a^=p[i]
    return len(p)
def probe(q,E,k):
    n=len(q);ranks=[]
    live=np.zeros((n,76),bool);live[:,0]=True;dead=np.empty_like(q,dtype=bool)
    for j,(p,c) in enumerate(E):
        dead[:,j]=~live[:,p];live[:,c]=live[:,p]&(q[:,j]%64!=0);live[:,p]&=q[:,j]%64!=32
    # Canonical signs are immaterial for b0. Enforce the compiler's b5 XOR b6 invariant for rank tests.
    from r2_ne6 import gauge
    g=gauge(q,E)
    counts=[]
    for t in range(15):
        p=g[:,t*5:t*5+5];d=p^(g[:,t*5-5:t*5] if t else 0)
        m=((d[:,:,None]>>np.array([0,1,2,3,4,6]))&1).reshape(n,30)
        L=16 if t in followers else 8
        X=m[:1216].reshape(1216//L,L,30)
        Y=(X^X[:1]^X[:,:1]^X[0,0])[1:,1:]
        ranks.append(rank(Y.reshape(len(Y),-1)))
        if t not in followers:continue
        for b in range(5):
            ix=t*5+b
            forced=(k[:,ix]==0)&(k[:,ix-5]==0)&~dead[:,ix]&~dead[:,ix-5]
            forced[:76]=False
            adj=[[] for _ in range(77+16)]
            for a in np.flatnonzero(forced):
                x=a//16;y=77+a%16;v=int(d[a,b]&1)
                adj[x].append((y,v));adj[y].append((x,v))
            cols=np.full(len(adj),-1);ok=True
            for i in range(len(adj)):
                if cols[i]>=0:continue
                cols[i]=0;todo=[i]
                while todo:
                    v=todo.pop()
                    for z,c in adj[v]:
                        if cols[z]<0:cols[z]=cols[v]^c;todo.append(z)
                        elif cols[z]!=cols[v]^c:ok=False
            counts.append([int(forced.sum()),ok])
    projected_inconsistent=sum(not x[1] for x in counts)
    return dict(high_rank=ranks,conflicts_without_ob=projected_inconsistent,avg_fixed=np.mean([x[0] for x in counts]),
                min_fixed=min(x[0] for x in counts))
if __name__=='__main__':
    data={}
    for pct in (0,10,17,25,30,20):
        z=np.load(HERE/f'r2_words76_{pct}.npz');q=z['words'].astype(int)
        data[pct]=probe(q,z['edges'],z['k']);print(pct,data[pct])
    save('r2_support.json',dict(data=data,peak=peak()))
