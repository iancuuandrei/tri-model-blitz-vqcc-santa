# SPDX-License-Identifier: Apache-2.0
from tensor import *
from window import *
def lift38(h):return sum(255<<(j*8) for j in bits(h))&ALL
def unlift38(v):return sum(((v>>(8*i))&1)<<i for i in range(153))
def read38(p,k):
    z={**dict(enumerate(ADDR)),128:ALL}
    if k:
        for j,m in enumerate([3,5,6,9,10]):z[17+7*j]=mon(m)
    P=[];U=[]; history=[];prefix=True
    for line in p.read_text().splitlines():
        v=line.split()
        if not v:continue
        if line.startswith('s '):
            def ev(a):return reduce(xor,(z[128 if token=='~' else int(token)] for token in a))
            a=ev(v[3:v.index('*')]);b=ev(v[v.index('*')+1:v.index('>') if '>' in v else len(v)])
            q=int(v[1])
            if q>=46:
                z[q]=a&b
                if lift38(unlift38(z[q]))==z[q]:U.append(unlift38(z[q]))
            else:
                history.append(len(U))
                pair=canonical([a,b])
                assert len(pair)==2
                P.append((*[x&255 for x in pair],*[unlift38(x) for x in pair],1))
        elif v[0]=='c':
            for j in map(int,v[3:]):
                if j>=46:z[j]^=z[int(v[1])]
        elif v[0]=='l' and int(v[1])>=46:
            z[int(v[1])]^=reduce(xor,(z[int(j)] for j in v[v.index('=')+1:]),0)
        elif v[0] in ('m','e'):z.pop(int(v[1]))
    return P,U,history
def check(p,k):
    P,U,history=read38(p,k)
    W=np.load('inherited/guarded.npz')['angle_words']
    T=targets(W,k)
    low_lift=lambda x:x*sum(1<<(j*8) for j in range(NB))&ALL
    B=span([low_lift(t) for t in low.values()]+[lift38(1<<j) for j in range(153)]+[(low_lift(y)^lift38(u))&(low_lift(z)^lift38(v)) for y,z,u,v,f in P])
    R=[h for y,z,u,v,f in P for h in (u,v)]
    rank=lambda X:len(span(FREE+X))-9
    print(k,'P',len(P),'U',len(U),'rank',rank(U),'H',rank(R),'miss',[i for i,x in enumerate(T) if solve(B,x)==None])
    Q=FREE+quad
    n=history[0]
    print('first',history.count(n),n,'Qrank',rank(quad),'early in quad',rank(U[:n])+rank(quad)-rank(U[:n]+quad),'initial relative suffix',[(i,rank(R[:2*i]+quad),rank(R[2*i:]),rank(U[:n]+R[:2*i])) for i in range(23,30)])
    print('quartiles',[rank(U[:i]+R[:2*history.count(n)])-rank(U[:i]) for i in range(20,n+1,4)])
    print('increment pattern',' '.join(str(i) for i in range(1,n+1) if rank(U[:i]+R[:2*history.count(n)])>rank(U[:i-1]+R[:2*history.count(n)])))
    Path(f'donor{k}.json').write_text(json.dumps(dict(prefix=[hex(x) for x in canonical(U[:n])],planes=P))+'\n')
if __name__=='__main__':
    for k in GENERIC:check(Path(sys.argv[1])/f'angle_k_{k}.plan',k)
