from bank import *
def sim(H=146,C=74,D=252,L=10,method=0,seed=5):
    rng=Random(seed);future=[rng.getrandbits(H)for i in range(D)]
    q={};s=0
    for j in range(C):
        f=span(q.values())
        r=max(1,H-3*j-L)
        if method==0:r=max(C-j,H-3*j-L)
        if method==1:r=max(1,H-2*j-L)
        if method==2:r=max(1,H-3*j-L)
        if method==3:r=H if j<17 else 74-j+17
        space=[]
        for i,v in enumerate(future):
            if add(f,v,0)==None:space.append(v)
            if len(space)==r:break
        q[j]=mul(rng.randint(1,(1<<len(space))-1),space)
    def consume(k):
        nonlocal s
        if solve(span(q.values()),future[k]) is not None:return 0
        q[C]=future[k]
        phi=choose_phi(q.values(),future[k:],[],H)
        hits=[j for j,x in q.items()if (x&phi).bit_count()&1]
        m=q.pop(hits[0])
        for h in hits[1:]:q[h]^=m
        q[hits[0]]=q.pop(C)
        return 1
    prof=[consume(k)for k in range(D)]
    print(method,L,sum(prof)+C,' '.join(str(sum(prof[j:j+16]))for j in range(0,D,16)))
if __name__=='__main__':
    for i in [3,0,1,2]:
        for j in [5,14,23]:sim(method=i,L=j)
