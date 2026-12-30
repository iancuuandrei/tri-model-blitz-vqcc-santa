from netbase import *
def system(v):
    piv={}
    def red(t,s=0):
        while t and (j:=t.bit_length()) in piv:
            t^=piv[j][0];s^=piv[j][1]
        return t,s
    for i,z in enumerate(v):
        t,s=red(z,1<<i)
        if t:piv[t.bit_length()]=(t,s)
    def solve(t):
        t,s=red(t)
        if t==0:return [i for i in range(len(v)) if (s>>i)&1]
    return len(piv),solve
def model(net,n=11):
    Q=[[0]*n for _ in range(10)]
    for k in range(10):
        for i in range(n-k):Q[k][i]=1<<(k*n+i)
    st=[sum(t) for t in zip(*Q)]
    basis=st.copy()
    for a,b,v in net:
        p=0
        for k in range(10):
            if (v>>k)&1:p|=((st[a]^st[b])>>(k*n))% (1<<n)<<(k*n)
        st[a]^=p;st[b]^=p
        basis.append(p)
    return basis
if __name__=='__main__':
    v=model(nm());cnt,solve=system(v)
    print(cnt,len(v))
    for k in range(10):
        print('lead',k,solve(1<<(11*k+10-k)))
        print('addresses',[(i,solve(1<<(11*k+i))) for i in range(11-k) if solve(1<<(11*k+i))])
    for j in range(1,10):
        print('prefix',j,[(i,solve(sum(1<<(k*11+i)for k in range(j,11-i)))) for i in range(11-j) if solve(sum(1<<(k*11+i)for k in range(j,11-i)))])

