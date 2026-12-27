"""Replay each signed dyadic translation both ways at physical modulus.
The Boolean expansion and gate counts are checked separately in r3_ladder.
"""
from r3_numeric import *
def check(m,deg):
    A=m==4;cut=2 if A else 0;g=1 if A else 2;w=26-m
    data=load(f'd{m}')
    counts=Counter()
    for x in chunks():
        I=idx(x);z=data[I];p=z['p'].astype(np.int64);k=main_k(x,'d'+str(m))
        def F(z):
            if A:return n4(z,k,deg,2)[0]>>2
            return 2*z+((poly(z,deg)+512)>>10)-1
        res=(p&3)-2 if A else np.zeros_like(p)
        init=res.copy();old=F(p)-init
        stack=[]
        for j in range(cut,w):
            mid=((p>>(j+1))<<(j+1))+(1<<j) if j<w-1 else np.zeros_like(p)
            new=F(mid);D=old-new;lo=(1<<(j+g))-1
            sign=1^(((p^(1<<(w-1)))>>j)&1)
            nxt=((res+D)&lo)-(sign<<(j+g))
            assert np.all(nxt==res+D),(m,j,p[nxt!=res+D][:4])
            stack.append((D,sign));res=nxt;old=new
        expect=F(p)
        assert np.all(old==(-1 if not A else 0))
        assert np.all((res+old)==expect)
        if not A:assert np.all(sg(expect,21)==expect)
        for j in reversed(range(cut,w)):
            D,sign=stack.pop()
            assert np.all(sign==((res>>(j+g))&1))
            res=sg(res-D,j+g)
        assert np.array_equal(res,init)
        counts['n']+=len(x)
    return dict(n=counts['n'],sign_or_value_errors=0,reverse_errors=0,peak=peak())
if __name__=='__main__':
    out={}
    for m,deg in [(4,6),(6,3),(6,4)]:
        out[str((m,deg))]=check(m,deg)
        print(m,deg,out[str((m,deg))],flush=True)
        Path('r3_centres.json').write_text(json.dumps(out,indent=2)+'\n')
