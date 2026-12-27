"""DD6 repair. Three low quotient bits are a reversible residue code
for a single nearest division. Exact gate count to rematerialize (one call).
Also give a smaller all-d exact d-assisted partial inverse of the rounded HO,
using d only at globally ambiguous steps of U>>1."""
from xag import *
from lift import cubic,intervals,cost
from collections import Counter
def graph(depth):
    # signs of (2*base + 2^(j+1) - 1)*d^2 mod 2^(18+j)
    g=Graph(6+20-depth)
    d=[1]+g.ins[:6]+[1];p=[0]*depth+g.ins[6:]
    sq=g.mul(d,d,16,square=True)
    for j in reversed(range(depth)):
        w=18+j
        a=[1]*(j+1)+[0]+p[j+1:]
        p[j]=g.mul(a,sq,w)[-1]
    return g,p[:depth]
def codec():
    charges={};programs=[]
    for b in range(1,4):
        g,bits=graph(b)
        charges[b]=g.budget(bits,b+4)
        programs.append((g,bits))
    misses=Counter()
    for x in chunks(65536):
        n,k=norm(x)
        d=2*np.array([math.isqrt(r)>>4 for r in n.tolist()],I)+1
        p=(((64*d*d-n)<<19)+(d*d>>1))//(d*d)
        for j in range(4):
            res=((p>>(j+1)<<(j+2))+(1<<(j+1))-1)*d*d
            misses[j]+=int((((res>>(17+j))^ (p>>j))&1).sum())
        # Depth three contains all smaller depth steps, with the same recovered bits
        g,bits=programs[-1]
        replay(g,[(d>>1,6),(p>>3,17)],bits,p)
    return dict(rematerialize=charges,bit_failures=misses,depth3_full_replay=N)
def improve_d():
    # U=2p+C3-1; L=U>>1 increases by 0,1,2. For every attainable L
    # a shared table returns U[0] for the first p. Only duplicate addresses
    # need d. On those ((2p+1)*d^2 mod 2^18)[17] selects the second p.
    p=np.arange(-524287,518209,dtype=I)
    y=p*2+cubic(p)-1
    v=(y>>1)+(1<<19)
    z=np.r_[True,v[:-1]!=v[1:]]
    lo=p[~z]-1; dup=v[~z]
    assert np.all(np.diff(dup)>0)
    assert np.all(y[~z]&1)
    ordv=v[z];bit=y[z]&1
    ids=np.flatnonzero(np.diff(bit,prepend=0,append=0))
    left=ordv[ids[::2]];right=np.append(ordv,1<<20)[ids[1::2]]
    cubes=intervals(left,right,20)
    # Choose don't-care d values inside each duplicate fiber to cheaply
    # separate the second p from the first with a parity of divisor bits.
    # Solve affine first. Fall back to the full minterm at positive d.
    dy=np.arange(129,256,2,dtype=I)
    cos=np.arange(64)[:,None]&np.arange(64)[None,:]
    parity=np.bitwise_count(cos.astype(np.uint8))&1
    tab=np.vstack([parity,1-parity])
    hist=Counter(); pos=set();extra=Counter()
    outbit=np.zeros((len(dup),64),np.uint8)
    for i,a in enumerate(lo):
        e=((a*dy*dy+(1<<18))&524287)-(1<<18)
        t=2*e+dy*dy
        yes=np.abs(e+dy*dy)<=dy*dy//2
        no=np.abs(e)<=dy*dy//2
        assert not np.any(yes&no) and np.all((t<0)[yes|no]==yes[yes|no])
        ok=np.flatnonzero(np.all(tab[:,yes|no]==yes[yes|no],axis=1))
        if not yes.any():hist['zero']+=1
        elif len(ok):
            u=int(ok[0]);outbit[i]=tab[u]
            if u==64:hist['one']+=1;extra[20]+=1
            else:hist['affine']+=1;extra[21]+=1
        else:
            hist['fallback']+=1;outbit[i]=yes;extra[26]+=int(yes.sum())
    # exact all-mantissa replay of both the base lookup and its corrections
    ntested=0
    for i,d in enumerate(dy):
        xs=np.arange((8*d-8)**2,(8*d+8)**2,dtype=I)
        p0=(((64*d*d-xs)<<19)+(d*d>>1))//(d*d)
        U0=2*p0+cubic(p0)-1
        V=(U0>>1)+(1<<19)
        g=np.searchsorted(np.sort(np.r_[left,right]),V,side='right')&1
        z=np.searchsorted(dup,V).clip(0,len(dup)-1)
        g^=(dup[z]==V)&outbit[z,i]
        assert np.all(g==(U0&1))
        ntested+=len(xs)
    both=cubes+extra
    return dict(ambiguities=len(dup),types=hist,base=cost(cubes),extra=cost(extra),both=cost(both),tested=ntested,failures=0)
if __name__=='__main__':
    data=codec()
    data['rounded_assist']=improve_d()
    print(data)
    dump('lowtag',data,[HERE/'lift.py',HERE/'xag.py'])
