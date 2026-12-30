# SPDX-License-Identifier: Apache-2.0
"""A non-CRT S3 experiment. Compute the two negative Laurent tails of a Bezout solve.
The split by PUBLICLY OBSERVED DEGREE HERE is a word oracle for testing only.
It is not credited as a coherent branch. Costs are a disqualifying screen on a specified program.
"""
from core import *
def split(y,b):
    # y shape rows,length,batch. b shape length,batch and nonzero leading term
    r=y.copy();m=len(b)-1
    assert b[-1].all() and r.shape[1]>=m
    for j in range(r.shape[1]-1,m-1,-1):
        r[:,j]=mul(r[:,j],I[b[-1]])
        if m:r[:,j-m:j]^=mul(b[:m],r[:,j,None])
    return r[:,m:],r[:,:m]
def combine(h,v,b):
    r=np.zeros((h.shape[0],h.shape[1]+len(b)-1,h.shape[2]),np.int32)
    r[:,:v.shape[1]]=v
    for i in range(h.shape[1]):r[:,i:i+len(b)]^=mul(b,h[:,i,None])
    return r
def tails(a,b,hh,fshort,reverse=False):
    """Right-aligned triangular transform from quotient h to last d moments, or its inverse."""
    n=len(a)-1;m=len(b)-1;d=n-m
    f=np.zeros((2,n,a.shape[1]),np.int32);f[:,:m]=fshort
    if not reverse:
        # High d terms of h*b equal the high d terms of Y. Divide this by a at infinity.
        h=hh[:,::-1];rho=np.zeros_like(h)
        for j in range(d):
            z=mul(h[:,j],b[-1])
            for i in range(1,min(m,j)+1):z^=mul(b[-1-i],h[:,j-i])
            for i in range(1,j+1):z^=mul(a[-1-i],rho[:,j-i])
            rho[:,j]=mul(z,I[a[-1]])
            t=rho[:,j].copy()
            if m:t^=np.bitwise_xor.reduce(mul(b[:-1],f[:,j:m+j]),axis=1)
            f[:,m+j]=mul(t,I[b[-1]])
        return f
    f[:,m:]=hh
    h=np.zeros_like(hh);rho=np.zeros_like(hh)
    for j in range(d):
        rho[:,j]=np.bitwise_xor.reduce(mul(b,f[:,j:m+j+1]),axis=1)
        z=mul(a[-1],rho[:,j])
        for i in range(1,j+1):z^=mul(a[-1-i],rho[:,j-i])
        for i in range(1,min(m,j)+1):z^=mul(b[-1-i],h[:,j-i])
        h[:,j]=mul(z,I[b[-1]])
    return h[:,::-1]
def visit(a,binp,y,counts,jsizes,rev=False):
    n=len(a)-1;assert len(binp)==n and a[-1].all()
    assert y.shape==(2,n,a.shape[1])
    deg=degree(binp)
    assert np.min(deg)>=0,'gcd is not constant or input singular'
    result=np.empty_like(y)
    for m in np.unique(deg):
        m=int(m);d=n-m;idx=deg==m
        # Avoid slicing the entire batch for an ordinary step.
        key=idx if not idx.all() else slice(None)
        x,b,z=a[:,key],binp[:m+1,key],y[:,:,key]
        if not rev:
            counts[n,d]+=b.shape[1]
            if d>1:jsizes[key]+=d-1
        q,c=split(x[None],b)
        assert np.array_equal(combine(q,c,b)[0],x)
        if rev:
            h=tails(x,b,z[:,m:],z[:,:m],True)
            rest=visit(b,c[0],z[:,:m],counts,None,True) if m else z[:,:0]
            result[:,:,key]=combine(h,rest,b)
        else:
            h,yr=split(z,b)
            fshort=visit(b,c[0],yr,counts,jsizes if isinstance(key,slice) else (short:=jsizes[key]),False) if m else yr
            if m and not isinstance(key,slice):jsizes[key]=short
            result[:,:,key]=tails(x,b,h,fshort)
    return result
def positive(a,f):
    # f[0],...,f[n-1] multiply X^-1,...,X^-n
    n=len(a)-1
    return np.array([np.bitwise_xor.reduce(mul(a[i+1:],f[:n-i]),axis=0) for i in range(n)])
def encode(a,b0,h,f):
    # W=(L F)_+ with the last coefficient of the negative tail handled separately.
    n=len(a)-1
    w=np.zeros((2*n+1,a.shape[1]),np.int32)
    for j in range(2):
        w[j:2*n:2]^=positive(b0,f[j])
        w[1+j:2*n+1:2]^=positive(a,f[j])
    w[0]^=h
    return w
def decode(a,b0,w):
    n=len(a)-1
    # Terms of strictly positive degree of W, in reverse order.
    locator=stress.flat(b0,a)[::-1]
    f=np.zeros((2*n,a.shape[1]),np.int32)
    for j in range(2*n):
        t=w[-1-j].copy()
        if j:t^=np.bitwise_xor.reduce(mul(locator[1:j+1],f[:j][::-1]),axis=0)
        f[j]=mul(t,I[locator[0]])
    h=w[0]^np.bitwise_xor.reduce(mul(b0[1:],f[1::2]),axis=0)
    return h,np.array([f[1::2],f[::2]])
def rows(x):
    D,N=x[:,:36].T.astype(np.int32),x[:,36:].T.astype(np.int32)
    a,b0=S[D[1::2]],S[D[::2]]
    gamma=mul(b0[-1],I[a[-1]])
    h=mul(S[N[-1]],I[a[-1]])
    b=(b0^mul(a,gamma))[:-1]
    y=np.array([(S[N[::2]]^mul(h,a))[:-1],S[N[1::2]]])
    return D,N,a,b0,gamma,h,b,y
def check(x,state,counts,hh):
    D,N,a,b0,g,h,b,y=rows(x);jumps=np.zeros(len(x),np.int32)
    f=visit(a,b,y,counts,jumps)
    hh.update(map(int,jumps))
    for j in range(2):
        v=positive(a,f[j]);u=positive(b0^mul(g,a),f[j])
        assert np.array_equal(plus(prod(a,u),prod(b,v)),plus(y[j],np.zeros((34,1),np.int32)))
    w=encode(a,b0,h,f)
    hr,fr=decode(a,b0,w)
    assert np.array_equal(hr,h) and np.array_equal(fr,f)
    yr=visit(a,b,fr,counts,None,True)
    retN=np.empty_like(N);retN[::2]=sq(np.vstack((yr[0],np.zeros((1,len(x)),np.int32)))^mul(a,hr))
    retN[1::2]=sq(yr[1])
    assert np.array_equal(retN,N) and np.array_equal(np.vstack((D,retN)).T,x)
    raw=sq(w)
    Dmono=mul(D,I[D[-1]])
    rem=stress.divide(plus(prod(lift(D[1::2]),raw),N),Dmono)[1]
    assert not rem.any()
    # Existing Chien scaling is not silently discarded. P^2 maps the raw answer back to #76.
    k76=stress.divide(prod(raw,lift(sq(K76()))),Dmono)[1]
    state.update(k76.T.astype(np.uint16).tobytes())
    return raw.T.astype(np.uint16),jumps
def directed():
    rng=np.random.default_rng(998211)
    stats=collections.Counter()
    for d in range(1,18):
        # A first quotient of every legal degree. The remainder is the constant 1.
        n=17;m=17-d
        a=np.zeros((n+1,36),np.int32)
        b=np.zeros((n,36),np.int32);b[:m+1]=rng.integers(1,4096,size=(m+1,36))
        a[d:d+m+1]=b[:m+1];a[0]^=1
        y=np.zeros((2,n,36),np.int32)
        for j in range(34):y[j//17,j%17,j]=1
        y[:,:,-2:]=rng.integers(0,4096,size=(2,n,2))
        jumps=np.zeros(36,np.int32)
        f=visit(a,b,y,stats,jumps)
        for j in range(2):
            u=positive(np.vstack([b,np.zeros((1,36),np.int32)]),f[j]);v=positive(a,f[j])
            assert np.array_equal(plus(prod(a,u),prod(b,v)),plus(y[j],np.zeros((34,1),np.int32)))
        assert np.array_equal(visit(a,b,f,stats,None,True),y)
    return 17*36
def price(n=17):
    # Program with separate, unnormalised quotient, two RHS blocks, explicit leading scaling.
    # A leading division or product is charged only ONE scalar product, ignoring inversion.
    # For d=1 the tail update f[m]=(h/a[n]+sum_(i<m)b[i]f[i])/b[m].
    s=n*(n-1)//2
    b=dict(locator_sweeps=4*s,remainders_two_rhs=4*s,tail_dots_two_rhs=4*s,
        quotient_top_pairs=8*n,quotient_rhs=4*n,moment_boundary_scales=8*n)
    # Omit the separate inner q1*b[m-1], all inverse preparation, encoding, flags, cleanup.
    t=sum(b.values())*42
    assert t==82824
    return dict(model="Separate scalar tariff 42T, active normal branch throughout, reuse inside a multiplication permitted. No general bound.",products=b,
        subtotal_T=t,price_at_global_Q889_B=score(889,t+FRONT+COST),min_excess_T_at_889=t-limits(889)['S3'],
        ignored="all inverses beyond one product per application, q1 correction, packing, leading shears, coherent jumps, garbage, phases",
        if_only_regular_transitions_T_without_scales=12*s*42,
        physical_Q=None,charged_T=None,net_saving=None,build=False)
def main():
    x=data();n=len(x)-14;shaout=hashlib.sha256();raw=hashlib.sha256()
    tables=[collections.Counter(),collections.Counter()];hs=[collections.Counter(),collections.Counter()]
    bad=[]
    for i,b in batches(x):
        j=int(i>=n);out,jumps=check(b,shaout,tables[j],hs[j]);raw.update(out.tobytes())
        if len(bad)<5:bad.extend((i+np.flatnonzero(jumps))[:5-len(bad)].tolist())
        if not i or j:print('VERIFIED alternative S3',i+len(b),hs,flush=True)
    directed_cases=directed()
    if '--fast' not in sys.argv:assert shaout.hexdigest()==old['VERIFIED']['local_sample']['S3_output_sha256']
    print('VERIFIED round trip, original chart digest',shaout.hexdigest(),'directed',directed_cases,flush=True)
    print('PROJECTED separate program',price()['subtotal_T'],flush=True)
    store('euclid17',dict(VERIFIED=dict(scope="Classical algebra, variable-degree split as test only. No oblivious program or full gate simulation.",
        weighted=n,historical=14,word_inverse_errors=0,modular_errors=0,failures=0,
        raw_K_sha256=raw.hexdigest(),original_chart_K_sha256=shaout.hexdigest(),sha_input=sha(x),
        cases_by_missing_pivots=hs,first_unbalanced_indices=bad,first_step_and_jump_counts=[{f'{i}/{d}':v for (i,d),v in sorted(t.items())} for t in tables],
        directed=directed_cases,all_first_degrees=list(range(1,18))),PROJECTED=price()))
if __name__=='__main__':main()
