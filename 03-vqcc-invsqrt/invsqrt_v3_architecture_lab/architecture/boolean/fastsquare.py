"""High columns of the quadratic law. Split the exact diagonal and
off-diagonal terms; only the lowest five or six inputs see a rounding table.
"""
from fastlogic import *
from decode import conditional_step,compose_chi

def cond_add(c,q,src,dst):
    if not dst or not src:return
    if len(src)<len(dst):
        pad=dirty(c,src+dst+[q],len(dst)-len(src))
        cond_add(c,q,src+pad,dst)
        c.flip(dst[len(src):])
        cond_add(c,q,pad,dst[len(src):])
        c.flip(dst[len(src):])
        return
    n=len(dst)
    for i in range(n):c.cx(src[i],dst[i])
    for i in reversed(range(1,n)):c.cx(src[i-1],src[i])
    for i in range(n-1):c.ccx(src[i],dst[i],src[i+1])
    for i in reversed(range(n)):
        c.ccx(q,src[i],dst[i])
        if i:c.ccx(src[i-1],dst[i-1],src[i])
    for i in range(1,n):c.cx(src[i-1],src[i])
    for i in range(n):c.cx(src[i],dst[i])

def inc(c,w,t):
    # Controlled increment with a carry-in; reserve clean carries when
    # available and cancel a borrowed high source otherwise.
    if not w:return
    if len(w)<=4:
        add_constant(c,w,1,t)
        return
    if len(c.free)>=len(w)-1:
        NW.hybrid_add(c,[],w,t,{},len(c.free))
        return
    add_ctrl(c,t,w)

def small_lookup(c,src,tgt,table1,size):
    hi=min(len(tgt),int(np.max(table1)).bit_length())
    while hi:
        w=min(size,len(c.free),hi)
        assert w>0
        low=hi-w
        data=(table1>>low)&((1<<w)-1)
        if np.any(data):
            if low==len(tgt)-1:xor_fn(c,src,tgt[low:],data)
            else:
                work=c.alloc(w)
                at=cut(c)
                xor_fn(c,src,work,data)
                undo=back(c,at)
                if w==1:inc(c,tgt[low:],work[0])
                else:lean_add(c,work,tgt[low:])
                c.ops.extend(undo)
                c.free_(work)
        hi=low

def split_square(c,m,word,den=128,limit=2):
    # A=2^k H+L. Round(3(2A+1)^2/den) is exactly
    # floor((3 L(L+1) + 2^(k-1))/2^k) + 3H(2L+1)+3*2^k*H^2.
    k={128:5,256:6}[den]
    folded(c,m)
    x=np.arange(1<<k,dtype=np.int64)
    values=(3*x*(x+1)+(1<<(k-1)))>>k
    small_lookup(c,m[:k],word,values,limit)
    h=m[k:7]
    for j,w in enumerate(h):
        cond_add(c,w,m[:k],word[j+1:])
        cond_add(c,w,m[:k],word[j+2:])
    # Two short shifts insert 3H without a separate product.
    lean_add(c,h,word)
    lean_add(c,h,word[1:])
    if len(h)==2:
        # 3h^2 = 3h0 + 12h1 + 12h0 h1
        add_constant(c,word[k:],3,h[0])
        add_constant(c,word[k:],12,h[1])
        conditional_step(c,h,3,word[k:],12)
    else:add_constant(c,word[k:],3,h[0])
    # At magnitude 128 the seven low bits are zero.
    add_constant(c,word,(3*257*257+den//2)//den,m[7])
    folded(c,m)

def greedy_square(c,m,word,den=128,limit=2):
    choices=[]
    saved=c.free[:];pk=c.peak;nm=c.tags[-1][1];stage=c.stage_peaks[nm]
    for func in [split_square,square]:
        for width in range(1,min(6,len(saved))+1):
            at=cut(c)
            func(c,m,word,den,width)
            seq=c.ops[at:];del c.ops[at:]
            choices.append((price(c,seq),len(seq),seq,c.peak,c.stage_peaks[nm]))
            assert set(c.free)==set(saved)
            c.free=saved[:];c.peak=pk;c.stage_peaks[nm]=stage
    _,_,best,c.peak,c.stage_peaks[nm]=min(choices,key=lambda a:a[:2])
    c.ops.extend(best)

def fast_recovery(cap=36):
    import decode
    v=decode.vector
    f=decode.square
    try:
        decode.vector=vector_fast
        decode.square=greedy_square
        return decode.recovery(cap)
    finally:
        decode.vector=v;decode.square=f

def optimized(cap=36):
    return qshift(cap,squarer=greedy_square)

if __name__=='__main__':
    from shift import check_shift
    from decode import check_decoder
    x=next(test_batches(False))
    for cap in (36,39,42):
        c=optimized(cap);d=fast_recovery(cap)
        print(cap,c.summary(),d.summary(),flush=True)
        check_shift(c,x);check_decoder(d,x)

