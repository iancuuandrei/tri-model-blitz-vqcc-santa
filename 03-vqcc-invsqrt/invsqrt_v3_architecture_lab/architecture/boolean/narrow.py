"""Compile the same selected Boolean functions with bounded workspace."""
from fastsquare import *
from support import xag,cost_partition

def smart_add(c,src,w,cin=None):
    if not w:return
    src=list(src)
    if len(w)<=2:
        plus(c,src,w,cin);return
    f=len(c.free)
    if f>=2 and NW.plan(len(w)-2,f)[0] is not None:
        plus(c,src,w,cin)
    elif cin is None:lean_add(c,src,w)
    else:
        lean_add(c,src,w)
        inc(c,w,cin)

def lookup_add(c,m,dst,nums,edge,offset,length,lo):
    word=dst[offset:]
    targets=c.alloc(length)
    at=cut(c)
    sub=(nums>>offset)&((1<<length)-1)
    def write():
        xag(c,m[:7],targets,sub,lo=lo)
        for i,z in enumerate(targets):
            if (edge>>(offset+i))&1:c.cx(m[7],z)
    def release():
        for i,z in enumerate(targets):
            if (edge>>(offset+i))&1:c.cx(m[7],z)
        xag(c,m[:7],targets,sub,release=True,lo=lo)
    write()
    debts=NW.fwd(c,targets,word,None)
    release()
    def reverse():
        write()
        c.flip(word)
        NW.game_add(c,targets,word,None,debts,len(c.free))
        c.flip(word)
        release()
    c.install(at,reverse)
    c.free_(targets)

def streamed_square(c,m,word):
    # Choose the cheapest contiguous partition for the available bank.
    folded(c,m)
    x=2*np.arange(128,dtype=np.int64)+1
    nums=(3*x*x+64)>>7
    edge=(3*257*257+64)>>7
    spare=len(c.free)
    full=11
    @lru_cache(None)
    def cost(offset,length):
        fee=np.inf;how=None
        f=spare-length
        extra=len(word)-offset-2
        if f<2 or NW.plan(extra,f)[0] is None:return fee,how
        for l in range(1,8):
            if cost_partition(7,l)>f:continue
            local=blank(c.cap,c.free,'TEST')
            lookup_add(local,m,word,nums,edge,offset,length,l)
            value=price(local)+price(local,local.rev(local.ops))
            if value<fee:fee=value;how=l
        return fee,how
    @lru_cache(None)
    def plan(off):
        if off==full:return 0,[]
        best=(np.inf,[])
        for length in range(1,full-off+1):
            fee,lo=cost(off,length)
            if lo is None:continue
            rest,which=plan(off+length)
            if fee+rest<best[0]:best=(fee+rest,[(off,length,lo)]+which)
        return best
    fee,partition=plan(0)
    if partition:
        for i,n,l in reversed(partition):lookup_add(c,m,word,nums,edge,i,n,l)
    folded(c,m)
    if not partition:greedy_square(c,m,word)
    c.partition=partition

def column_shift(cap=36):
    _,m,r=head9()
    c=blank(cap,[q for q in reversed(range(cap)) if q not in V+F+r+m],'ADDRESS')
    c.x(r[0]);c.free_([r[0]])
    y=r[1:]
    for i in range(2):c.xor(y[i],ONE,m[i],V[i])
    low=c.alloc(3)
    c.tag('LOW_AND_CARRY')
    at=cut(c)
    controls=addr(c,m,y[4:])
    undo=back(c,at)
    vector_fast(c,controls,low+y[:2],lambda t,_:12-t)
    c.ops.extend(undo)
    c.tag('TRANSLATE')
    s=m[8]
    flipby(c,s,y[2:])
    y+=c.alloc(1)
    c.cx(y[-2],y[-1])
    # Original two digits give a signed correction u-1=2u1-(1-u0).
    # Fuse both with one signed add. If u=0, all high bits are ones.
    for i in range(2):c.xor(m[i],V[i],s,ONE)
    if len(c.free)>=4:
        c.x(m[0])
        t=c.alloc()[0]
        c.x(m[1]);c.ccx(m[0],m[1],t);c.x(m[1])
        c.cx(m[0],m[1])
        smart_add(c,[m[0],m[1]]+[t]*8,y)
        c.cx(m[0],m[1])
        c.x(m[1]);c.ccx(m[0],m[1],t);c.x(m[1])
        c.free_([t])
        c.x(m[0])
    else:
        smart_add(c,m[:2],y)
        c.flip(y);smart_add(c,[ONE],y);c.flip(y)
    for i in range(2):c.xor(m[i],V[i],s,ONE)
    v=low+y
    c.tag('LINEAR')
    flipby(c,s,v)
    if len(c.free)>=4:smart_add(c,[None,None,ONE]+V+[ONE],v,s)
    else:
        inc(c,v,s)
        smart_add(c,[ONE]+V+[ONE],v[2:])
    c.tag('CURVATURE')
    c.flip(v)
    streamed_square(c,m,v)
    c.flip(v)
    permute(c,m+v,M+list(range(1,14)))
    assert set(c.free)==set([0]+list(range(34,cap)))
    return c

if __name__=='__main__':
    from shift import check_shift
    x=next(test_batches(False))
    for cap in (36,39,41,43,45,46,47,48,49,50,51,52,54,56,57):
        c=column_shift(cap)
        fee=price(c)+price(c,c.rev(c.ops))
        print(cap,c.peak,fee,round(cap*(1543.458135+fee)),c.partition,flush=True)
        check_shift(c,x)

