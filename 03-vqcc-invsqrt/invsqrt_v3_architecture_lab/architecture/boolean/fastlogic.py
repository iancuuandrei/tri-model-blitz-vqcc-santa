"""Space-aware Bernoulli controls. Borrow the already-tested literals of
a guard inside its active branch. Use ordinary CCX pairs on those literals,
never a measurement-based erase of a conditionally clean bit.
"""
from emit import *

def paths(t,fn,w):
    if isinstance(t,int):return int(fn(t,0))&((1<<w)-1)
    k,a,b=t
    l=paths(a,fn,w);h=paths(b,fn,w)
    if l==h:return l
    return (k,l,h)

def reduce_masks(t):
    # XOR a free constant at every root. Minimize nonzero fanouts
    # inside the conditionally clean subtrees.
    @lru_cache(None)
    def choices(tt):
        if isinstance(tt,int):return {tt}
        return choices(tt[1])|choices(tt[2])
    @lru_cache(None)
    def cost(tt,base):
        if isinstance(tt,int):return (int(tt!=base),tt^base)
        _,l,r=tt
        possible=choices(tt)|{base}
        opt=None
        for d in possible:
            n1,t1=cost(l,d);n2,t2=cost(r,d)
            n=n1+n2+int(d!=base)
            if opt is None or n<opt[0]:opt=(n,(tt[0],d^base,t1,t2))
        return opt
    result=cost(t,0)[1]
    choices.cache_clear();cost.cache_clear()
    return result

def vector_fast(c,controls,dst,fn,low=(),root=None):
    if low:return vector(c,controls,dst,fn,low,root)
    if root is None:root=read(HOME/'logic.json')['binary_tree']
    t=paths(root,fn,len(dst))
    memo={}
    def depth(k):
        if isinstance(k,int):return 0
        if k not in memo:memo[k]=1+max(depth(k[1]),depth(k[2]))
        return memo[k]
    def out(v,cs):
        if v:
            if len(cs)<=1:
                if not cs:xor_constant(c,dst,v)
                else:
                    for j,q in enumerate(dst):
                        if (v>>j)&1:c.cx(cs[0],q)
            else:ccx_vec(c,cs,[q for j,q in enumerate(dst) if (v>>j)&1])
    def condition(k,g,seq,lent):
        # g is the true guard. Bits in lent are zero only when g=1.
        if isinstance(k,int):
            out(k,[g]+seq)
            return
        i,L,H=k
        x=controls[i]
        if seq and lent:
            t=lent[-1]
            p=seq[0]
            c.ccx(x,p,t)
            condition(H,g,[t],lent[:-1])
            c.cx(p,t)
            condition(L,g,[t],lent[:-1])
            c.cx(p,t)
            c.ccx(x,p,t)
        else:
            c.x(x);condition(L,g,seq+[x],lent);c.x(x)
            condition(H,g,seq+[x],lent)
    def fallback(k,seq):
        if isinstance(k,int):out(k,seq);return
        i,L,H=k
        x=controls[i]
        c.x(x);fallback(L,seq+[x]);c.x(x)
        fallback(H,seq+[x])
    def cutover(k,seq,borrow):
        # Last clean slot. Form one genuine guard for a branch. It
        # makes tested literals available when its value is one.
        if isinstance(k,int) or depth(k)<=1:
            fallback(k,seq);return
        if len(seq)>=2 and len(borrow)+1>=min(6,depth(k)):
            t=c.alloc()[0]
            at=cut(c);ctr(c,seq,t)
            undo=back(c,at)
            c.flip(borrow);condition(k,t,[],borrow);c.flip(borrow)
            c.ops.extend(undo);c.free_([t])
        else:
            i,L,H=k;x=controls[i]
            c.x(x);cutover(L,seq+[x],borrow+[x]);c.x(x)
            cutover(H,seq+[x],borrow+[x])
    def traverse(k,p,borrow):
        if isinstance(k,int):out(k,[] if p is None else [p]);return
        i,L,H=k;x=controls[i]
        if p is None:
            c.x(x);traverse(L,x,[x]);c.x(x)
            traverse(H,x,[x]);return
        if not c.free:fallback(k,[p]);return
        if len(c.free)==1 and depth(k)>2 and len(borrow)<4:
            cutover(k,[p],borrow);return
        t=c.and_compute(p,x)
        if c.free:
            traverse(H,t,borrow+[x])
            c.cx(p,t);c.x(x)
            traverse(L,t,borrow+[x])
            c.x(x);c.cx(p,t)
        else:
            # Ancestor and current literals are one in the true branch.
            lent=borrow+[x]
            c.flip(lent);condition(H,t,[],lent);c.flip(lent)
            c.cx(p,t);c.x(x)
            c.flip(lent);condition(L,t,[],lent);c.flip(lent)
            c.x(x);c.cx(p,t)
        c.and_erase(p,x,t)
    traverse(t,None,[])

def lean_add(c,src,tgt,cin=None):
    if len(tgt)<=1:
        if tgt:c.xor(tgt[0],src[0] if src else None,cin)
        return
    if NW.cuccaro_need(src,tgt,cin)<=len(c.free):
        NW.hybrid_add(c,src,tgt,cin,{},len(c.free))
    elif cin is None:add0(c,src,tgt)
    else:
        add0(c,src,tgt)
        add_ctrl(c,cin,tgt)

def qshift(cap=36,limit=1,vec=vector_fast,squarer=square):
    from gates9 import head9
    _,m,r=head9()
    c=blank(cap,[q for q in reversed(range(cap)) if q not in V+F+r+m],'ADDRESS')
    # y=(a-1)/2. Since a=8g-(2m+1)d, y[0:2] is just
    # ~(m XOR q) mod 4. Put the two high controls on these very wires.
    c.x(r[0]);c.free_([r[0]])
    y=r[1:]
    for i in range(2):c.xor(y[i],ONE,m[i],V[i])
    low=c.alloc(3)
    c.tag('LOW_AND_CARRY')
    at=cut(c)
    controls=addr(c,m,y[4:])
    undo=back(c,at)
    vec(c,controls,low+y[:2],lambda t,_:12-t)
    c.ops.extend(undo)
    c.tag('TRANSLATE')
    s=m[8]
    flipby(c,s,y[2:])
    y+=c.alloc(1)
    c.cx(y[-2],y[-1])
    # Add the old folded low pair, then subtract the carry bias.
    for i in range(2):c.xor(m[i],V[i],s,ONE)
    add0(c,m[:2],y)
    for i in range(2):c.xor(m[i],V[i],s,ONE)
    add_constant(c,y,-1)
    v=low+y
    c.tag('HIGH_COLUMNS')
    flipby(c,s,v)
    add_ctrl(c,s,v)
    add0(c,V,v[3:])
    add_constant(c,v,1028)
    c.flip(v)
    squarer(c,m,v,128,limit)
    c.flip(v)
    permute(c,m+v,M+list(range(1,14)))
    assert set(c.free)==set([0]+list(range(34,cap)))
    return c

