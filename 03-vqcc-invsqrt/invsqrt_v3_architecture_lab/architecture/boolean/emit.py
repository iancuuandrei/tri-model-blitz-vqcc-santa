"""Compile shared Boolean cubes into temporary ANDs and borrowed-wire CCXs."""
from synthesis import *
from primitives import anf

def folded(c,m):
    # z=2m+1. If m<0, ~(m) is the unsigned magnitude index.
    for q in m[:-1]:c.cx(m[-1],q)

def addr(c,m,high):
    # high carries the signed coarse address of the original residual
    # (or that address shifted into an adjacent cell).
    folded(c,m)
    for q in m[2:7]:c.cx(m[7],q)
    c.x(high[4])
    if len(high)>5:
        # Saturate to 0 or 31 on a one-cell overflow. The low five
        # address bits are inverted when the two sign bits disagree.
        c.cx(high[4],high[5]);c.x(high[5])
        for q in high[:5]:c.cx(high[5],q)
    return V[3:]+high[:5]+m[2:7]

def terms(tree,values):
    # An output mask may depend on up to three additional low variables.
    # Return a list of shared product controls and an XOR truth vector.
    def walk(t,cs):
        if isinstance(t,int):
            v=values(t)
            return [(cs,v)] if any(v) else []
        k,l,h=t
        return walk(l,cs+[(k,0)])+walk(h,cs+[(k,1)])
    return walk(tree,[])

def literal(c,controls,targets,low,values):
    # When all outputs are a constant XOR vector, one product serves
    # the whole vector. Expand the small remaining truth function in ANF.
    if not any(values):return
    rows=[]
    for z,mask in enumerate(anf(values)):
        if mask:
            dst=[q for i,q in enumerate(targets) if (mask>>i)&1]
            if dst:rows.append(([w for i,w in enumerate(low) if z>>i&1],dst))
    if not rows:return
    def write(prefix):
        for extra,dst in rows:ccx_vec(c,prefix+extra,dst)
    if len(rows)==1 or len(controls)<3:
        write(controls)
    elif c.free:
        a=c.alloc()[0]
        at=cut(c)
        ctr(c,controls,a)
        back0=back(c,at)
        write([a]);c.ops.extend(back0);c.free_([a])
    else:
        bank=dirty(c,controls+targets+low,1)[0]
        for _ in range(2):
            ctr(c,controls,bank)
            write([bank])

def cubes(c,cs,targets,low,leaves):
    # Factor out common control prefixes in depth-first order.
    def descend(prefix,rows):
        if not rows:return
        if not c.free or len(rows)<2 or not rows[0][0]:
            for path,pattern in rows:
                flips=[cs[k] for k,h in path if h==0]
                c.flip(flips)
                literal(c,prefix+[cs[k] for k,h in path],targets,low,pattern)
                c.flip(flips)
            return
        k=rows[0][0][0][0]
        assert all(path[0][0]==k for path,_ in rows)
        left,right=([ (path[1:],p) for path,p in rows if path[0][1]==bit] for bit in (0,1))
        v=cs[k]
        if not prefix:
            c.x(v);descend([v],left);c.x(v);descend([v],right)
        else:
            assert len(prefix)==1
            q=prefix[0]
            # q&~v = q XOR q&v. Reuse the same product for both subtrees.
            t=c.and_compute(q,v)
            descend([t],right)
            c.cx(q,t);descend([t],left);c.cx(q,t)
            c.and_erase(q,v,t)
    descend([],leaves)

def vector(c,controls,dst,fn,low=(),root=None):
    if root is None:root=read(HOME/'logic.json')['binary_tree']
    mask=(1<<len(dst))-1
    leaves=terms(root,lambda t:tuple(fn(t,i)&mask for i in range(1<<len(low))))
    cubes(c,controls,dst,list(low),leaves)

def xor_constant(c,dst,value):
    for i,w in enumerate(dst):
        if (value>>i)&1:c.x(w)
def add_constant(c,word,value,control=None):
    # Use a signed non-adjacent expansion, choosing short carries.
    n=len(word)
    x=value% (1<<n)
    for j in range(n):
        if x&1:
            neg=x&3==3 and j+1<n
            tail=word[j:]
            if neg:c.flip(tail)
            if control is None:
                for i in range(len(tail)-1,-1,-1):guard(c,tail[:i],tail[i])
            elif len(tail)<=4:
                for i in range(len(tail)-1,-1,-1):guard(c,[control]+tail[:i],tail[i])
            else:add_ctrl(c,control,tail)
            if neg:c.flip(tail)
            x+=1 if neg else -1
        x>>=1

def add_slices(c,x,word,values,limit):
    # The upper columns are processed first. No word-sized lookup result.
    bits=min(len(word),int(np.max(values)).bit_length())
    while bits:
        w=min(limit,bits,len(c.free))
        assert w>0
        pos=bits-w
        data=(values>>pos)&((1<<w)-1)
        if np.any(data):
            if bits==len(word) and w==1:
                xor_fn(c,x,word[-1:],data)
            else:
                chunk=c.alloc(w)
                at=cut(c)
                xor_fn(c,x,chunk,data)
                undo=back(c,at)
                add0(c,chunk,word[pos:])
                c.ops.extend(undo);c.free_(chunk)
        bits=pos

def square(c,m,word,den=128,limit=2):
    # Fold all legal magnitudes 0..128. At 128 only the top bit is set.
    folded(c,m)
    x=2*np.arange(128,dtype=np.int64)+1
    vals=(3*x*x+den//2)//den
    edge=(3*257*257+den//2)//den
    add_slices(c,m[:7],word,vals,limit)
    add_constant(c,word,int(edge-vals[0]),m[7])
    folded(c,m)

def conditional(c,cs,pattern,fn):
    neg=[q for j,q in enumerate(cs) if not ((pattern>>j)&1)]
    c.flip(neg)
    if c.free:
        t=c.alloc()[0]
        at=cut(c);ctr(c,cs,t)
        undo=back(c,at)
        fn(t)
        c.ops.extend(undo)
        c.free_([t])
    else:raise ValueError('no control wire')
    c.flip(neg)

def permute(c,old,new):
    # Place live words on specified wires. Complete any permutation on
    # clean wires by transpositions.
    assert len(set(old))==len(old)==len(new)==len(set(new))
    pos=list(old)
    for i,target in enumerate(new):
        q=pos[i]
        if q==target:continue
        if target in pos:pos[pos.index(target)]=q
        else:c.reclaim([target]);c.free_([q])
        c.swap(q,target)
        pos[i]=target
    assert pos==new

