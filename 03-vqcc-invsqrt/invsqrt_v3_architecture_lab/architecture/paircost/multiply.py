"""Compress the high coefficient by temporarily mapping prefix I to 3I+129."""
from streaming import *

def transform(c,idx):
    # Seven carry ancillas. For 3I+1 the first two carries are both I[0].
    ext=c.alloc(2)
    word=idx+ext
    carries=c.alloc(7)
    edges=[]
    for i in range(2,9):
        x,y=word[i],word[i-1]
        z=word[0] if i==2 else carries[i-3]
        edges.append((x,y,z,carries[i-2]))
    def maj(x,y,z,t,erase=False):
        c.cx(z,x);c.cx(z,y)
        if erase:
            c.cx(z,t);c.and_erase(x,y,t,free=False)
        else:
            c.and_compute(x,y,t);c.cx(z,t)
        c.cx(z,y);c.cx(z,x)
    def toggle(i):
        if i==0:c.x(word[0])
        elif i==1:pass
        else:c.xor(word[i],word[i-1],word[0] if i==2 else carries[i-3])
    for edge in edges:maj(*edge)
    for i in range(9,-1,-1):toggle(i)
    flags=[c.hmr(w) for w in carries]
    c.free_(carries)
    def adjust():
        c.ccx(word[7],word[8],word[9]);c.cx(word[7],word[8]);c.x(word[7])
        # These two controlled translations affect exactly the exceptional
        # input ranks 50 and 106 on the 256-word image. The pivot stays free.
        for bit,diff,mask,when in [(4,48,687,39),(3,120,439,391)]:
            v=word[bit]
            for i,w in enumerate(word):
                if i!=bit and diff>>i&1:c.cx(v,w)
            terms=[w for i,w in enumerate(word) if mask>>i&1]
            neg=[w for i,w in enumerate(word) if (mask^when)>>i&1]
            c.flip(neg);product(c,terms,v,dirty(c,terms+[v],5));c.flip(neg)
            for i,w in enumerate(word):
                if i!=bit and diff>>i&1:c.cx(v,w)
    at=len(c.ops)
    adjust()
    inverse=c.mirror(c.ops[at:])
    def finish():
        c.ops.extend(inverse);c.reclaim(carries)
        toggle(0);toggle(1)
        for i,edge in enumerate(edges):
            toggle(i+2);maj(*edge);c.z(carries[i],flags[i])
        toggle(9)
        for edge in reversed(edges):maj(*edge,erase=True)
        c.free_(carries);c.free_(ext)
    return word[3:],finish

def init_g(c,P):
    idx=P[11:];k=P[7:11]
    c.tag('T_STREAM')
    frac=c.alloc(3);ext=c.alloc(4);mid=c.alloc(7)
    G=frac+P[:7]+ext
    c.pair_accumulator=G
    fields=frac+mid+ext
    c.x(P[-1])
    at=len(c.ops)
    xag(c,idx,fields,T>>1)
    c.install(at,lambda:xag(c,idx,fields,T>>1,True))
    c.tag('T_AND_ROUND')
    # The half-unit offset is 4*(1-r). Its carry can enter the middle
    # coefficient adder directly. On output, that same AND uses ~G[2].
    c.x(k[0]);cin=c.and_compute(k[0],frac[2])
    c.cx(k[0],frac[2])
    plus(c,mid,G[3:],cin)
    c.x(frac[2]);c.and_erase(k[0],frac[2],cin);c.x(frac[2]);c.x(k[0])
    return G,ext

def compact_keep(c,P):
    G,ext=init_g(c,P)
    idx=P[11:];k=P[7:11]
    c.tag('SLOPE')
    start=len(c.ops)
    sl,finish=transform(c,idx)
    # A fresh set of measurement bits is required for the reverse visit.
    # Emit a second matched transform/untransform for that visit.
    c.tag('PAIR0')
    j0=len(c.ops);add_pair(c,G,k,sl,0)
    c.tag('PAIR2')
    add_pair(c,G,k,sl,2)
    c.tag('SLOPE_DROP')
    exit_pos=len(c.ops);finish()
    end_pos=len(c.ops)
    sl2,finish2=transform(c,idx)
    mid=len(c.ops);finish2()
    assert sl2==sl
    rin=c.ops[end_pos:mid];rout=c.ops[mid:];del c.ops[end_pos:]
    # Bind inverse slices without touching the stage boundaries.
    for left,right,inv in ((exit_pos,end_pos,rin),(start,j0,rout)):
        bid=len(c.blocks);c.blocks[bid]=inv
        # Account for the two block markers when moving downstream tags.
        c.ops[left:right]=[('BBEG',bid)]+c.ops[left:right]+[('BEND',bid)]
        c.tags=[(p+2 if p>=right else p,name,num) for p,name,num in c.tags]
    c.tag('LIFT')
    c.x(P[-1]);add_mod(c,ext,P[7:])
    c.cx(P[7],ext[0])
    return [ext[0]]+P

def retained(c,P,carry_words=True):
    G,ext=init_g(c,P)
    k=P[7:11];idx=P[11:]
    c.tag('SLOPE')
    sl,_=slope(c,idx)
    for j in (0,2):
        c.tag('PAIR'+str(j))
        if carry_words:
            w=digit(c,sl,k,j,len(G))
            for q in G:c.xor(q,ONE,k[j+1])
            plus(c,w+[w[-1]]*(len(G)-len(w)),G,sl[2-j])
            for q in G:c.xor(q,ONE,k[j+1])
        else:add_pair(c,G,k,sl,j)
    c.tag('LIFT')
    c.x(P[-1]);add_mod(c,ext,P[7:])
    c.cx(P[7],ext[0])
    return [ext[0]]+P

