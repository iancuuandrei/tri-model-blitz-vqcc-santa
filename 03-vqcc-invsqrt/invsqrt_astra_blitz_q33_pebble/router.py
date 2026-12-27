# SPDX-License-Identifier: Apache-2.0
"""High-digit exchanges, early divisor retirement, scale decoding and phase routing."""
from core import *
from functions import *
import endpoint,scale
from mainstage import vbits
from functools import lru_cache

def high(c,reg,v,ops):
    c.flip(reg[2:])
    word=reg[2:]
    V=vbits(v)
    back=[]
    def labels():
        return {s:V[s] for s in sorted(V,reverse=True)}|{f'b{i}':word[i-1] for i in range(len(word),16,-1)}
    for flavor,j in ops:
        if flavor=='park':
            key='v'+str(j)
            w=V.pop(key)
            m=c.hmr(w);c.free_([w])
            back.append((flavor,key,w,m))
        elif flavor=='load':
            w=c.alloc()[0]
            key='b'+str(len(word)+1)
            toggle(c,w,labels(),[key],reg[:13],True)
            back.append((flavor,key,w,None))
            word.append(w)
        else:
            assert flavor=='swap'
            key='v'+str(j)
            w=V.pop(key)
            z='b'+str(len(word)+1)
            toggle(c,w,labels(),[key,z],reg[:13])
            back.append((flavor,key,w,z))
            word.append(w)
    assert len(word)==25
    def restore():
        for flavor,key,w,arg in reversed(back):
            if flavor=='park':
                c.reclaim([w])
                toggle(c,w,labels(),[key],reg[:13],True)
                c.z(w,arg)
                V[key]=w
            elif flavor=='load':
                assert word.pop()==w
                # A nonzero target cannot reuse the initial-zero scheduler.
                # Reverse the actual zero-target construction, including HMRs.
                p=len(c.ops)
                toggle(c,w,labels(),[key],reg[:13],True)
                c.ops[p:]=c.mirror(c.ops[p:])
                c.free_([w])
            else:
                assert word.pop()==w
                toggle(c,w,labels(),[key,arg],reg[:13])
                V[key]=w
        c.flip(reg[2:])
    return word,[V[k] for k in sorted(V)],restore

def simple(seq,n,rm=None):
    if rm is None:rm=max(1,n-32)
    # First fill the available clean positions. The next prefix bit and
    # divisor bit then occupy one physical location in opposite directions.
    ops=[]
    while seq<n-12:
        ops.append(('load',None));seq+=1
    while seq<25:
        ops.append(('swap',6 if seq==24 else seq-19));seq+=1
    for j in [5]+list(range(n-32,rm-1,-1)):
        if j>=rm:ops.append(('park',j))
    return ops

@lru_cache(None)
def specs(n,raw=False):
    x=np.arange(1,256,dtype=np.int64)
    k,q,P=scale.frontend(x)
    P^=np.array(scale.CODE)[k-7]
    u=2*P+scale.correction()[(P>>7)+2048]
    y,r=scale.main(q,u)
    # Leave a borrowed bit out of the support for the zero-clean case.
    post=scale.cols(y,25-int(raw))+scale.cols(q-128,n)+scale.cols(r,2)
    U=(k>=8)&(k!=9);V=(k>=8)&(k!=10)
    r1=scale.synth(post,(k>=8).astype(int))
    r2=[scale.synth([w[:63] for w in post],f[:63].astype(int)) for f in (U,V)]
    assert not any(extra for extra,_ in [r1]+r2)
    return r1,r2

def recover(c,F,word,small,rest,special=None):
    g=c.alloc()[0]
    no=not c.free
    if special is None:
        p1,p2=specs(len(small),no)
        x=word[:25-int(no)]+small+rest
    else:x,p1,p2=special
    def gate(ctl,y,p):
        if p[0] and len(c.free)<=len(p[0]):
            # Flatten any unavailable quadratic intermediates. Each
            # product phase uses the clean version of the same network.
            from functions import triangular
            products=[{w} for w in range(len(x))]
            for i,j in p[0]:products.append(products[i]|products[j])
            terms=[tuple(sorted(set().union(*(products[i] for i in term)))) for term in p[1]]
            if c.free:
                tmp=c.alloc()[0]
                mark=len(c.ops)
                triangular(c,tmp,x,terms,[j for j in range(c.cap) if j not in x and j not in c.free and j!=tmp])
                rev=c.mirror(c.ops[mark:])
                mcx(c,ctl+[tmp],y,x)
                c.ops.extend(rev);c.free_([tmp])
            else:
                for term in terms:mcx(c,ctl+[x[i] for i in term],y,x)
            return
        if c.free:
            w=scale.project(c,x,p)
            # All data lines are returned before the next projection.
            mcx(c,ctl+[w],y,word[:8])
            scale.drop(c,x,p,w)
        else:
            w=word[-1]
            assert w not in x
            for _ in range(2):
                scale.cheby(c,x,w,p)
                mcx(c,ctl+[w],y,word[:8])
    def extend():
        c.cx(g,F[2])
        for a,p in zip(F[:2],p2):gate([g],a,p)
    def finish():
        extend()
        if len(c.free)>=2+len(p1[0]):
            m=c.hmr(g);c.free_([g])
            e=scale.and3(c,F)
            tmp=scale.project(c,x,p1)
            c.cz(tmp,e,m)
            scale.drop(c,x,p1,tmp)
            scale.unand3(c,F,e)
        else:
            gate(F,g,p1);c.free_([g])
    if len(c.free)>=2+len(p1[0]):
        e=scale.and3(c,F)
        gate([e],g,p1)
        scale.unand3(c,F,e)
    else:gate(F,g,p1)
    extend()
    return F+[g],finish

def power(coeff,j):
    if j==33:return -(1<<61),True
    if j==34:return 1<<62,False
    assert 0<=j<33
    a=coeff['mask'][j]
    return (-1 if a else 1)*coeff['angles'][j],a

def turn(c,w,j,coef):
    v,inv=power(coef,j)
    if inv:c.x(w)
    c.zp(w,v)
    if inv:c.x(w)

def reflect(c,F,W):
    p=len(c.ops)
    for h,(inv,j,*other) in zip(endpoint.CENTERS,endpoint.CONTROLS):
        q=F[j]
        if inv:c.x(q)
        for k in other:c.cx(F[k],q)
        if h>=24:h-=26
        for a in range(len(W)):
            b=(h-a)%len(W)
            if a<b:c.cswap(q,W[a],W[b])
        for k in reversed(other):c.cx(F[k],q)
        if inv:c.x(q)
    return c.mirror(c.ops[p:])

def feature_tab(j,op):
    # After routing on 25 slots, the 26th slot is the implicit one.
    tab=[]
    for i in range(64):
        k,s,t=i&15,(i>>4)&1,i>>5
        a=int(k<=j)*s
        b=int(k==j+1) if k<=j+1 else t
        val={'low':a,'high':b,'top':1 if k==0 else s,'both':a^b}[op]
        tab.append(val if k<=10 else -1)
    return tuple(tab)

def masked(c,F,W,coef,rest,skip):
    undo=reflect(c,F,W)
    W=W[-5:]+W[:-5]
    t=c.alloc()[0]
    # The offset is a known Clifford paid without an arbitrary rotation.
    c.x(t);c.zp(t,1<<62);c.x(t)
    for j in range(26):
        if j in skip:continue
        if 10<=j<25:
            turn(c,W[j],j,coef);continue
        x=F+[W[j%25],W[(j+1)%25]]
        aux=rest+W[12:19]
        p=len(c.ops)
        if j<9:
            fill(c,t,x,feature_tab(j,'high'),aux)
            inv1=c.mirror(c.ops[p:])
            turn(c,t,j+26,coef)
            p=len(c.ops)
            fill(c,t,x,feature_tab(j,'low'),aux)
            undo_bit=c.mirror(c.ops[p:])+inv1
        else:
            fill(c,t,x,feature_tab(j,'top' if j==25 else 'both'),aux)
            undo_bit=c.mirror(c.ops[p:])
        turn(c,t,j,coef)
        c.ops.extend(undo_bit)
    c.cz(F[1],F[3]);c.free_([t])
    c.ops.extend(undo)

from compact_phase import packed as noaux

def render(c,F,reg,v,coef,ops=None,skip=(),method='short'):
    if ops is None:ops=simple(len(reg)-2,c.cap)
    ledger={}
    i=len(c.ops)
    def note(s):
        nonlocal i
        ledger[s]=c.toffolis_exp(c.ops[i:]);i=len(c.ops)
    word,small,close=high(c,reg,v,ops)
    note('digits')
    flags,revert=recover(c,F,word,small,reg[:2])
    note('scale')
    if method=='long':endpoint.ring(c,flags,word,coef,reg[:2])
    elif c.free:masked(c,flags,word,coef,reg[:2],skip)
    else:noaux(c,flags,word,coef,reg[:2])
    note('phase')
    revert();note('unscale')
    close();note('undigits')
    return ledger


