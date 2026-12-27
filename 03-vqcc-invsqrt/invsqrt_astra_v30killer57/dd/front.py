# SPDX-License-Identifier: Apache-2.0
"""Direct signed divisions, implicit odd divisor, two-column residue reconstruction."""
from core import *

def tail(c,s,src,tgt,j,ref,rule=0,replay=False):
    if not tgt:return
    def add(a,b,z):
        if replay:
            if len(b)==1:c.xor(b[0],a[0],z)
            else:NW.game_add(c,a,b,z,{},len(c.free))
        else:plus(c,a,b,z)
    for t in tgt:c.xor(t,ONE,s)
    if rule==9 or (rule>=2 and j>=rule):
        add(src[j:],tgt,src[j-1])
    elif j<=2:
        if j==2:c.x(s)
        add(src[j:],tgt,s)
        if j==2:c.x(s)
    else:
        a,b=src[j-1],src[j-2]
        # MAJ(a,b,a XOR s XOR ref) selects a if s==ref else b.
        c.xor(s,a,ref)
        add([a]+src[j:],[b]+tgt,s)
        c.xor(s,a,ref)
        c.xor(b,s,ref)
    for t in tgt:c.xor(t,ONE,s)

def divider(c,data,v,top,frac,rows,rule=0,offset=0):
    m=len(v)
    src=[ONE]+v+[ONE]
    r=dict(enumerate(data))
    start=len(data)-1
    assert start==top+m+3
    floor=start-rows
    assert -frac<=floor<=0
    history=[]
    for t in range(top,top-rows,-1):
        a=t+m+3
        s=r[a]
        if -frac<=t<0:r[t]=c.alloc()[0]
        p=max(-frac,t)
        j=p-t
        W=[r[i] for i in range(p,a)]
        if not j:
            if t==-1 and offset:
                assert offset==1<<(frac-1)
                c.x(W[0])
                row(c,s,src,W)
            elif t<=-2 and not(t==-2 and offset):
                c.x(W[0])
                c.xor(W[1],v[0],s,ONE)
                row(c,s,src[2:],W[2:],v[0])
            elif t==-1:
                c.x(W[0])
                c.x(s)
                for w in W[1:]:c.cx(s,w)
                plus(c,src[1:],W[1:],s)
                for w in W[1:]:c.cx(s,w)
                c.x(s)
            else:row(c,s,src,W)
        else:
            if j==1:ref=s
            tail(c,s,src,W,j,ref,rule)
            history.append((s,j))
    # Exact portion ends with low bits 1 and v0 XOR last sign.
    rem=[r[i] for i in range(-frac,floor)]
    assert len(rem) in (1,2)
    c.tag(c.tags[-1][1]+'_REC')
    start_i=len(c.ops)
    marks=[c.hmr(w) for w in rem]
    def undo():
        if frac==1 and offset:pass
        else:c.x(rem[0])
        if len(rem)>1:
            if frac==2 and offset:c.xor(rem[1],ONE,v[0],r[m+3-frac])
            else:c.xor(rem[1],v[0],r[m+3-frac])
        for s,j in history:tail(c,s,src,rem,j,ref,rule,replay=True)
        for w,b in zip(rem,marks):c.z(w,b)
    c.install(start_i,undo)
    c.free_(rem)
    c.flip([r[i] for i in range(floor,start)])
    return [r[i] for i in range(floor,start+1)]

def negative_center(c,X,m):
    # Centre at d^2 * 4^(9-m) and negate in the same complemented add.
    # In the s frame the operand is B*2^lo + 1 - 2*s. B is odd.
    lo=18-2*m
    delta,v=X[:22-m],X[22-m:]
    cp=c.alloc()[0];c.cx(v[0],cp)
    c.flip(v)
    for w in delta:c.cx(v[0],w)
    plus(c,[ONE]+[cp]*(lo-1)+[v[0],cp]+v+[ONE],delta)
    for w in delta:c.cx(cp,w)
    c.xor(cp,v[0],ONE)
    c.free_([cp])

def emit(c,m,neg=1,rule=0,f1=5,f2=None,off2=0):
    X=list(range(22))
    c.tag('NORM');F=norm_root.st_norm(c,X)
    c.tag('ROOT');root.st_root(c,X,m)
    c.tag('CENTRE')
    if neg:negative_center(c,X,m)
    else:root.st_centre(c,X,m)
    delta,v=X[:22-m],X[22-m:]
    c.tag('DIV1')
    ext=c.alloc()[0];c.cx(delta[-1],ext)
    rows=25-m
    D=divider(c,delta+[ext],v,19-2*m,f1,rows,rule)
    if not neg:c.flip(D)
    c.tag('DIV2')
    P=divider(c,D,v,rows-m-3,f2 or 8-m,rows,rule,off2)
    return F,v,P

def check(m):
    from arithmetic import front
    c=Tape(29+m)
    F,v,P=emit(c,m)
    print(c.summary(),flush=True)
    s=K.Sim(9000,c.cap,seed=167)
    x=np.r_[np.arange(1,501),np.random.default_rng(42).integers(1,3133453,s.n-500)]
    k,d,a,p=front(x,m)
    s.set_word(range(22),x)
    start=s.q.copy()
    cut=next(i for i,t,n in c.tags if t=='DIV2')
    s.run(c.ops[:cut])
    for wires,truth in [(F,k),(v,d>>1),(P,a)]:
        obs=s.get_word(wires)
        bad=np.flatnonzero(obs!=(truth&((1<<len(wires))-1)))
        print('check',len(bad),list(zip(x[bad[:5]],truth[bad[:5]],s.get_word(wires,True)[bad[:5]])),flush=True)
        assert not len(bad)
    s.run(c.ops[cut:])
    obs=s.get_word(P,True)
    bad=np.flatnonzero(obs!=p)
    assert not len(bad),(len(bad),list(zip(x[bad[:5]],p[bad[:5]],obs[bad[:5]])))
    assert not s.q[c.free].any()
    s.run(c.rev(c.ops))
    assert np.array_equal(start,s.q) and not s.sign.any()
if __name__=='__main__':
    check(6);check(7)
