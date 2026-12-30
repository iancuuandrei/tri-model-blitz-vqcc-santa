"""Grouped nonlinear divider and algebraic low-residue reconstruction."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'direct'))
from stream import *
import close as impl
from columns import columns
from recovery import recover
from gates import Graph,parity,table,expand,indices,var
GROUPS=json.loads((HERE/'return_domain.json').read_text())['groups']

def bits(n,w):
    return [(n>>i)&1 for i in range(w)]

def cube_mag(g,sg,vs):
    # Share a 6-input magnitude law. The decision sign is dealt with separately.
    s=sg[:6][::-1]
    ctl=[x^s[4] for x in s[:4]]+vs[5:]
    p=np.arange(64,dtype=np.int64)
    vals=cubic((2*(p&15)+1)<<12,257+((p>>4)<<6),5,2)
    assert 0<=min(vals)<=max(vals)<8
    return table(g,ctl,vals,3)

def signed(g,x,sign,w):
    # sign ? -x : x   (mod 2^w)
    carry=sign
    result=[]
    for j in range(w):
        a=(x[j] if j<len(x) else 0)^sign
        result.append(a^carry)
        if j<w-1:carry=g.mul(a,carry)
    return result

def operands(g,i,sg,vs,encoded=None):
    s=sg[-1]
    z=[x^1 for x in sg[:-1][::-1]]
    if z:z[-1]^=1
    sh=max(2*i,0)
    w=i+17-sh
    Y=([0]*(i+6-sh)+[1]+vs+[1]+[0]*w)[:w]
    if not z:
        A=[0]*w
        B=[1,s^1]+[s]*(w-2)
    else:
        z+= [z[-1]]*w
        A=([0,0,1]+z if i>=0 else [1]+z)[:w]
        B=([1,s^1,s,s^1]+z if i>=0 else [1,s^1]+z)[:w]
    C=[0]*w
    if encoded is not None:
        C=[0]+encoded+[encoded[-1]]*(w-1-len(encoded))
    elif i==0:
        mag=cube_mag(g,sg,vs)
        C=[0]+signed(g,mag,s^sg[0],w-1)
    return list(zip(Y,A,B,C))

def grouped(g,i,sg,vs,tgt,mode='row'):
    data=operands(g,i,sg,vs)
    k=0
    incoming=[]
    for group,w in enumerate(GROUPS[5-i]):
        final=group==len(GROUPS[5-i])-1
        pending=[]
        for j in range(w):
            q=tgt[k+j]
            t=list(data[k+j])+pending
            if j<len(incoming):t.append(incoming[j])
            # x is the last addend. Delta is independent of x.
            delta=parity(t)
            g.actions.append((q,delta))
            zero_low=2 if i in (0,1,2) else 0
            x=(var(q) if k+j>=zero_low else 0)^sg[-1]^1
            if not (final and j==w-1):
                _,pending=g.column(t+[x])
        # Normalize the boundary; no carry bit can skip a handoff.
        if not final:
            incoming=g.heap([pending]+[[a] for a in incoming[w:w+2]]+[[],[]])[:3]
            g.probes.append(incoming)
        k+=w
    assert k==len(tgt)

def slope_expr(g,sg,vs):
    # 2M+Z_0 = 8034 + 3Z + 64q.
    z=[1^x for x in sg[::-1]]
    cols=[[a] for a in bits(8034,15)]
    for j,a in enumerate(z):
        cols[j].append(a)
        cols[j+1].append(a)
    for j,a in enumerate(vs):
        cols[j+6].append(a)
    word=g.heap(cols)
    assert word[0]==z[0]
    return word[1:]

def base_terms(g,sg,vs,M):
    z=[1^x for x in sg[::-1]]
    u=np.arange(16,dtype=np.int64)
    tri=table(g,z[:4],(-3*u*(u+1)//2)%8,3)
    h=signed(g,cube_mag(g,sg,vs),sg[0]^1,3)
    bias=g.heap([[M[j],M[j+11]^1] for j in range(3)])
    # M + (~(M>>11)) is M - 1 - (M>>11).
    return bias,tri,h

def votes(g,sg,vs,M,tail,j):
    votes=[term[j] for term in base_terms(g,sg,vs,M)]
    for i,b in enumerate(tail):
        # -I = ~(M>>i) + (1-M[i-1]). Only the requested bit is built.
        carry=(M[i-1]^1) if i else 1
        for t in range(j):
            carry=g.mul(carry,M[i+t]^1)
        votes.append(g.mul(b,M[i+j]^1^carry))
    return votes

def seven(g,sg,vs,M,tail):
    def digit(j):
        return votes(g,sg,vs,M,tail,j)
    a1,a2,a4=g.heap([digit(0),[],[]])
    b1,b2=g.heap([digit(1),[]])
    c1=parity(digit(2))
    link=g.mul(a2,b1)
    g.probes.append([a1,a2,a4,b1,b2,c1,link])
    return [a1,a2^b1,a4^b2^c1^link]

def fused(g,sg,vs,M,tail):
    # Use a single 3-column heap. Charge for the actual individual gates.
    return g.heap([votes(g,sg,vs,M,tail,j) for j in range(3)])

def start(cap):
    c=Tape(cap)
    c.variant='root'
    c.tag('RELEASE')
    c.alloc(4)
    c.rare=c.alloc()[0]
    at=len(c.ops)
    c.and_erase(22,25,c.rare)
    c.install(at,lambda:None)
    r=dict(enumerate(range(15)))
    c.tag('EXTEND')
    for j in (15,16):
        r[j]=c.alloc()[0]
        c.cx(14,r[j])
    c.checks=[]
    return c,r

def front(c,r,fn=None):
    sig=[]
    for i in range(5,-2,-1):
        c.tag('H'+str(i))
        low=max(2*i-6,-6)
        for j in range(-1,low-1,-1):
            if j not in r:r[j]=c.alloc()[0]
        target=[r[t] for t in range(low,i+11)]
        sig.append(r[i+11])
        if fn:
            fn(c,i,sig,target)
        else:
            g=Graph(c.cap)
            grouped(g,i,list(map(var,sig)),list(map(var,V)),target)
            hand=sum(g.probes,[])
            n,stop,probes=g.emit(c,expose=hand)
            c.checks.append((i,stop,[v for _,v in probes],len(c.ops),target))
    return sig

def tail_rows(c,M,r):
    c.tag('TAIL')
    for a in range(11):
        sg=r[9-a]
        tgt=[r[j] for j in range(-6,9-a)]
        src=M[a:]
        assert len(src)==len(tgt)-1
        frame(c,sg,tgt)
        if len(c.free)>=2 and NW.plan(len(tgt)-2,len(c.free))[0] is not None:
            plus(c,src,tgt,M[a-1] if a else None)
        elif a==0:add0(c,src,tgt)
        else:NW.cuccaro_add(c,src,tgt,M[a-1],{})
        frame(c,sg,tgt)

def build(cap=180,law=seven):
    c,r=start(cap)
    sig=front(c,r)
    sg=list(map(var,sig))
    vs=list(map(var,V))
    c.tag('SLOPE')
    M=c.alloc(14)
    g=Graph(c.cap)
    expr=slope_expr(g,sg,vs)
    at=len(c.ops)
    g.emit(c,list(zip(M,expr)))
    back=c.mirror(c.ops[at:])
    tail_rows(c,M,r)
    c.tag('LOW_RETURN')
    erased=[r[i] for i in (-5,-4,-3)]
    at=len(c.ops)
    debt=[c.hmr(w) for w in erased]
    def repair():
        g=Graph(c.cap)
        tail=[var(r[9-i])^1 for i in range(11)]
        out=law(g,sg,vs,list(map(var,M)),tail)
        _,at,forms=g.emit(c,list(zip(erased,out)),sum(g.probes,[]))
        c.feature_forms=(c.ops[at-1],[v for _,v in forms])
        for w,m in zip(erased,debt):c.z(w,m)
    c.install(at,repair)
    c.free_(erased)
    c.xor(r[-6],ONE,M[10])
    c.free_([r[-6]])
    c.tag('UNSLOPE')
    c.ops.extend(back)
    c.free_(M)
    c.x(r[16])
    c.residual=r
    c.retained=[]
    return c,[r[i] for i in range(-2,17)]

def complete(build_fn):
    c,D=build_fn()
    firstcost=c.toffolis_exp()+c.toffolis_exp(c.rev(c.ops))
    cap=c.cap
    assert c.live==30
    for w in list(D):
        if w<36:continue
        q=next(t for t in c.free if t<36)
        c.reclaim([q]);c.swap(w,q);c.free_([w]);D[D.index(w)]=q
    c.free=[t for t in c.free if t<36]
    assert len(c.free)==6
    c.cap=36
    P=impl.second_stage(c,D)
    U=impl.seed(c,P)
    reg,finish=impl.W.top(c,U,V,F[:3],impl.coeff)
    undo=c.rev(c.ops)
    ep=impl.end(c,reg)
    finish()
    st=c.summary()
    fw,rev=impl.W.front(c)
    ledger=[('NORM_ROOT_CENTRE',22,36,c.toffolis_exp(fw),c.toffolis_exp(rev))]+st
    c.ops=fw+c.ops+undo+rev
    assert sum(s[3]+s[4] for s in ledger)==c.toffolis_exp()
    c.cap=c.next=cap
    other=c.toffolis_exp()-firstcost
    assert other==987
    return c,dict(stages=ledger,endpoint=ep,peak=c.peak,nonlinear_division=firstcost,outside=other,
                  strict_budget=58000/cap-other-chosen['sol']['charge'])

def publish(name,fn):
    c,data=complete(fn)
    print(data,flush=True)
    impl.W.verify(c,chosen['sol'],impl.numeric,8192)
    return impl.W.emit(c,data,ROOT/name,chosen['sol'])

if __name__=='__main__':
    cap=build()[0].peak
    publish('wide',lambda:build(cap))

