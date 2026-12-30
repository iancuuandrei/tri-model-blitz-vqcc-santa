# SPDX-License-Identifier: Apache-2.0
"""A complete reversible non-ROM implementation of the ten exact pairs.
The predicate is evaluated with two integer accumulators. No division in the
generator apart from the two fixed-point divisions actually emitted.
"""
from wings import *
from core import A
import route5
from audit_cost import count
from fractions import Fraction
from numeric import reference
NMAX=3133452
def add(c,a,b):
    # Repeated high bits are legal in this helper. Inputs and targets disjoint.
    assert not set(a).intersection(b)
    A.add_gidney(c,a[:len(b)],b)
def frame(c,s,y):
    if s is None:
        c.flip(y)
    else:
        for v in y:c.xor(v,ONE,s)
def minus(c,s,x,y):
    # y -= (1-2s)*x, mod 2**len(y)
    frame(c,s,y);add(c,x,y);frame(c,s,y)
def mid_sign(c,s,x,y,out):
    # MSB of y - (1-2s)*x, using only the carry into the sign bit.
    assert len(x)<len(y)
    c.cx(y[-1],out)
    frame(c,s,y[:-1])
    links=[];cin=None
    for j,b in enumerate(y[:-1]):
        a=x[j]if j<len(x)else None
        t,kind=A._maj_compute(c,a,b,cin)
        links.append((a,b,cin,t,kind))
        cin=t
    c.cx(cin,out)
    for row0 in reversed(links):A._maj_erase(c,*row0)
    frame(c,s,y[:-1])
def multiply(c,u,d,y,signed):
    # y += u*d, d unsigned with its bottom and top bit set.
    for i,cbit in enumerate(d):
        w=len(y)-i
        if cbit==ONE:src=list(u[:w])
        else:src=[c.and_compute(cbit,t)for t in u[:w]]
        operand=src+([src[-1]]*(w-len(src))if signed else [])
        add(c,operand,y[i:])
        if cbit!=ONE:
            for a,b in reversed(list(zip(u,src))):c.and_erase(cbit,a,b)
def prep(c,x,compact=False):
    c.tag('init_GH')
    d=[ONE]+V+[ONE]
    # K=2^19*d-a. H=N*K^2-2^46*d^4, G=2*N*K.
    # Initial H=(N-c^2)*d^2 * 2^38. Propagate signs in two's complement.
    G=c.alloc(49 if compact else 50)
    H=c.alloc(70 if compact else 73)
    if compact:c.free_(G[:20]+H[:38])
    multiply(c,x,d,G[20:],False)
    tmp=c.alloc(24)
    ip=len(c.ops)
    multiply(c,X[:17],d,tmp,True)
    clean=c.mirror(c.ops[ip:])
    multiply(c,tmp,d,H[38:],True)
    c.ops.extend(clean);c.free_(tmp)
    if compact:c.reclaim(G[:20]+H[:38])
    return G,H

def paired(c,x,G,H):
    high=[];marks=[]
    for p in range(10):
        c.tag('pair_'+str(p))
        j=19-2*p
        neg,next_neg=c.alloc(2)
        c.cx(H[-1],neg)
        # h=2^j. G becomes 2*N*K-s*h*N. The sign of H-s*h*G
        # gives the second decision, with equality classified as nonnegative.
        minus(c,neg,x,G[j:])
        mid_sign(c,neg,G[j:],H[2*j:],next_neg)
        # W=s*h+t*h/2. Complete Gmid=2*N*K-N*W.
        minus(c,next_neg,x,G[j-1:])
        # H' = H - W*Gmid. No rounded midpoint remainder is stored.
        minus(c,neg,G[j-1:],H[2*j-1:])
        minus(c,next_neg,G[j-1:],H[2*j-2:])
        # G'=Gmid-W*N.
        minus(c,neg,x,G[j:])
        minus(c,next_neg,x,G[j-1:])
        high.extend((neg,next_neg))
        marks.append((len(c.ops),list(high)))
    t=c.alloc()[0];c.cx(H[-1],t);c.x(high[0])
    return [t]+high[::-1],marks

def compact_pairs(c,x,G,H,merge=False):
    """Keep the quotient history in the retired high end of H, skip
    exactly zero low columns. If merge, use the actual polynomial
    midpoint on the way to the second decision, removing one carry pass.
    """
    high=[];marks=[]
    for p in range(10):
        j=19-2*p
        c.tag('pair_'+str(p))
        low=G[:j-1]+H[:2*j-2]
        c.free_(low)
        neg=H[j+50]
        next_neg=H[j+49]
        minus(c,neg,x,G[j:])
        if merge:
            minus(c,neg,G[j:],H[2*j:j+50])
            minus(c,neg,x,G[j:])
        else:
            # Keep H's high bit in place and XOR in only the carry that
            # controls the next signed digit. No midpoint word needed.
            z=H[2*j:j+50]
            src=G[j:]
            assert len(src)==len(z)-1
            frame(c,neg,z[:-1])
            links=[];cin=None
            for a,b in zip(src,z[:-1]):
                t,kind=A._maj_compute(c,a,b,cin)
                links.append((a,b,cin,t,kind))
                cin=t
            c.cx(cin,next_neg)
            for link in reversed(links):A._maj_erase(c,*link)
            frame(c,neg,z[:-1])
        minus(c,next_neg,x,G[j-1:])
        if not merge:minus(c,neg,G[j-1:],H[2*j-1:j+49])
        minus(c,next_neg,G[j-1:],H[2*j-2:j+49])
        if j>1:
            if not merge:minus(c,neg,x,G[j:])
            minus(c,next_neg,x,G[j-1:])
        c.reclaim(low)
        high.extend((neg,next_neg))
        marks.append((len(c.ops),list(high)))
    c.x(high[0])
    return [H[49]]+high[::-1],marks

def pay_scale(c,D,f):
    c.cx(f[3],D[0]);c.ccx(f[3],f[0],D[1])

def divtwo(c,D,f,v=V):
    div=divider5.emit(35)
    temp=c.alloc(6)
    key=divider5.D+divider5.V+divider5.F+list(range(29,35))
    p=renaming_general(key,D+v+f[:3]+temp)
    assert c.nbits==0
    c.nbits=div.nbits
    c.ops+=remap(div.ops,p)
    back=remap(div.rev(div.ops),p)
    c.free_(temp)
    return back
def renaming_general(src,dest):
    assert len(set(src))==len(set(dest))==len(src)==len(dest)
    return dict(zip(src,dest))
def mainwide(c,D,v=V):
    # Main division. Populate the fixed prefix without selectors or a table.
    c.tag('main_head')
    u=c.alloc()[0];reg=[u]+D+c.alloc(6)
    for top in reg[22:]:c.cx(D[-1],top)
    c.x(reg[-1])
    src=[ONE]+v+[ONE]
    minus(c,None,src,reg[20:])
    c.tag('main')
    for t in range(19,-1,-1):minus(c,reg[t+8],src,reg[t:t+8])
    c.tag('tail')
    for j in range(1,6):
        s=reg[8-j]
        if j==2:ref=s
        low=int(j==5);win=reg[low:8-j];sub=src[j+low:]
        frame(c,s,win)
        if j==3:
            a,b=src[j-2],src[j-1]
            c.xor(s,a,ref);A.add_gidney(c,[a]+sub,[b]+win,s)
            c.xor(s,a,ref);c.xor(b,s,ref)
        else:
            if j==2:c.x(s)
            A.add_gidney(c,sub,win,s if j<=2 else src[j+low-1])
            if j==2:c.x(s)
        frame(c,s,win)
    word=reg[2:27]
    c.flip(word)
    return word
def phases(c,word,f):
    h,a,b=f[3],f[0],f[1]
    t=word[0]
    c.xor(t,a,b);c.ccx(a,h,t);c.zp(t,theta[0]);c.ccx(a,h,t);c.xor(t,a,b)
    ob=dict(mask=[False]*33,angles=theta,add_t=False)
    k9=route5.route(c,f,word,ob)
    c.zp(k9,1<<62)
    c.and_erase(h,a,k9)
def signed_digit_product(c,src,v,tgt,signed):
    """d = 96 + sum_i (2*v_i-1)*2^i. No array of partial products."""
    def extend(n):
        return src[:n]+([src[-1]]*(n-len(src)) if signed else [])
    for a,b in zip(extend(len(tgt)-6),tgt[6:]):c.cx(a,b)
    add(c,extend(len(tgt)-5),tgt[5:])
    for j,q in enumerate(v):minus(c,q,extend(len(tgt)-j),tgt[j:])
def factored_seed(c):
    # Reserve the live outputs in advance so the ROOT adjoint cannot
    # overwrite them. All 38 trailing zeros of H are allocated later.
    v=c.alloc(5);hi=c.alloc(32)
    at=len(c.ops)
    root.st_root(c,X,5);root.st_centre(c,X,5)
    undo=c.mirror(c.ops[at:])
    for q,b in zip(V,v):c.cx(q,b)
    c.tag('init_H')
    tmp=c.alloc(24);at=len(c.ops)
    signed_digit_product(c,X[:17],v,tmp,True)
    unmake=c.mirror(c.ops[at:])
    signed_digit_product(c,tmp,v,hi,True)
    c.ops.extend(unmake);c.free_(tmp)
    c.tag('unroot')
    c.ops.extend(undo)
    c.tag('init_G')
    Ghi=c.alloc(29)
    signed_digit_product(c,X,v,Ghi,False)
    G=c.alloc(20)+Ghi
    H=c.alloc(38)+hi
    return v,G,H
def build(capacity=512,mode='arithmetic'):
    c=Tape(capacity);c.variant='root'
    c.tag('norm')
    f=norm_fwd_q35(c,X)
    i,= [i for i,o in enumerate(c.ops) if o[0]=='ZP']
    q=c.ops[i][1]
    assert c.ops[i-1][:2]==c.ops[i+1][:2]==('X',q)
    c.ops[i-1:i+2]=[('ZP',q,1<<61,None)]
    save=c.free.copy(),c.live
    c.tag('root')
    i=len(c.ops)
    if mode in ('fused','reuse'):
        x=X
        v,G,H=factored_seed(c)
    else:
        v=V
        x=c.alloc(22)
        for a,b in zip(X,x):c.cx(a,b)
        root.st_root(c,X,5)
        c.tag('centre5');root.st_centre(c,X,5)
        G,H=prep(c,x,mode!='arithmetic')
    if mode=='arithmetic':D,marks=paired(c,x,G,H)
    else:D,marks=compact_pairs(c,x,G,H,mode in ('rolling','reuse'))
    c.tag('scale');pay_scale(c,D,f)
    back=c.mirror(c.ops[i:])
    cut1=len(c.ops)
    c.tag('divide')
    undo=divtwo(c,D,f,v)
    cut2=len(c.ops)
    word=mainwide(c,D,v)
    reverse_main=c.mirror(c.ops[cut2:])
    cut3=len(c.ops)
    c.tag('phase');phases(c,word,f)
    c.tag('undo_main');c.ops.extend(reverse_main)
    c.tag('undo_divide');c.ops.extend(undo)
    c.tag('undo_pairs_prep_root');c.ops.extend(back)
    c.free,c.live=save
    c.tag('undo_norm');norm_rev_q35(c,X,f)
    return c,dict(D=D,H=H,G=G,x=x,f=f,word=word,cut1=cut1,cut2=cut2,cut3=cut3,marks=marks,mode=mode)
def stage_costs(c):
    out={}
    for (i,n,_),(j,_,_)in zip(c.tags,c.tags[1:]+[(len(c.ops),'end',0)]):
        out[n]=c.toffolis_exp(c.ops[i:j])
    return out
def signed(sim,w):
    # Sign checks on high-width integers are done without uint64 truncation.
    return np.array([sum(int(sim.q[t,j])<<i for i,t in enumerate(w[:-1]))-(int(sim.q[w[-1],j])<<(len(w)-1))for j in range(sim.n)],object)
def test(c,meta,small):
    base=np.load(arch/'reciprocal/state5.npy',mmap_mode='r')
    rng=np.random.default_rng(42)
    xs=np.r_[np.arange(1,min(513,small+1)),rng.integers(1,NMAX+1,max(0,small-512))]
    ref=base[xs-1].astype(np.int64)
    code,P,q,k,y,tail=ref.T
    sim=K.Sim(len(xs),c.peak,seed=1394)
    sim.set_word(X,xs);initial=sim.q.copy()
    pos=0
    Xn=xs<<(2*k)
    for j,n in enumerate((4194301,1527887,1600561),1):Xn[xs==j]=n
    d=(2*q+1).astype(object)
    H=(Xn.astype(object)-16**2*d*d)*d*d*(1<<38)
    G=d*Xn*(1<<20)
    for p,(cut,labels) in enumerate(meta['marks']):
        sim.run(c.ops,pos,cut);pos=cut
        for j in range(2):
            bit=(H<0).astype(np.int64)
            assert np.array_equal(sim.q[labels[2*p+j]],bit),('digit',p,j)
            step=(1-2*bit).astype(object)*(1<<(19-2*p-j))
            H-=step*(G-step*Xn)
            G-=2*step*Xn
        width=len(meta['H']) if meta['mode']=='arithmetic' else 68-2*p
        assert np.array_equal(signed(sim,meta['H'][:width]),H),('H',p)
        if p<9 or meta['mode']=='arithmetic':
            assert np.array_equal(sim.get_word(meta['G']),G),('G',p)
    for name,want,wires,sign in [('cut1',code,meta['D'],True),('cut2',P,meta['D'],True),('cut3',y&((1<<25)-1),meta['word'],False)]:
        sim.run(c.ops,pos,meta[name]);pos=meta[name]
        got=sim.get_word(wires,sign)
        assert np.array_equal(got,want),(name,[(int(xs[j]),int(got[j]),int(want[j]))for j in np.flatnonzero(got!=want)[:6]])
    sim.run(c.ops,pos)
    assert np.array_equal(initial,sim.q)
    goal,tol=reference(xs)
    err=(sim.ang+(sim.sign.astype(np.uint64)<<63)-goal).view(np.int64)
    assert np.all(np.abs(err)<tol),np.sum(np.abs(err)>=tol)
    print('sample signs, 10 pairs, intermediate states, phase and inverse OK',len(xs),flush=True)
def write(folder='arithmetic',size=2048):
    c,d=build(mode=folder)
    stages=stage_costs(c)
    print('peak',c.peak,'cost',c.toffolis_exp(),'stages',stages,flush=True)
    test(c,d,size)
    path=here/folder;path.mkdir(exist_ok=True)
    s=K.kmx_text(c,X)
    (path/'invsqrt.kmx').write_text(s,encoding='ascii')
    binary=encode(s)
    (path/'invsqrt.kmb').write_bytes(binary)
    q=int.from_bytes(binary[20:24],'little')
    a=count(path/'invsqrt.kmx')
    assert a['expected']==c.toffolis_exp()and q==c.peak
    assert a['phases']['arbitrary']==33 and a['phases']['direct_t']==1
    margin=json.loads((arch/'reciprocal/check5.json').read_bytes())['margin']
    price=33/4*(.56*math.log2(2**64*33/(math.pi*margin))+5.3)+.25
    a.update(stages=stages,qubits=q,sha=hashlib.sha256(binary).hexdigest(),
             phase_cost=price,ops=len(s.splitlines())-23,expected_score=(a['expected']+price)*q,
             pair_cost_both=2*sum(v for k,v in stages.items()if k.startswith('pair_')),
             sample=size,peak_by_stage=c.stage_peaks)
    (path/'cost.json').write_text(json.dumps(a,indent=2)+'\n')
    print(q,a['ops'],a['sha'],a['expected_score'],a['pair_cost_both'])
if __name__=='__main__':
    for folder in (sys.argv[1:] or ['arithmetic','compact','rolling','fused','reuse']):
        assert folder in ('arithmetic','compact','rolling','fused','reuse')
        write(folder)

