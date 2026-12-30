"""Close the experimental correction into an actual 22-input InvSqrt oracle."""
from correction import *
import virtual as vt
from front import front_start
from bm import mainstage
import idle,pairroute
from endpoint import recode
from logic import plain,factors
from prefix import compact,solve
from numeric import main,reference
from exception import offset
from binary import encode
from audit_cost import count
import copy,hashlib,struct
X=list(range(22));V=X[15:];F0=[22,23,24,25]
fit=json.loads((NXT/'refit.json').read_text())['phase']
assert not fit['mask'] and not fit['constant'] and fit['actual_failed']==0
coeff=dict(mask=[False]*33,angles=[(1<<(28+i))+a for i,a in enumerate(fit['delta'])],add_t=False,one_direct_t=True,mode=4)

def numeric(x):
    k,n,q,d,g=vt.inputx(x)
    p=vt.second(vt.quotient(g,d,'24444444')[0],d)^np.maximum(k-7,0)
    u=oracle(p)
    y,r=main(q,u)
    return k,q,p,u,y,r

def quadratic(a,n,truth):
    cols=[(a>>i)&1 for i in range(n)]
    xs,z,one=compact(cols,truth)
    keys=[()]+[(i,)for i in range(n)]+list(itertools.combinations(range(n),2))
    basis=[one]+xs+[xs[i]&xs[j] for i,j in keys[n+1:]]
    m=solve(basis,z);assert m is not None
    terms=[k for i,k in enumerate(keys)if m>>i&1]
    result=np.zeros_like(a)
    for k in terms:
        t=np.ones_like(a)
        for j in k:t&=cols[j]
        result^=t
    assert np.array_equal(result,truth)
    return terms

@lru_cache(None)
def classes(after):
    k,q,p,u,y,r=numeric(np.arange(1,256,dtype=np.int64))
    if after:x=(y&33554431)+((q&7)<<25)+((r&3)<<28);n=30
    else:x=(p&524287)+((q&127)<<19);n=26
    a=quadratic(x,n,(k>=8).astype(np.int64))
    b=quadratic(x[:63],n,(k[:63]==8).astype(np.int64))
    return a,b

def ctrl_poly(c,src,pol,ctl,dst):
    t=c.alloc()[0];plain(c,t,src,pol)
    c.ccx(t,ctl,dst)
    m=c.hmr(t);c.free_([t])
    plain(c,None,src,pol,phase=m)

def toggle_hi(c,src,F,g,query):
    a,b,d=F
    xy=c.and_compute(a,b)
    e=c.and_compute(xy,d)
    c.and_erase(a,b,xy)
    ctrl_poly(c,src,query,e,g)
    xy=c.and_compute(a,b)
    c.and_erase(xy,d,e)
    c.and_erase(a,b,xy)

def saturate(c,P):
    a,b,d,g=F0
    c.tag('FOLD_K')
    at=len(c.ops)
    t=c.and_compute(a,g)           # k=9
    c.xor(P[0],g,t);c.cx(t,P[1])
    c.xor(a,g,t);c.cx(g,b);c.cx(g,d)
    mt=c.hmr(t);mg=c.hmr(g);c.free_([g,t])
    def undo():
        hi,eight=classes(False)
        c.reclaim([g]);toggle_hi(c,P+V,[a,b,d],g,hi)
        c.z(g,mg)
        ctrl_poly(c,P+V,eight,g,a)
        c.cx(g,b);c.cx(g,d)
        c.cz(g,a,mt)
        c.cx(g,P[0]);c.ccx(g,a,P[0]);c.ccx(g,a,P[1])
    c.install(at,undo)
    return F0[:3]

def top(c,U,F):
    # With the new unsigned controls there is no constant shift, no parity
    # adjustment of the low numerator bit, and no aliased selector at phase 11.
    orig=idle.TAPS
    try:
        idle.TAPS={}
        reg,finish=mainstage(c,U,V,F,coeff)
    finally:idle.TAPS=orig
    fixed=[i for i,o in enumerate(c.ops) if o[0]=='ZP' and o[2]==1<<62]
    assert len(fixed)==1
    i=fixed[0]
    assert c.ops[i-1]==c.ops[i+1] and c.ops[i-1][0]=='X'
    # Keep the stage offsets intact by replacing the constant Clifford by I.
    c.ops[i]=('ZP',c.ops[i][1],0,None)
    return reg,finish

def end(c,F,reg):
    c.tag('END')
    parts={}
    i=len(c.ops)
    def mark(name):
        nonlocal i
        parts[name]=c.toffolis_exp(c.ops[i:]);i=len(c.ops)
    word,restore=recode(c,V,reg)
    mark('recode')
    assert len(c.free)==3
    g=c.alloc()[0]
    sig=word+V[:3]+reg[:2]
    hi,eight=classes(True)
    def other():
        ctrl_poly(c,sig,eight,g,F[0])
        c.cx(g,F[1]);c.cx(g,F[2])
    toggle_hi(c,sig,F,g,hi)
    other()
    mark('decode')
    k9=pairroute.route(c,F+[g],word,coeff)
    c.zp(k9,1<<62)
    c.and_erase(g,F[0],k9)
    mark('route')
    other()
    toggle_hi(c,sig,F,g,hi)
    c.free_([g])
    mark('restore_scale')
    restore();mark('restore_digits')
    return parts

def front(c):
    pre=Tape(36);pre.variant='root'
    F,dd,v=front_start(pre)
    assert dd+v==X
    j,=[i for i,op in enumerate(pre.ops) if op[0]=='ZP']
    w=pre.ops[j][1];assert pre.ops[j-1]==pre.ops[j+1] and pre.ops[j-1][0]=='X'
    pre.ops[j-1:j+2]=[('ZP',w,1<<61,None)]
    fixed=X+F+[pre.rare]
    perm=dict(zip(fixed+[w for w in range(36) if w not in fixed],range(36)))
    norm_rev=pre.rev(pre.ops)
    # No measured [k>=7] control in the new scale code.
    debt=pre.fold_e_phase
    norm_rev=[o for o in norm_rev if not(o[0] in ('Z','CZ') and o[-1]==debt)]
    nqubits=dict(X=1,Z=1,CX=2,CZ=2,CCZ=3,CSWAP=3,SWAP=2,CCX=3,ANDC=3,ANDE=3,HMR=1,CANDC=3,CANDE=3,ZP=1,PUSH=0,POP=0,BST0=0)
    boff=c.nbits;c.nbits+=pre.nbits
    def mapops(ops):
        for op in ops:
            if op[0] in ('BBEG','BEND'):continue
            n=nqubits[op[0]]
            targets=[perm[z] for z in op[1:1+n]]
            post=op[1+n:]
            if op[0]!='ZP':post=tuple(None if t is None else boff+t for t in post)
            yield (op[0],*targets,*post)
    return list(mapops(pre.ops)),list(mapops(norm_rev))

def create(func=build_narrow,cap=36):
    c,P=vt.build(36)
    c.variant='root'
    extra=list(range(cap-1,35,-1))
    # The front and final quotient stay in the exact Q36 layout. Only the
    # correction under study gets access to any additional workspace.
    F=saturate(c,P)
    orig_free=c.free.copy()
    c.cap=cap;c.next=cap;c.free=extra+c.free
    U=func(c,P)
    assert U[1:]==P
    home=orig_free[-1]
    if U[0]!=home:
        if home in c.free:
            c.reclaim([home]);c.free_([U[0]])
        c.swap(home,U[0]);U=[home]+P
    for w in orig_free[:-1]:
        if w in c.free:continue
        dest=next(q for q in c.free if q>=36)
        c.swap(w,dest);c.reclaim([dest]);c.free_([w])
    held=sorted(set(extra)-set(c.free))
    c.cap=36;c.free=[q for q in c.free if q<36];c.live=30
    assert len(c.free)==6
    reg,close=top(c,U,F)
    undo=c.rev(c.ops)
    endpoint=end(c,F,reg)
    close()
    st=[(name,live+len(held),peak+len(held),fw,rv)
        if name in ('BM_HEAD','BM','BM_TAIL','END') else (name,live,peak,fw,rv)
        for name,live,peak,fw,rv in c.summary()]
    fwd,bwd=front(c)
    fw=c.toffolis_exp(fwd);rv=c.toffolis_exp(bwd)
    summary=[('NORM_ROOT_CENTRE',22,36,fw,rv)]+st
    c.ops=fwd+c.ops+undo+bwd;c.cap=cap
    assert sum(s[3]+s[4] for s in summary)==c.toffolis_exp()
    return c,dict(stages=summary,endpoint=endpoint,peak=max(s[2] for s in summary),kept_during_main=held)

def verify(c,n=2048):
    x=np.arange(1,n+1,dtype=np.int64)
    if n>256:x[256:]=np.random.default_rng(42).integers(1,vt.N+1,n-256)
    k,q,p,u,y,r=numeric(x)
    w=pairroute.observable(y,k)
    expected=(w.astype(np.uint64)<<28)+(offset(x).astype(np.uint64)<<61)
    for i,di in enumerate(fit['delta']):
        expected+=(((w>>i)&1)*di).astype(np.uint64)
    sim=K.Sim(n,c.cap,seed=1897);sim.set_word(X,x)
    start=sim.q.copy()
    sim.run(c.ops)
    diff=(sim.ang+(sim.sign.astype(np.uint64)<<63)-expected).view(np.int64)
    bad=np.flatnonzero(diff)
    print('sample',n,'data differences',int((sim.q!=start).sum()),'phase errors',len(bad),[(int(x[i]),int(diff[i])) for i in bad[:6]],flush=True)
    assert np.array_equal(sim.q,start) and not len(bad)

def emit(c,data,folder):
    out=HERE/folder;out.mkdir(exist_ok=True)
    kmx=K.kmx_text(c,X)
    lines=[line for line in kmx.splitlines() if not (line.startswith('Z_POW') and line.endswith(' 0.0'))]
    kmx='\n'.join(lines)+'\n'
    path=out/'invsqrt.kmx'
    path.write_text(kmx,encoding='ascii',newline='\n')
    kmb=encode(kmx);(out/'invsqrt.kmb').write_bytes(kmb)
    n=struct.unpack_from('<I',kmb,20)[0]
    audit=count(path)
    assert n==c.cap and audit['expected']==c.toffolis_exp()
    assert audit['phases']['arbitrary']==33 and audit['phases']['direct_t']==1
    phase=fit['charge']
    data.update(q=n,expected_score=n*(audit['expected']+phase),phase=phase,margin=fit['min_slack'],audit=audit,operations=len(lines)-23,sha256=hashlib.sha256(kmb).hexdigest())
    (out/'cost.json').write_text(json.dumps(data,indent=2)+'\n')
    print('num ops',len(lines)-23,'A',audit['expected'],'phase',phase,'score',data['expected_score'],flush=True)
    return data
if __name__=='__main__':
    c,data=create()
    print(data,flush=True)
    verify(c)
    emit(c,data,'first')

