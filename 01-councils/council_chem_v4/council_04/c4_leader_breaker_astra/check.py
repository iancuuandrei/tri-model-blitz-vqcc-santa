# SPDX-License-Identifier: Apache-2.0
"""D-CHEM-0038. Logical gates only. Run inside council_04's guard.py.
Isolated imports from the read-only, Apache-2.0 #100 solver. This program
never serializes a competition packet. Local traces use ordinary JSON.
"""
from pathlib import Path
import os, sys, json, hashlib, subprocess, time, itertools, random, gzip
from collections import Counter
import psutil

HERE=Path(__file__).resolve().parent
assert __debug__ and sys.flags.isolated and sys.dont_write_bytecode
assert Path.cwd()==HERE and Path(os.environ["TEMP"])==HERE
assert len(psutil.Process().cpu_affinity())==1
assert os.environ["CUDA_VISIBLE_DEVICES"] in ("","-1")
os.environ["CUDA_VISIBLE_DEVICES"]="-1"
assert all(os.environ[k]=="1" for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"))
clock=time.monotonic()
def log(*args):print(round(time.monotonic()-clock,3),*args,flush=True)
def sha(b):return hashlib.sha256(b).hexdigest()
def digest(p):return sha(p.read_bytes())
def dump(p,z):Path(p).write_text(json.dumps(z,indent=2,allow_nan=False)+"\n","utf8")
REF=HERE.parents[2]/"chem_astra100_certify_gpu98_260m_allgreen"
SRC=REF/"src"
INPUT=REF/"release/submission.npz"
SCHEMA=HERE.parents[1]/"DISCOVERY_ARCHIVE/SCHEMA.json"
assert digest(SCHEMA)=="d6535ed06ebc822938a92122c7aa9f9b9497d32f3acbba012529545144f8bcc6"
assert digest(INPUT)=="5556476401824e1a440e97cc3e8c0da11ebdc7808955be4f6a6d89624369d292"
os.environ["ASTRA_NATIVE"]=str(HERE)
build={}
def native(src,name,arch):
    dst=HERE/(name+".dll")
    args=["g++","-std=c++20","-O3","-march="+arch,"-mstackrealign","-shared","-static","-o",str(dst),str(src)]
    key=sha((digest(src)+str(args)).encode())
    stamp=HERE/(name+".sha256")
    if not dst.exists() or not stamp.exists() or stamp.read_text()!=key+digest(dst):
        log("building CPU solver",name)
        p=subprocess.Popen(args,creationflags=subprocess.CREATE_NO_WINDOW)
        ps=psutil.Process()
        while p.poll() is None:
            rss=0
            for proc in [ps,*ps.children(recursive=True)]:
                try:
                    mi=proc.memory_info()
                    rss+=mi.rss
                    assert len(proc.cpu_affinity())==1 and mi.peak_wset<880000000
                    build[proc.name()]=max(build.get(proc.name(),0),mi.peak_wset)
                except psutil.NoSuchProcess:pass
            build['sampled_tree']=max(rss,build.get('sampled_tree',0))
            assert rss<880000000
            time.sleep(.04)
        assert p.returncode==0
        stamp.write_text(key+digest(dst))
native(SRC/'leader.cpp','leader','native')
native(SRC/'planes89.cpp','planes89','x86-64-v2')
import numpy as np
sys.path.insert(1,str(SRC))
import leader as l, council96 as c, follower93 as f, follow100 as t, cache89
from columns93 import pack,unpack,bits,xor,mixes,colbasis,gd,dbits,ends
from gates77 import InvolutionBuilder
from leader import _add as add,_solve as solve,_span as span,_lookup as lookup
with np.load(INPUT,allow_pickle=False) as z:words=z['angle_words']
assert words.shape==(1473,75) and words.dtype==np.uint8
assert sha(words.tobytes())=="b2de11d08d8580ee3645072129a6c858b43492a9cec0009547bf3987a88153cd"
words.flags.writeable=False
rows=json.loads((SRC/'schedules.json').read_text('utf8'))
c.aw=words
out=[f.wire(i) for i in range(30)]
def rank(x):return len(span(x))
def plane100(k,w=words):
    x,y=ends(w,k)
    return l.solve_m8_paired_planes(dbits(x^y),[],[18],77+7919*k,1,96,6)
def original(k):
    if k in (4,5,7,8,10,12,14):return t.compile100(words,rows[k])
    # Extract the unmodified schedule.lead function only. No imports of the
    # packet builder or the unrelated hybrid solver.
    code=(SRC/'schedule.py').read_text("utf8").split("def lead(",1)[1].split("def generate(",1)[0]
    env=dict(leader=l,terminal=c,cache89=cache89,pack=pack,gd=gd,dbits=dbits,ends=ends)
    exec("def lead("+code,env)
    return env['lead'](words,k,rows[k],plane100(k))

def public(v):
    return [pack((np.arange(len(v))%(len(v)//2))>>i&1) for i in range(11)]+[pack(col>>i&1) for col in v.T for i in range(7)]
def replay(ops,x,y,mut=None,branch=None):
    """Both graph endpoints are separate bits of each wire. Outcomes are
    formal indeterminates. No sampling. Each HMR term must cancel exactly.
    """
    if branch is None:
        adaptive={op[-1] for op in ops if op[0]=="CCX_IF"}
        if adaptive:
            assert len(adaptive)==1
            r=next(iter(adaptive))
            a,b=[replay(ops,x,y,mut,(r,z)) for z in range(2)]
            return {key:a[key]+b[key] for key in a}
    live=public(np.vstack((x,y)))+[0]*82
    want=public(np.vstack((y,x)))+[0]*82
    one=(1<<(2*len(x)))-1
    phase=[]
    for i,op in enumerate(ops):
        if i==mut:continue
        g=op[0]; a=op[1]
        if g=='CX':live[op[2]]^=live[a]
        elif g=='X':live[a]^=one
        elif g=='CCX':live[op[3]]^=live[a]&live[op[2]]
        elif g=='CCX_IF':
            assert op[-1]<len(phase) and branch[0]==op[-1]
            if branch[1]:live[op[3]]^=live[a]&live[op[2]]
        elif g=='HMR':
            assert op[2]==len(phase) and a>=46
            phase.append(live[a]);live[a]=0
        elif g=='CZ':phase[op[-1]]^=live[a]&live[op[2]]
        elif g=='Z':phase[op[-1]]^=live[a]
        elif g=='NEG':phase[op[-1]]^=one
        elif g=='CCZ':phase[op[-1]]^=live[a]&live[op[2]]&live[op[3]]
        else:raise ValueError(op)
    if branch and not branch[1]:phase[branch[0]]=0
    def cnt(v):
        m=0
        for b in v:m|=b
        return m.bit_count()
    d=[v^w for v,w in zip(live,want,strict=True)]
    return dict(selector=cnt(d[:11]),word=cnt(d[11:46]),scratch=cnt(d[46:]),phase=cnt(phase))

def verify(ops,k,A,stats=None,physical=words):
    hist=Counter(op[0] for op in ops)
    lengths={'X':2,'CX':3,'CCX':4,'HMR':3,'Z':3,'CZ':4,'NEG':2,'CCZ':5,'CCX_IF':5}
    assert not set(hist)-lengths.keys()
    assert all(len(op)==lengths[op[0]] for op in ops)
    qmax=0
    assert len(ops)<699050
    for op in ops:
        g=op[0]
        qs=op[1:] if g in ('X','CX','CCX') else op[1:-1]
        assert len(qs)==len(set(qs)) and all(0<=q<128 for q in qs)
        qmax=max(qmax,*qs) if qs else qmax
    x,y=ends(physical[:A],k)
    err=replay(ops,x,y)
    assert not any(err.values()),(k,A,err)
    faults={}
    # On a designated legal endpoint inject terminal word/scratch/phase
    # faults explicitly. The HMR-independent X toggles are visible in both directions.
    for tag,op,key in [('word',('X',11),'word'),('scratch',('X',46),'scratch'),('phase',('NEG',0),'phase')]:
        bad=replay(ops+[op],x,y)
        assert bad[key]>0
        faults[tag]=dict(appended=op,errors=bad)
    for name in ['CCX','CZ','CX','CCZ','CCX_IF']:
        if not hist[name]:continue
        for i,op in enumerate(ops):
            if op[0]!=name:continue
            bad=replay(ops,x,y,i)
            if any(bad.values()):
                faults[name]=dict(deleted=i,errors=bad)
                break
        assert name in faults
    if stats is not None:assert hist['CCX']==sum(stats[v] for v in ('hi','lo','W'))+stats.get('extra',0)
    return dict(k=k,A=A,errors=err,negative_controls=faults,counts=dict(hist),Q=int(qmax)+1,
                Z_POW=0,transitions=2*A,expected_ccx_equiv=hist['CCX']+0.5*(hist['CCZ']+hist['CCX_IF']),cost=stats)
def remap(k,w,axes=None,shears=(),A=1473,physical=words):
    """Columns of physical-from-internal linear map. Apply bank translation
    in internal coordinates, undo it after clearing all scratch."""
    M=1<<w
    axes=axes or [1<<i for i in range(w)]
    ar=[sum(((a>>j)&1)<<i for i,a in enumerate(axes)) for j in range(w)]
    gates=[]
    for i in range(w):
        if not (ar[i]>>i)&1:
            j=next(j for j in range(i+1,w) if (ar[j]>>i)&1)
            gates.append(('CX',j,i));ar[i]^=ar[j]
        for j in range(w):
            if i!=j and ar[j]>>i&1:
                gates.append(('CX',i,j));ar[j]^=ar[i]
    assert ar==[1<<i for i in range(w)]
    N=(A+M-1)//M
    flags=np.arange(N)
    if k and w<=4:
        flags=flags+((gd(physical[:A:M,:5])@(1<<np.arange(5)))<<(11-w))
    translate=np.zeros(N,int)
    for i,s in enumerate(shears):
        assert s<(1<<(11-w+(5 if k and w<=4 else 0)))
        for j in bits(s):
            src=j+w if j<11-w else 17+7*(j-11+w)
            gates.append(('CX',src,i))
            translate^=(flags>>j&1)<<i
    if A%M==1:
        for i in bits(int(translate[-1])):gates.append(('X',i))
        translate^=int(translate[-1])
    perm=np.array([xor(axes,i) for i in range(M)])
    ix=(np.arange(N)[:,None]*M+perm[np.arange(M)^translate[:,None]]).ravel()
    return ix,gates

def dataset(k,w,A=1473,axes=None,shears=(),pad=True,physical=words):
    """With a partial bank fill invalid physical rows from the pinned
    prefix extension if available. Only valid selectors enter verification."""
    ix,gates=remap(k,w,axes,shears,A,physical)
    M=1<<w
    if not pad:
        assert A%M==1 and ix[A-1]==A-1
        ix=ix[:A]
    x,y=ends(physical,k)
    d=dbits(x^y)
    if k==0:d=np.column_stack([d,gd(y)])
    if len(d)<len(ix):
        # A standalone new table ends after l=1 or l=2. Extend the
        # centered final row using only linear monomials. Known cells
        # are preserved, as are absent mixed monomials 9, 11 and 13.
        assert len(d)==A and A%M in (2,3) and pad
        end=A-A%M
        tail=d[:M]^d[0]^d[end]
        for j in range(1,A%M):
            v=tail[j]^d[end+j]
            tail[(np.arange(M)&j)!=0]^=v
        assert np.array_equal(tail[:A%M],d[end:])
        d=np.vstack([d[:end],tail])
    raw=d[ix]
    H=len(raw)//M
    gauge={17+i*7:pack(z) for i,z in enumerate(gd(x[:A:M]).T)} if k and w<=4 else {}
    base=c.highbase(w,gauge,(A-1)//M)
    assert rank(base.values())==len(base)
    if k:assert np.array_equal(gd(x[:A]),gd(y[:A]))
    D=raw[:H*M,:30].reshape(H,M,30)
    Y=D^D[:,:1]^D[:1]^D[:1,:1]
    idx,fan=colbasis(Y.reshape(-1,30))
    X=np.ascontiguousarray(Y[:,:,idx])
    for b in range(w):
        j=np.arange(M);hi=j[(j>>b&1)==1];X[:,hi]^=X[:,hi^(1<<b)]
    return raw,base,X,fan,gates

def rr(X):return rank(pack(v) for v in X.reshape(len(X),-1))
def body(k,w,raw,base,ev,gates,flip=False):
    G=c.gauged(5)
    pre,post=G+gates,gates[::-1]+G
    return c.compiler(5,w,raw,out+([] if k else [17+i*7 for i in range(5)]),base,ev,pre,post,flip7=flip)

def highgen(base,H,T=None):
    """Generate an independent decoder, optionally with a linear tail."""
    q=base.copy();ev=[]
    rng=random.Random(8317+H)
    mask=(1<<H)-1
    while len(q)<H:
        B=lookup(q,mask)
        for it in range(2500):
            a,b=[sum(1<<i for i in q if i<128 and rng.randrange(2)) for _ in range(2)]
            v=c.flin(a,q)&c.flin(b,q)
            if T is not None and c.lift(v&mask,T,H)!=v:continue
            if solve(B,v&mask) is None:
                w=46+len(ev);assert w<128
                q[w]=v;ev.append(('new',w,a,b,v));break
        else:raise ValueError("decoder")
    return q,ev

def drop(q,base,ev,want,H,Htrue):
    m=(1<<H)-1
    phi=l._choose_phi_184([v&m for v in q.values()],want,[v&m for v in base.values()],H)
    hit=[i for i,v in q.items() if (v&phi).bit_count()%2]
    t0=hit[0];assert t0>=46
    for i in hit[1:]:q[i]^=q[t0];ev.append(('C',t0,i))
    ev.append(l._measure_185(q,t0,Htrue))
    return t0

def emit_pairs(q,ev,group,H):
    B=lookup(q,(1<<H)-1)
    for s,a,b,F,G in group:
        u,v=solve(B,F),solve(B,G)
        assert u is not None and v is not None
        ev.append(('pair',s,a,b,u,v))

def follow_emit(k,A,raw,base,gates,groups,lows,flip):
    pairs=sum(groups,[])
    H=1+(A-1)//16
    if A==1473:
        H-=1;T,step=c.extension(raw,base.values(),pairs,H,4)
        q,ev=highgen(base,H,T)
        batches,ranks=t.stages(base,groups,lows)
        assert ranks[0]<=91 and ranks[1]<=90
        for group,cols in zip(groups[:-1],lows[:-1],strict=True):
            build=c.low_group(cols,[125,126,127])
            ev.extend(build);emit_pairs(q,ev,group,H);ev.extend(c.finish_low(build))
        build=c.low_group(lows[-1],[125,126,127,0,0])
        ev.extend(build[:3])
        for j,group in enumerate(batches):
            emit_pairs(q,ev,group,H)
            if j<2:
                want=[v for pending in batches[j+1:] for p in pending for v in p[3:]]
                w=drop(q,base,ev,want,H,H+1)
                ev.append((*build[3+j][:-1],w))
        ev.extend(c.finish_low(build))
        ev.extend(l._terminal_185(base,q,H+1))
        info=dict(late_ranks=ranks,late_writes=list(map(len,batches)),T=hex(T))
    else:
        q,ev=highgen(base,H)
        slots=list(range(46+len(ev),128))
        for group,cols in zip(groups,lows,strict=True):
            build=c.low_group(cols,slots)
            ev.extend(build);emit_pairs(q,ev,group,H);ev.extend(c.finish_low(build))
        ev.extend(l._terminal_185(base,q,H))
        info={}
    ops,meta=body(k,4,raw,base,ev,gates,flip)
    return ops,dict(meta,**info,flip7=flip,groups=list(map(len,groups)))

P6,Q6=[1,2,4,3,5,7],[8,6,10,12,14,15]
def sparseblocks(X,shifts,flip):
    assert not X[:,[9,11,13]].any()
    if flip:X=X.copy();X[:,6]^=X[:,7]
    return t.sparse_basis(X,shifts)
def balancedblocks(X,shifts):
    Y=X.copy();basis=[1<<i for i in range(16)]
    P,Q,R=f.G555
    for j,w in zip((1,2,4,8),shifts,strict=True):
        for bit in bits(w):
            a=R[bit]
            Y[:,j]^=X[:,a];basis[a]^=1<<j
    return Y,basis,P,Q,R

def short_follow(k,A,dt20=10,dt16=10,physical=words):
    row=rows[k]
    raw,base,X,fan,gates=dataset(k,4,A,row.get('axes'),physical=physical)
    seed=873+k
    if len(fan)==20:
        Y,basis,*cols=balancedblocks(X,row['shifts'])
        lows=[cols[0][2:],cols[1][2:],cols[2]];flip=False
        choices=list(range(dt20,9,-2))
    else:
        assert len(fan)==16 and not X[:,[9,11,13]].any()
        flip=True
        Y,basis,*cols=sparseblocks(X,row['shifts'],flip)
        lows=[[3,5,7],[6,10,12,14,15]]
        choices=list(range(dt16,5,-2))
    groups=[];info=[]
    for i,cols0 in enumerate(cols):
        ps,st=f.solve84(Y[:,cols0],choices,seed+i,16,5)
        groups.append(t.mapped([(xor(fan,s),a,b,F,G) for s,a,b,F,G in ps],[basis[z] for z in cols0]))
        info.append(st['codim'])
    ops,meta=follow_emit(k,A,raw,base,gates,groups,lows,flip)
    return ops,dict(meta,codim=info,axes=row.get("axes"),shifts=row['shifts'])
def orbit_check(k):
    x,y=ends(words,k)
    D=dbits(x^y)[:1472].reshape(92,16,30)
    Y=D^D[:,:1]^D[:1]^D[:1,:1]
    ix,fan=colbasis(Y.reshape(-1,30))
    fixed=span(fan)
    extra=[rank(fan+[pack(v) for v in D[0]^D[0,0]^D[0,np.arange(16)^r]^D[0,r]])-len(fan) for r in range(16)]
    return dict(m=len(fan),shift_dimensions=extra)
def partial_rank(fixed,movable):
    """Given 91 rows, project movable columns through the left kernel
    of the fixed columns. Return many ranks using bit-sliced elimination."""
    h=fixed.shape[0]
    F=fixed.reshape(h,-1)
    null=l._gf2_nullspace(F.T)
    z=movable.reshape(-1,h,movable.shape[-1])
    v=(null@z)&1
    assert v.shape[-1]<=32
    W=v.astype('uint32')@(np.uint32(1)<<np.arange(v.shape[-1],dtype='uint32'))
    r=np.zeros(len(W),int)+h-len(null)
    for j in range(len(null)):
        col=W[:,j].copy()
        r+=col!=0
        q=W[:,j+1:]
        q^=np.where((q & (col&-col)[:,None])!=0,col[:,None],0)
    return r
def sparse_search(k,goal=89,lim=150):
    """Keep x1 and x2 intact. On the second block only the m6 column
    depends on the bank translation of x3 for fixed x0 translation."""
    x,y=ends(words,k)
    raw,base,X,fan,gates=dataset(k,4,pad=False)
    D=raw[:1472].reshape(92,16,30)
    idx,_=colbasis((D^D[:,:1]^D[:1]^D[:1,:1]).reshape(-1,30))
    Z=D[:,:,idx].copy()
    for b in range(4):
        j=np.arange(16);hi=j[(j>>b&1)==1];Z[:,hi]^=Z[:,hi^(1<<b)]
    assert not Z[:,[9,11,13]].any()
    high=(np.arange(93)+(gd(x[::16])@(1<<np.arange(5)))*128)
    u=high[:-1]^high[-1]
    bank=(np.bitwise_count((np.arange(4096)[:,None]&u[None,:]).astype('u4'))&1).astype('u1')
    pcs=(np.arange(64)[:,None]>>np.arange(6)&1).astype('u1')
    best=200;hist=Counter()
    for a0 in range(1,lim+1):
        alpha=bank[a0].reshape(-1,1)
        for flip in (True,False):
            a=alpha^int(flip)
            F=Z[:,[8,10,12,14,15]].copy()
            F[:,3]^=a*Z[:,15]
            F=F[1:]^F[:1]
            T=(Z[:,6]^a*Z[:,7])^(bank[:,:,None]*(Z[:,14]^a*Z[:,15]))
            qr=partial_rank(F,T[:,1:]^T[:,:1])
            hist.update(map(int,qr))
            for a3 in np.flatnonzero(qr<=goal):
                ss=[a0,0,0,int(a3)]
                raw,base,X,fan,gates=dataset(k,4,1473,None,ss,False)
                Y,basis,P,Q=sparseblocks(X,[0,0],flip)
                assert rr(Y[:,Q])==int(qr[a3])
                def mods(j):
                    return (Y[None,1:,j,:]^(pcs@Y[1:,Q,:]).transpose(1,0,2)&1)
                arr=np.empty((64,64,91,32),'u1')
                arr[:,:,:,:16]=mods(2)[:,None]
                arr[:,:,:,16:]=mods(4)[None,:]
                r=partial_rank(Y[1:,[1,3,5,7]],arr)
                if int(r.min()+qr[a3])<best:
                    best=int(r.min()+qr[a3])
                    log('low-ranks',k,best,ss,flip,int(qr[a3]),int(r.min()))
                for i in np.flatnonzero(r<=goal):
                    shifts=list(divmod(int(i),64))
                    yield dict(k=k,shears=ss,flip7=flip,shifts=shifts,ranks=[int(r[i]),int(qr[a3])],
                               Q_samples=dict(hist))
    log("search completed",k,best,hist)

def odd_group(X,seed,dt):
    # Generalize follower93.odd to arbitrary row count, block and width.
    H,L,m=X.shape
    M=X[1:].reshape(H-1,L*m)
    phi=l._gf2_nullspace(M);d=len(phi);log0=np.zeros(64,'i4')
    assert d>=dt and (m*L-dt)%2==1
    F=np.ascontiguousarray(phi.reshape(-1,L,m).astype('u4')@(np.uint32(1)<<np.arange(m,dtype='u4')),dtype='u4')
    buf=np.zeros((256,3),'u4')
    n=f.ranklib.plane84(m,L,d,dt,32,seed,6,F.ctypes.data,buf.ctypes.data,log0.ctypes.data)
    if n==0:raise ValueError(('pool',seed,log0[dt]))
    assert 2*n+1==m*L-dt
    ps=buf[:n].astype(int).tolist()
    B=np.array([np.outer(unpack(z,L),unpack(s,m)).ravel() for s,a,b in ps for z in [a,b]],'u1').T
    R=l._gf2_nullspace(np.vstack([B.T,M]));assert len(R)==dt
    allq=l._gf2_nullspace(B.T);assert len(allq)==dt+1
    extra=next(cc for cc in allq if np.any((M@cc)&1))
    yy=np.vstack([R,extra]).reshape(dt+1,L,m).astype('u4')@(np.uint32(1)<<np.arange(m,dtype='u4'))
    return ps,B,M,yy,log0[:dt+1].tolist()
def share(a,b,m,ca,cb):
    for y in ca:
        for z in cb:
            B={};cond=f.lincond(a,y,m)+f.lincond(b,z,m)
            for u in cond:add(B,u&((1<<m)-1),u>>m)
            s=0
            for j in sorted(B):
                row,rhs=B[j]
                if (row&s).bit_count()%2!=rhs:s|=1<<j
            if all((t0&s).bit_count()%2==t0>>m for t0 in cond):return y,z,s
    raise ValueError('common fan')
def finish_group(X,res,s,y,fan,cols):
    ps,B,M,_,_=res
    B=np.column_stack([B,np.outer(unpack(y,len(cols)),unpack(s,len(fan))).ravel()])
    H=l._gf2_solve_mat(B,M.T)
    z=[(v,a,b,pack(H[2*i])<<1,pack(H[2*i+1])<<1) for i,(v,a,b) in enumerate(ps)]
    tail=pack(H[-1])<<1
    f.matcheck(X,z+[(s,y,0,tail,0)])
    return dict(pairs=[(xor(fan,v),a,b,F,G) for v,a,b,F,G in z]),tail
def sjoin(row,seed):
    k=row['k'];flip=row['flip7']
    raw,base,X,fan,gates=dataset(k,4,1473,None,row['shears'],False)
    Y,basis,P,Q=sparseblocks(X,row['shifts'],flip)
    assert [rr(Y[:,P]),rr(Y[:,Q])]==row["ranks"]
    h=odd_group(Y[:,P],seed,7);i=odd_group(Y[:,Q],seed+1,7)
    a,b,s=share(h[3],i[3],16,[2,4,6],range(1,64))
    g,F=finish_group(Y[:,P],h,s,a,fan,P)
    u,G=finish_group(Y[:,Q],i,s,b,fan,Q)
    groups=[t.mapped(bl['pairs'],[basis[j] for j in cols]) for bl,cols in [(g,P),(u,Q)]]
    groups[-1].append((xor(fan,s),xor([basis[j] for j in P],a),xor([basis[j] for j in Q],b),F,G))
    assert all(not ((p[1]|p[2])&sum(1<<j for j in (9,11,13))) for p in sum(groups,[]))
    ops,meta=follow_emit(k,1473,raw,base,gates,groups,[[3,5,7],[6,10,12,14,15]],flip)
    return ops,dict(meta,row=row,seed=seed,shared=[a,b,s])
def short20(k,A,physical=words):
    row=rows[k]
    raw,base,X,fan,gates=dataset(k,4,A,row['axes'],physical=physical)
    assert len(fan)==20
    Y,basis,P,Q,R=balancedblocks(X,row['shifts'])
    g=f.group(Y,P,fan,10,89)
    q=odd_group(Y[:,Q],91,11)
    r=odd_group(Y[:,R],43,11)
    a,b,s=share(q[3],r[3],20,[1,2,3],range(1,32))
    u,F=finish_group(Y[:,Q],q,s,a,fan,Q)
    v,G=finish_group(Y[:,R],r,s,b,fan,R)
    groups=[t.mapped(bl['pairs'],[basis[j] for j in cols]) for bl,cols in [(g,P),(u,Q),(v,R)]]
    groups[-1].append((xor(fan,s),xor([basis[j] for j in Q],a),xor([basis[j] for j in R],b),F,G))
    ops,meta=follow_emit(k,A,raw,base,gates,groups,[P[2:],Q[2:],R],False)
    return ops,dict(meta,codim=[10,11,11],shared=[a,b,s],axes=row["axes"],shifts=row['shifts'])

def planes8(k,A,sh=(),seed=732,physical=words):
    raw,base,X,fan,gates=dataset(k,3,A,None,sh,pad=A!=1473,physical=physical)
    assert fan==[1<<i for i in range(30)]
    ww,st=f.solve84(X[:,1:],[18,16],seed,8,2)
    return raw,base,[(s,a<<1,b<<1,F,G) for s,a,b,F,G in ww],gates

def livebasis(base,ev,targets,H,n,rng,hints,pool=0):
    """Fill all 78 slots, steering the last part to contain n entire writes."""
    q=base.copy()
    cap=len(base)+78
    mask=(1<<H)-1
    goals=[v for p in targets[:n] for v in p[3:]]
    anchors=[]
    hops={};initial=list(base)[1:]
    def create(a,b,v):
        w=50+len(q)-len(base)
        q[w]=v;ev.append(('new',w,a,b,v))
    assert rank([v&mask for v in base.values()]+[(a&b)&mask for a,b in itertools.combinations(base.values(),2)])>=len(base)+pool
    while len(anchors)<pool:
        a,b=[sum(1<<w for w in initial if rng.integers(2)) for _ in range(2)]
        v=c.flin(a,q)&c.flin(b,q)
        if solve(lookup(q,mask),v&mask) is None:
            create(a,b,v);anchors.append(v&mask)
    while len(q)<cap:
        d=len(q);B=lookup(q,mask)
        need=[v for v in goals if add(B,v) is None]
        if len(need)<cap-d:
            for _ in range(120):
                a,b=[sum(1<<w for w in q if w!=128 and rng.integers(2)) for _ in range(2)]
                v=c.flin(a,q)&c.flin(b,q)
                if solve(B,v&mask) is None:
                    create(a,b,v);break
            else:raise ValueError("basis")
            continue
        assert d+len(need)==cap
        if hints is not None and str(d) in hints:
            retries,hop=hints[str(d)]
            for _ in range(retries):rng.integers(1,(1<<62)-1)
            got=l._steer_call(H,q,need,rng,-hop,1)
            assert got and got[3]==hop
        else:
            for retries in range(12):
                got=l._steer_call(H,q,need,rng,min(12_000_000,max(10000,1<<max(0,H-cap-d+3))),1)
                if got:break
            assert got,(d,H)
            if got[3]>100000 or retries:log('steer',H,d,retries,got[3])
        hops[str(d)]=[retries,got[3]]
        create(*got[:3])
    return q,anchors,hops

def lead8(k,A,n,sh=(),seed=732,hints=None,source=None):
    if source is None:src=planes8(k,A,sh,seed)
    else:src=source
    raw,base,ps,gates=src
    H=len(raw)//8;Htrue=(A+7)//8;mask=(1<<H)-1
    free=[v&mask for v in base.values()]
    order=l.ctypes.c_int*len(ps)
    ordv=order()
    rk=l.lib.order_greedy_suf_192(len(ps),len(base),l._pack192(free),l._pack192([v for p in ps for v in p[3:]]),n,300,seed,ordv)
    pending=[ps[i] for i in ordv]
    rng=np.random.default_rng(seed)
    ev=c.low_group([3,5,6,7],[46,47,48,49])
    # c.low_group uses four public low bits, but all masks here are below 8.
    low=ev[:]
    q,pool,hops=livebasis(base,ev,pending,H,n,rng,hints,23 if k==0 else 0)
    anchors=[]
    if not k:
        count=7 if A==1346 else 6
        anchors=l._intersect_spans(pool,free+[v for p in pending[17:] for v in p[3:]],H)[:count]
        assert len(anchors)==count
    if k and A==1473:anchors=[v&mask for v in list(q.values())[14:17]]
    stalls=[];j=0
    while pending:
        B=lookup(q,mask);more=[]
        for p in pending:
            if all(solve(B,v) is not None for v in p[3:]):emit_pairs(q,ev,[p],H)
            else:more.append(p)
        if not more:break
        pending=more
        targets=[v for p in more for v in p[3:]]
        keep=l._intersect_spans([v&mask for v in q.values()],free+targets,H)
        halves=[v for v in targets if solve(B,v) is not None]
        protect=anchors+halves+keep
        if rank(protect+free)==len(q):stalls.append(j)
        t0=drop(q,base,ev,protect,H,Htrue)
        B=lookup(q,mask)
        need=[v for v in targets if solve(B,v) is None]
        for r in (1,3,7,10):
            got=l._steer_call(H,q,need[:r],rng,200000,1)
            if got:break
        assert got
        a,b,v=got[:3]
        q[t0]=v;ev.append(('new',t0,a,b,v));j+=1
    term=l._terminal_185(base,q,Htrue)
    log('stream',k,A,n,len(ps),'high',78+j,'stalls',stalls,'terminal',term is not None)
    if term is None:raise ValueError("terminal")
    ev.extend(c.finish_low(low));ev.extend(term)
    ops,meta=body(k,3,raw,base,ev,gates)
    return ops,dict(meta,hops=hops,stalls=stalls,n=n,shear=list(sh),suffix_rank=rk,seed=seed)
def rolling0(pairs,anc=5,hints=None,verbose=False):
    """Late quadratic anchors. Find independent quadratic functions inside
    live+future, and keep their *current* components modulo pending writes.
    Based on the #100 Apache-2.0 cache89 solver (see its NOTICE)."""
    r=rows[0];seed,n,_,start,lim,pool,cut=r['sched']
    G=[pack(col) for col in gd(words[::8,:5]).T]
    record={};calls=0;watch=[];targets=[];added=[]
    def steer(h,q,g,rng,bud,workers,mask=1):
        nonlocal calls
        calls+=1
        if hints and str(calls) in hints:
            step=hints[str(calls)]
            if step==0:
                rng.integers(1,(1<<62)-1);record[str(calls)]=0;return None
            bud=-step
        got=l._steer_call(h,q,g,rng,bud,1,mask)
        if bud<0:assert got
        record[str(calls)]=got[3] if got else 0
        return got
    def rolling(live,pending,protect,anchors,free):
        # If z = q + t with q live and t in pending, maintain precisely q.
        # Different decompositions differ by a protected vector.
        s=span(pending)
        for v in live:add(s,v,v)
        B=span(protect+free);dim=len(B)
        for z in targets:
            val=solve(s,z)
            assert val is not None,("lost",len(watch),z)
            if add(B,val) is None:protect.append(val)
        if len(watch)>=58 and len(B)<len(live)-4 and len(targets)<11-anc:
            V=free+anchors
            Q=span(V+[a&b for a,b in itertools.combinations(V,2)])
            U=span(V+targets)
            choices=l._intersect_spans([x for x,_ in Q.values()],live+pending,184)
            for z in choices:
                if add(U,z) is not None:continue
                val=solve(s,z)
                assert val is not None
                if add(B,val) is None:protect.append(val)
                targets.append(z);added.append(len(watch))
                if len(B)>=len(live)-2 or len(targets)>=11-anc:break
        watch.append([dim,len(B),len(s)])
        if verbose and (len(watch)<11 or len(watch)%10==0):log('anchor scan',len(watch),watch[-1],len(targets))
        return protect
    # Inject a hook only at the live eviction boundary. The installed module
    # and all #100 files stay untouched. Re-run every solve and gate emission.
    text0=(SRC/'cache89.py').read_text('utf8')
    marker='protect = anchors_184 + ready_halves + keep_basis'
    assert text0.count(marker)==1
    code=text0.replace(marker,marker+'\n        protect = rolling(live_184, R_vecs, protect, anchors_184, free184)')
    env={}
    exec(compile(code,'<D-CHEM-0038-rolling>','exec'),env)
    env.update(_steer_call=steer,rolling=rolling)
    ops,meta=env['compile_leader_38'](words,0,G,sched_seed=seed,n_threads=1,n_pref_lock=n,
        n_keep_anc_override=anc,prefix_start=start,budget=lim,pairs_cached=pairs,verify=False,
        pool=pool,cut=cut,hop=r['hops'])
    meta.pop("elapsed_s")
    assert meta["n_term"]==0 and len(targets)>=4
    return ops,dict(meta,initial_anchors=anc,reserve_steps=added,reserve_witnesses=[hex(x) for x in targets],ranks=watch),record
def rectangular(X):
    """Two outputs and an odd number of low terms. Adapted from
    D-CHEM-0032 simple_pairs (Apache-2.0), even number of outputs."""
    H,L,m=X.shape
    assert not m%2
    P=[]
    for j in range(0,m,2):
        u,v=(c.vals(X[:,:,b]) for b in [j,j+1])
        if L%2:
            P.append((3<<j,1,2,u[0],v[1]));u[1]^=v[1];v[0]^=u[0]
            I=[[1]+list(range(2,L)),[0]+list(range(2,L))]
        else:I=[list(range(L))]*2
        for arr,ls,s in [(u,I[0],1<<j),(v,I[1],2<<j)]:
            for a,b in zip(ls[::2],ls[1::2]):P.append((s,1<<a,1<<b,arr[a],arr[b]))
    return P
def dense(k,w,sh=(),mixed=(),conjugate=False):
    """M16 full 4+4+4+3 block factorization or M32 complete dual banks.
    Each mixed tuple (high bit, low bit, destination low bit) computes
    an address-dependent transvection. All source and destination sets
    are disjoint. The shared controls are used in many later products.
    """
    assert k>0 and w in (4,5)
    M=1<<w;H=1472//M
    raw,base,X,fan,gates=dataset(k,w,1473,None,sh,False)
    assert fan==[1<<i for i in range(30)]
    if conjugate:
        x,y=ends(words,k)
        raw[:,12]^=(x[:,0]&x[:,1]&1)^(y[:,0]&y[:,1]&1)
        assert not sh and not mixed
    assert not set(b for a,b,d in mixed)&set(d for a,b,d in mixed)
    ix=np.arange(1473)
    for a,b,d in mixed:
        assert w<=a<11 and b<w and d<w
        ix^=(((np.arange(1473)>>a)&(np.arange(1473)>>b))&1)<<d
    raw=raw[ix]
    D=raw[:1472].reshape(H,M,30)
    X=D^D[:,:1]^D[:1]^D[:1,:1]
    for b in range(w):
        j=np.arange(M);hi=j[(j>>b&1)==1];X[:,hi]^=X[:,hi^(1<<b)]
    cols=[[1,3,7,11],[2,12,13,14],[4,5,10,15],[8,6,9]] if w==4 else [list(range(1,32))]
    groups=[]
    for j,L in enumerate(cols):
        V=X[:,L]
        if len(L)==4:
            ps,st=f.solve84(V,[16,14,12],947+j,8,2)
        else:ps=rectangular(V)
        groups.append(t.mapped(ps,[1<<i for i in L]))
    # Extend the high basis with one disposable tail direction. Free the
    # tail slot before forming low products. The singleton has zero low.
    q,ev=highgen(base,H)
    B=lookup(q);tail=46+len(ev)
    for a,b in itertools.combinations(list(q)[1:],2):
        v=q[a]&q[b]
        if solve(B,v) is None:
            ev.extend([('new',tail,1<<a,1<<b,v),('M',tail,[(a,b)])]);break
    else:raise ValueError("tail")
    lowcount=0
    for cols0,group in zip(cols,groups,strict=True):
        live={1<<i for i in range(w)}
        low=[]
        for i in cols0:
            if i in live:continue
            u,v=f.factors(i,sorted(live))
            low.append(('low',i,u,v,tail+len(low)));live.add(i)
        lowcount+=len(low)
        ev.extend(low);emit_pairs(q,ev,group,H);ev.extend(c.finish_low(low))
    ev.extend(l._terminal_185(base,q,H+1))
    G=c.gauged(5)
    V=[('CCX',11,18,25)] if conjugate else []
    mix_ops=[]
    for j,(a,b,d) in enumerate(mixed):
        if w==5:
            assert 127-j>=tail+lowcount
            mix_ops.extend([('CCX',a,b,127-j),('CX',127-j,d)])
        else:mix_ops.append(('CCX',a,b,d))
    ops,meta=c.compiler(5,w,raw,out,base,ev,[],[])
    ops=G+V+gates+mix_ops+ops
    if w==5:
        r=sum(u[0]=='HMR' for u in ops)
        for j,(a,b,d) in enumerate(mixed):
            ops.extend([('CX',127-j,d),('HMR',127-j,r+j),('CZ',a,b,r+j)])
    else:ops.extend(mix_ops[::-1])
    ops+=gates[::-1]+V+G
    return ops,dict(meta,groups=list(map(len,groups)),conjugated=conjugate,mixed=mixed,
                    shear=sh,extra=len(V)*2+len(mixed)*(2 if w==4 else 1))
def adapt_clear(ops,indirect):
    """Clear the quadratic parent before its cubic child. Last flag
    controls either a direct CCZ or a compute/read/uncompute sandwich."""
    cp=ops[:]
    ix=[i for i,a in enumerate(ops) if a[0]=='HMR']
    first,last=ix[-4],ix[-1]
    bit0=ops[first][-1];bit1=ops[last][-1]
    assert ops[first:first+2]==[('HMR',49,bit0),('CZ',46,2,bit0)]
    assert ops[last:last+2]==[('HMR',46,bit1),('CZ',0,1,bit1)]
    cp[first:first+2]=[('HMR',46,bit0),('CZ',0,1,bit0)]
    repair=[('CCZ',0,1,2,bit1)]
    if indirect:repair=[('CCX_IF',0,1,46,bit1),('CZ',46,2,bit1),('CCX_IF',0,1,46,bit1)]
    cp[last:last+2]=[('HMR',49,bit1)]+repair
    return cp
def invariants(k):
    x,y=ends(words,k)
    a=public(np.vstack([x,y]))
    diff=lambda v:(v^(v>>1473))&((1<<1473)-1)
    w=a[11:]
    L=rank(map(diff,w))
    V=[diff(v) for v in w]+[diff(v&u) for v,u in itertools.combinations(w,2)]
    V.extend(diff(v&u) for v in w for u in a[:11])
    assert len(V)==1015
    R=rank(V)
    return dict(linear_nullity=35-L,quadratic_rank=R,quadratic_nullity=1015-R)
def incidence(k):
    """Exact point incidences for the M8 quotient, extending the #84
    argument to this particular transition."""
    raw,base,X,fan,gates=dataset(k,3,pad=False)
    assert fan==[1<<i for i in range(30)]
    M=X[1:,1:].reshape(183,210)
    N=l._gf2_nullspace(M)
    assert N.shape==(27,210)
    # Coordinates of rank-one a tensor s in the 27-dimensional quotient.
    Y=[[pack(v) for v in N[:,30*j:30*j+30].T] for j in range(7)]
    F=[[xor([d[i] for d in Y],a) for i in range(30)] for a in range(128)]
    counts=Counter();inside=0;points=0
    for a in range(1,128):
        B={};kernel=[]
        for i,v in enumerate(F[a]):
            h=add(B,v,1<<i)
            if h is not None:kernel.append(h)
        for tag in range(1,1<<len(kernel)):
            s=xor(kernel,tag);points+=1
            q=[xor(f0,s) for f0 in Y]
            if rank(q)!=6:inside+=1
            for b in range(1,128):
                if b<(a^b):counts[xor(q,b)]+=1
    assert 0 not in counts and inside==0 and max(counts.values())<92
    # For one common mixed axis p, annihilate p in the low space.
    cols=np.ascontiguousarray(M.reshape(183,7,30))
    # Remove the value at bank 0 before discarding the first row.
    ff=[(v>>1&((1<<183)-1))^((v&1)*((1<<183)-1)) for i,v in base.items() if i!=128]
    C=[[pack(v) for v in cols[:,j,:].T] for j in range(7)]
    ranks=Counter()
    for a in range(1,128):
        p=next(bits(a))
        V=[u^(v if a>>j&1 else 0) for j,d in enumerate(C) if j!=p for u,v in zip(d,C[p])]
        ranks[(rank(V),rank(V+ff))]+=1
    return dict(centered_rank=210-len(N),internal_points=points,internal_planes=inside,
             incident=sum(counts.values()),max_incident=max(counts.values()),cosets=len(counts),
             common_axis_ranks={str(k):v for k,v in sorted(ranks.items())},
             actual_W_min=93,total_min=93+4+184-len(base))
def orbit_proof(k):
    """Every color class of six banks has original mixed output span.
    Count equal-shift pair annihilators in a fixed output chart."""
    result=orbit_check(k)
    x,y=ends(words,k)
    D=dbits(x^y)[:1472].reshape(92,16,30)
    Y=D^D[:,:1]^D[:1]^D[:1,:1]
    idx,fan=colbasis(Y.reshape(-1,30));m=len(idx)
    V=Y[:,1:,idx].astype('u4')@(np.uint32(1)<<np.arange(m,dtype='u4'))
    freq=Counter()
    for i,j in itertools.combinations(range(92),2):
        Q=span((V[i]^V[j]).tolist())
        K=[]
        for a in range(m):
            if a in Q:continue
            u=1<<a
            for b in sorted(Q):
                if (Q[b][0]&u).bit_count()%2:u^=1<<b
            K.append(u)
        for u in range(1,1<<len(K)):freq[xor(K,u)]+=1
    result.update(max_pairs_one_annihilator=max(freq.values()),pair_count=4186)
    return result
import math
def counting():
    """Power-of-two upper bounds. The projected tables are uniform only in
    the counting experiment. Never use these as numerical-table proofs."""
    def gl(n):return ((1<<n)-1)*((1<<n)-2)//6
    m=30;result={}
    for w,n,e,shears in [(3,183,13,39),(4,91,12,48),(5,45,6,30)]:
        L=(1<<w)-1;low=L-w
        entropy=n*m*L
        def atoms(d):
            return ((1<<m)-1)*(((1<<d)-1)*((1<<L)-1)+6*gl(d)*gl(L))
        def upper(N,W):
            if W<0:return 0
            return (W+1)*pow(N,W)//math.factorial(W)
        W0=next(i for i in range(1,500) if upper(atoms(n),i)>=1<<entropy)
        def sep(t,allow):
            total=0
            for d in range(e,n+1):
                # Fewer than 4*2^((d-e)(n-d)) high subspaces through free wires.
                N=1 if d in (e,n) else 4<<((d-e)*(n-d))
                total+=N*min(1<<(m*L*d),upper(atoms(d),t-(d-e)-low))
            return (total<<allow).bit_length()-entropy
        def depth(T,K,simultaneous=False):
            # Two independent product layers. No feedback within a layer.
            # A change of basis inside a plane changes only linear terms.
            total=0
            for d in range(e,n+1):
                W=T-low-(d-e)-K
                if W<0 or (simultaneous and d-e+low+K>82):continue
                N=1 if d in (e,n) else 4<<((d-e)*(n-d))
                # Simpler integer upper bounds, replace each 2^j-1 by 2^j.
                numer=N*(W+1) << (K*(2*(d+L)+m)+W*(2*(d+L+K)+m))
                total+=numer//(6**(W+K)*math.factorial(W)*math.factorial(K))
            return total
        t=n-e+low+W0
        data=dict(n=n,L=L,free_nonconstant=e,low=low,table_bits=entropy,free_shear_bits=shears,
            full_decoder_generic_ccx=t,W_threshold=W0,
            full_decoder_at_one_less_log2_ub=upper(atoms(n),W0-1).bit_length()-entropy,
            separated_log2_ub={str(v):[sep(v,0),sep(v,shears)] for v in [230,240,264,t-2,t-1]})
        sim=sum(depth(230,K,True) for K in range(83-low))
        data.update(resident_230_log2_ub=sim.bit_length()+shears-entropy)
        if w>3:
            logs={};total=0
            for K in range(100):
                total+=depth(230,K)
                z=total.bit_length()+shears-entropy
                logs[str(K)]=z
                if z>=0:break
            data.update(max_excluded_K=K-1,depth2_230_cumulative_log2_ub=logs)
        result[str(1<<w)]=data
    return result
def sparse_invariants(k):
    x,y=ends(words,k)
    d=dbits(x^y)
    _,fan=colbasis(mixes(d,16))
    masks=l._gf2_nullspace(np.array([unpack(z,30) for z in fan],'u1'))
    a=(dbits(x)@masks.T)&1
    diff=(d@masks.T)&1
    assert np.array_equal(diff,diff[::16][np.arange(1473)//16])
    B=np.column_stack([np.ones(93,'u1'),((np.arange(93)[:,None]>>np.arange(7))&1),gd(x[::16])]).astype('u1')
    J=(diff[::16,:,None]*B[:,None,:]).reshape(93,-1)
    K=l._gf2_nullspace(J)
    U=(((a[:,:,None]*B[np.arange(1473)//16,None,:]).reshape(1473,-1)@K.T)&1)
    V=U^U[::16][np.arange(1473)//16]
    affine=c.vals(B)
    delta=c.vals(diff[::16])
    min_rank=14
    for m in range(1,8192):
        v=xor(affine,m)
        min_rank=min(min_rank,rank(t0&v for t0 in delta))
    return dict(columns=J.shape[1],rank=rr(J),kernel=len(K),within_bank_rank=rr(V),
                affine_masks_tested=8191,min_masked_rank=min_rank)
def scan():
    """Recompute all ranks after permutation on each complete block.
    The random control samples iid 30-bit rows with the same gauge flags."""
    rng=np.random.default_rng(38)
    census={}
    for k,w in [(0,3),(1,3),(1,4),(4,4),(10,4),(12,4)]:
        x,y=ends(words,k)
        R=dbits(x^y)[:1472];M=1<<w;H=1472//M
        T=rng.integers(0,2,size=R.shape,dtype='u1')
        gauges=5 if k else 0
        log0={}
        cases=[[0]*w]+[[int(j==i)<<b for j in range(w)] for i in range(w) for b in range(11-w+gauges)]
        cases+=rng.integers(0,1<<(11-w+gauges),size=(64,w)).tolist()
        for name,D in [('fixed',R),('random',T)]:
            hist=Counter()
            for s in cases:
                ix,_=remap(k,w,None,s)
                d=D[ix[:1472]].reshape(H,M,30)
                Y=d^d[:,:1]^d[:1]^d[:1,:1]
                hi=rr(Y[:,1:])
                m=len(colbasis(Y.reshape(-1,30))[0])
                hist[(hi,m)]+=1
            log0[name]={str(key):v for key,v in sorted(hist.items())}
        census[f"B{k}_M{M}"]=dict(count=len(cases),**log0)
    return census


PARAM=Path('parameters.json')
PARS=json.loads(PARAM.read_text('utf8'))
TRACE=Path("circuits.jsonl.gz")
def selected(k):
    if k==0:
        config=PARS["rolling6"]
        op,st,h=rolling0(plane100(k),config["anc"],config["hops"])
        assert h==config["hops"]
        return op,st
    if k in (10,12,14):
        return sjoin(**PARS["sparse"+str(k)])
    return original(k)
def fixture(k,A):
    if k==0:return lead8(k,A,{1346:11,1219:19}[A],[3,8,65],hints=PARS["first"+str(A)])
    if k in (4,5,7,8):return short20(k,A)
    if k in (10,12,14):return short_follow(k,A,10,10)
    assert k==1
    return lead8(k,A,{1346:19,1219:27}[A],[3,1024,65],hints=PARS["lead"+str(A)])
def compile_shape(physical,k,A=None,seed=732):
    """Public entry point for 10/127/43 and 9/127/48 in the same family.
    Supply only uint8 physical angle words. The default derives the partial
    bank from the input itself. A longer source may supply its continuation.
    On a new table solve the prefix instead of trusting the saved hops.
    Raise on an unsupported chart or unsuccessful bounded search.
    """
    if A is None:A=len(physical)
    assert A in (1346,1219) and physical.shape[1:]==(75,) and 0<=k<15
    assert len(physical)>=A and physical.dtype==np.uint8 and int(physical.max())<128
    assert np.array_equal(gd(physical[:A]),gd(physical[:A:16,:5])[np.arange(A)[:,None]//16,np.arange(75)%5])
    if k in (4,5,7,8):
        try:op,st=short20(k,A,physical)
        except ValueError:op,st=short_follow(k,A,physical=physical)
    elif k in (10,12,14):op,st=short_follow(k,A,physical=physical)
    else:
        n=(11 if k==0 else 19)+(8 if A==1219 else 0)
        sh=[3,8,65] if k==0 else [3,1024,65]
        src=planes8(k,A,sh,seed,physical)
        op,st=lead8(k,A,n,sh,seed=seed,source=src)
    verify(op,k,A,st,physical)
    return op,st
def produce():
    """Stream one witness at a time. JSON op labels Z, CZ, CCZ, NEG carry
    a final HMR flag. CCX_IF also carries a final HMR flag. No binary codec.
    """
    hist={}
    with gzip.GzipFile("pending.jsonl.gz","wb",compresslevel=2,mtime=0) as ar:
        def save(label,k,A,ops,meta):
            line=json.dumps(dict(id=label,A=A,k=k,ops=ops),separators=(',',':'),default=int).encode()+b'\n'
            decoded=json.loads(line)
            proof=verify(decoded['ops'],k,A,meta)
            hist[label]=dict(**proof,logical_sha256=sha(line))
            ar.write(line)
            log(label,proof['expected_ccx_equiv'],proof['Q'])
        for k in (0,1,4,10,12,14):
            op,st=selected(k)
            save(f'pass_B{k}',k,1473,op,st)
            if k==1:
                for indirect in [False,True]:
                    save('CCX_IF' if indirect else 'CCZ_IF',1,1473,adapt_clear(op,indirect),st)
        for A in [1346,1219]:
            for k in (0,1,4,5,7,8,10,12,14):
                save(f'prefix_{A}_B{k}',k,A,*fixture(k,A))
            for k in (4,10):
                save(f'standalone_{A}_B{k}',k,A,*compile_shape(words[:A],k))
        save('B1_shear_M8',1,1473,*lead8(1,1473,10,[3,1024,65],hints=PARS['shear8']))
        for label,w,sh,z,conj in [('M16',4,(),(),False),('M16_shear',4,(128,7,256,3),(),False),
                    ('M16_feedback',4,(128,7,256,3),((4,0,1),),False),
                    ('M16_conjugate',4,(),(),True),('M32',5,(),(),False),
                    ('M32_feedback',5,(),((5,0,3),(6,1,4)),False)]:
            save('B1_'+label,1,1473,*dense(1,w,sh,z,conj))
        for k in (5,7,8,2,3,6,9,11,13):
            save(f'pass_B{k}',k,1473,*selected(k))
    Path("pending.jsonl.gz").replace(TRACE)
    dump("trace_index.json",hist)
    return hist
def audit(hist):
    seen=set()
    with gzip.open(TRACE) as src:
        for line in src:
            rec=json.loads(line)
            tag=rec['id']
            assert tag not in seen;seen.add(tag)
            assert sha(line)==hist[tag]['logical_sha256']
            p=verify(rec['ops'],rec["k"],rec["A"],hist[tag]["cost"])
            actual=json.loads(json.dumps(dict(**p,logical_sha256=sha(line))))
            assert actual==hist[tag],(tag,[k for k in actual if actual[k]!=hist[tag][k]])
    assert seen==set(hist)
    log("readback",len(seen))
def research():
    for k in (10,12,14):
        row=next(sparse_search(k))
        assert json.loads(json.dumps(row))==PARS["sparse"+str(k)]["row"]
    inv={str(k):invariants(k) for k in range(15)}
    extra={str(k):sparse_invariants(k) for k in (10,12,14)}
    for k in (10,12,14):
        assert inv[str(k)]["quadratic_nullity"]==70+extra[str(k)]["kernel"]
        assert extra[str(k)]["within_bank_rank"]==89
    orbits={str(k):orbit_proof(k) for k in (4,10,12)}
    assert all(v["max_pairs_one_annihilator"]<15 for v in orbits.values())
    x,y=ends(words,1)
    # Flipping the first control word at input leaves the gauge unchanged.
    # In the conjugated chart it changes the update on wire 25 iff bit
    # zero in lane one of the requested difference is set.
    diff_count=int(np.sum((x[:,1]^y[:,1])&1))
    assert diff_count>0
    for A in [1346,1219]:
        for k in [0,1]:
            raw,base,ps,gates=planes8(k,A,[3,8,65] if not k else [3,1024,65],physical=words[:A])
            assert len(raw)==8*((A+7)//8)
    return dict(invariants=inv,nonlinear_followers=extra,non_xor_witness_rows=diff_count,
        incidence={str(k):incidence(k) for k in (0,1)},orbit=orbits,counting=counting(),shear_scan=scan())
def run():
    import jsonschema
    schema=json.loads(SCHEMA.read_text("utf8"))
    discovery=json.loads(Path('discovery.json').read_text('utf8'))
    jsonschema.Draft202012Validator.check_schema(schema)
    jsonschema.Draft202012Validator(schema).validate(discovery)
    assert discovery['discovery_id']=='D-CHEM-0038'
    assert discovery['status_tag']=='VERIFIED'
    if 'portable' in sys.argv:
        for A in (1346,1219):
            for k in (4,10):
                op,st=compile_shape(words[:A],k)
                log("standalone",A,k,st)
        return
    if 'readback' in sys.argv:
        hist=json.loads(Path("trace_index.json").read_text())
    else:
        hist=produce()
        # Round-trip normalization of JSON lists and numeric keys.
        hist=json.loads(Path("trace_index.json").read_text())
    audit(hist)
    facts=research()
    costs=[hist[f"pass_B{k}"]['counts']['CCX'] for k in range(15)]
    assert costs==[280,270,270,270,225,225,270,225,225,270,176,270,176,270,176]
    assert all(hist[f"pass_B{k}"]['expected_ccx_equiv']==costs[k] for k in range(15))
    assert sum(costs)==3598
    for A,target in [(1346,[279,256,217,166]),(1219,[262,240,209,158])]:
        for k,tgt in zip((0,1,4,10),target):
            assert hist[f'prefix_{A}_B{k}']['counts']['CCX']==tgt
    refs=['gates77.py','leader.cpp','planes89.cpp','columns93.py','leader.py','cache89.py',
          'schedules.json','schedule.py','follow100.py','follower93.py','council96.py']
    refs={f:digest(SRC/f) for f in refs}
    stats=dict(status='VERIFIED',official_run=False,discovery='D-CHEM-0038',schema_valid=True,
        schema_sha256=digest(SCHEMA),discovery_sha256=digest(Path('discovery.json')),
        input_path=str(INPUT),input_sha256=digest(INPUT),words_sha256=sha(words.tobytes()),
        pins=refs,script_sha256=digest(Path(__file__)),parameters_sha256=digest(PARAM),
        guards={fn:digest(HERE.parent/fn) for fn in ('guard.py','limit.py')},
        trace_sha256=digest(TRACE),index_sha256=digest(Path('trace_index.json')),
        official_reference=dict(status='CERTIFIED',ccx=3603,score=259432880.4229087),
        pass_ccx=costs,total=sum(costs),delta=sum(costs)-3603,
        projected_score=(6439+2*sum(costs))*405*46.94576866177339,
        prefix_note='Pinned #100 prefixes use known continuation for invalid cells. Standalone runs use a linear completion derived from the truncated input alone. No #101 inputs.',
        logical_circuits=len(hist),directions=sum(x['transitions'] for x in hist.values()),
        max_Q=max(x['Q'] for x in hist.values()),negative_rejected=sum(len(x['negative_controls']) for x in hist.values()),
        all_errors={key:sum(s['errors'][key] for s in hist.values()) for key in ['selector','word','phase','scratch']},
        facts=facts,records=hist,
        cpu=dict(affinity=psutil.Process().cpu_affinity(),CUDA_VISIBLE_DEVICES=os.environ['CUDA_VISIBLE_DEVICES'],
            threads=1,build_peak_bytes=build,python=sys.version,numpy=np.__version__,elapsed_s=round(time.monotonic()-clock,3)))
    dump("receipt.json",stats)
    stats['cpu']['peak_RSS_bytes']=psutil.Process().memory_info().peak_wset
    assert stats['cpu']['peak_RSS_bytes']<880_000_000 and all(v==0 for v in stats['all_errors'].values())
    dump("receipt.json",stats)
    log("PASS",sum(costs),stats["logical_circuits"],stats["directions"],stats["negative_rejected"],stats["cpu"])
if __name__=="__main__":
    run()
