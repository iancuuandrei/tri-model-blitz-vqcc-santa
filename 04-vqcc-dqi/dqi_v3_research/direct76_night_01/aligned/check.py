# SPDX-License-Identifier: Apache-2.0
"""DQI #76. Two full prefix recurrences, at the exact B2 to exit-chart cut.
Apache-2.0 arithmetic sources by Syed Asad Ali and DQI contributors, as in
source76/NOTICE. Reference mask/corpus utilities from S3 council and #68.
Only in-memory local components. No builder, binary, verifier or prior main.
"""
from pathlib import Path
import sys, os, ast, json, zipfile, csv, io, hashlib, collections as coll
from functools import cache
from types import SimpleNamespace
import numpy as np
assert sys.flags.isolated and sys.flags.dont_write_bytecode and __debug__
assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
here = Path(__file__).resolve().parent
lab = here.parents[1]
src = lab/"source76"
chair = lab/"s3_chien_s2_council_01"/"chair"
ret = src/"stack/fixed_input/runs/20261119T020200Z-return-payments"
ref = lab.parent/"dqi_astra76_grandfusion_q889"
prior = lab.parent/"dqi_astra68_kernel_forge_aligned_depth2"/"kernel68.py"
sys.path.insert(0,str(chair))
import field_gate as fg
import native76 as native
from field_gate import M, mul, I, S, front, xor, lin, bits, planes
from front import km, ks, kr, ki, view, sq, sumw
import tensor as tt
from itertools import combinations
def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def digest(x):
    return hashlib.sha256(json.dumps(x,separators=(",",":"),sort_keys=True).encode()).hexdigest()
def pick(path,names,env,drop=()):
    tree=ast.parse(path.read_text(encoding='utf-8-sig'))
    selected=[q for q in tree.body if isinstance(q,ast.FunctionDef) and q.name in names]
    assert set(q.name for q in selected)==set(names)
    for node in selected:
        node.body=[t for t in node.body if not (isinstance(t,ast.ImportFrom) and t.module in drop)]
    exec(compile(ast.Module(body=selected,type_ignores=[]),str(path),'exec'),env)
    return env
def declarations(path,names):
    tree=ast.parse(path.read_text(encoding='utf-8-sig'))
    rows={t.targets[0].id:ast.literal_eval(t.value) for t in tree.body
          if isinstance(t,ast.Assign) and isinstance(t.targets[0],ast.Name)
          and t.targets[0].id in names}
    assert set(rows)==set(names)
    return rows
with zipfile.ZipFile(ref/"evidence.zip") as arch:
    placement=json.loads(arch.read("isolated/stack/placement.json"))
    charges=list(csv.DictReader(io.StringIO(arch.read("isolated/receipts/accounting/charge_paths.csv").decode())))
    cached=json.loads(arch.read("isolated/stack/lowering.json"))["cached"]
charts={int(i):tuple(x["c"]) for i,x in placement["charts"].items()}
order=placement['order']
rows=tuple(range(7,17))
N=102414
pair=tuple(map(tuple,read(ret/"minorcircuit_22187.json")["terms"]))
assert len(pair)==62 and all(u and v and w for u,v,w in pair)
base=fg.base
wide=fg.tensor24(2048)
assert len(base)==42 and len(wide)==99
def cj(x): return x[0]^x[1],x[1]
def un(x):return x&4095,x>>12
def pack(x):return int(x[0])^(int(x[1])<<12)
def plus(x,y):return x[0]^y[0],x[1]^y[1]
def srt(x):return M.sqrt(x[0]^M.mul(2048,x[1])),M.sqrt(x[1])
def coord(width,fn):return tuple(fn(1<<i) for i in range(width))
def pull(m,cols):return sum(((c&m).bit_count()&1)<<i for i,c in enumerate(cols))
def split(j,a):return M.kappa(a)^M.kappa(j)
def L(a,x):return plus(M.kmul(charts[a],x),cj(x))
def scale(x,u):return M.kscale(x,u)
def joint(j,a,kind,h,n):
    x,y=un(h),un(n)
    z=srt(x)
    w=M.kmul(z,y)
    v=M.kmul(cj(z),y)
    p=plus(plus(w,v),L(a,w))
    if kind=='B':p=plus(w,scale(p,M.sqrt(split(j,a))))
    return pack(M.kmul(x,y))^(pack(p)<<24)
def headmap(a,z):
    return (4095&z)^M.mul(M.t_of(a),z>>12)^(z&~4095)
def radical(a,j,b):
    s=M.sqrt(b>>12)
    g=M.sqrt(M.t_of(a)^split(j,a)^2048)
    return M.sqrt(b&4095)^M.mul(g,s)^(s<<12)
def kernel12(k):
    assert k==12
    return base
def chart(a):
    t=plus(charts[a],(1,0))
    return dict(c=charts[a],d=(1,0),t=[t,*[(t[0]^M.inv(M.sqrt(split(j,a))),t[1]) for j in range(a)]])
# Execute only the mathematical helpers, with exactly the scheduled charts.
env=dict(cache=cache,M=M,F=SimpleNamespace(kmul=M.kmul,kinv=M.kinv,ksqrt=srt,sqrt=M.sqrt),
         kap=M.kappa,plus=plus,O=(1,0),Z=(0,0),sc=scale,cj=cj,make=chart,chart=chart,
         kernel=kernel12,_table=lambda path:pair,PAIR_FILE=ret/"minorcircuit_22187.json")
pick(ret/"aligned_wronskian.py",["norm","divide","residual","roots","coords","geometry"],env)
pick(ret/"aligned_native.py",["pull","pack","un","half_terms"],env,("tower_inverse",))
pick(ret/"rank_one_endpoint.py",["endpoint_terms"],env,("tower_inverse",))
jb=pick(src/"polarized_gf16_kernels.py",["_invert_gf2_cols","jb186_terms_for_pair"],
    dict(cache=cache,F12=SimpleNamespace(mul=M.mul,invert=M.inv,pow=lambda x,n:tt.pw(x,n)),
         _mc62_x2_terms_local=lambda:tuple((v,u,w) for u,v,w in pair)))["jb186_terms_for_pair"]
@cache
def bterms(j,a):
    k=split(j,a)
    terms=jb(k,M.sqrt(M.t_of(a)^k^2048))
    assert len(terms)==186
    return terms
def basis(terms,l,r,fn,m):
    xx=[sum(1<<(i*r+j) for j in range(r)) for i in range(l)]
    yy=[sum(1<<(i*r+j) for i in range(l)) for j in range(r)]
    z=[0]*m
    fg.accum(xx,yy,z,terms)
    assert all(0<u<(1<<l) and 0<v<(1<<r) and 0<w<(1<<m) for u,v,w in terms)
    actual=[0]*(l*r)
    for i,mask in enumerate(z):
        for j in bits(mask):actual[j]|=1<<i
    assert actual==[fn(1<<i,1<<j) for i in range(l) for j in range(r)]
    return l*r
def census():
    ce=src/'stack/code/confluent_ext.py'
    ext=next(n for n in ast.parse(ce.read_text(encoding='utf-8-sig')).body if isinstance(n,ast.ClassDef) and n.name=='Ext')
    code=ce.read_text(encoding='utf-8-sig')
    assert all(s in code for s in ("HOIST_NODES = tuple(range(3, 17))","s = 2 * a - 1; W1, W2 = words[s], words[s + 1]",
           "aligned.PAIR_FILE=","minorcircuit_22187.json","for bb in range(1, a):","for bb in reversed(range(1, a)):",
           "for a in range(1, 17):","for a in reversed(range(1, 17)):","if s - 2 >= self.FIRST_TEST:","FIRST_TEST = 17"))
    # Execute only old_double and its dispatch. No circuit constructor.
    ds=[n for n in ext.body if isinstance(n,ast.FunctionDef) and n.name in ('half','old_double','single')]
    assert len(ds)==3
    ns=dict(HOIST_NODES=tuple(range(3,17)),ALIGNED=rows,_kappa=M.kappa,F=SimpleNamespace(invert=M.inv))
    exec(compile(ast.Module(body=ds,type_ignores=[]),str(ce),'exec'),ns)
    class Trace:
        b=None
        RQ=SimpleNamespace(public_scale=lambda *args:None)
        half=ns['half']
        def plain_query(self,*args):self.plain+=1
        def joint_half(self,kind,h,n,d,e,j,a,reverse):
            assert (n,d,e)==(2*a-1,'carry',2*a) and h==2*j-(kind=='A')
            self.events.append((kind,j,h))
        def chart_enter(self,n,e,d,a,j):
            assert j==2 and (n,d,e)==(2*a-1,'carry',2*a)
            self.events.append(('enter',2,None))
    answer=[];total=coll.Counter()
    for a in rows:
        k=a-3
        expected=[('enter',2,None),('B',2,4)]+[(s,j,2*j-(s=='A')) for j in range(3,a) for s in 'AB']
        for rev in (0,1):
            t=Trace();t.events=[];t.plain=0
            args=(a,2*a-1,2*a,'carry')
            if not rev:ns['single'](t,range(33),*args)
            for j in (reversed(range(1,a)) if rev else range(1,a)):ns['old_double'](t,range(33),j,*args,reverse=bool(rev))
            if rev:ns['single'](t,range(33),*args,reverse=True)
            assert t.plain==4 and t.events==(expected[::-1] if rev else expected)
            total.update(s for s,j,h in t.events)
        answer.append(dict(a=a,label=order[a],W1=2*a-1,W2=2*a,carry="carry",
            head_slots=[h for s,j,h in expected if h is not None],steps_A=k,steps_B=k+1,source_panel_T=250+332*k,
            incoming_Q=[864,877 if a>=10 else 864],free_Q=[25,12 if a>=10 else 25]))
    assert total=={'enter':20,'A':170,'B':190}
    ledger={}
    for stage in ('extract','extract_return'):
        sel=[r for r in charges if r['stage']==stage]
        aligned=sorted(int(r['charged_static']) for r in sel if 'aligned_native.py:52/altered' in r['source_path'])
        enter=[int(r['charged_static']) for r in sel if '/chart_enter' in r['source_path']]
        assert aligned==[1660,14110,14110] and enter==[840]
        ledger[stage]=dict(aligned_T=sum(aligned),chart_enter_T=sum(enter),paths_T=aligned)
    assert cached=={'extract':1,'extract_return':1}
    seam=sum(int(r['charged_static']) for r in charges if 'seam76.py:15/handoff' in r['source_path'])
    assert seam==7*42
    assert order==[M.t_of(j)//2 for j in range(17)]
    done=0;entry=0;JB=0;trees=[]
    for a in rows:
        assert M.knorm(charts[a])==1
        entry+=basis(env['endpoint_terms'](a,False),24,24,
                   lambda x,y:pack(L(a,srt(M.kmul(un(x),un(y))))),24)
        for j in range(2,a):
            for typ in ("B" if j==2 else "AB"):
                terms=env["half_terms"](a,j,typ,True)
                assert len(terms)==166
                done+=basis(terms,24,24,lambda x,y:joint(j,a,typ,x,y),48)
                trees.append(digest(terms))
            JB+=basis(bterms(j,a),24,24,lambda x,y:pack(M.kmul(un(headmap(a,x)),un(y)))^
                      (pack(M.kmul(un(radical(a,j,x)),un(y)))<<24),48)
    return dict(rows=answer,forward_reverse_totals=dict(total),ledger=ledger,cached=cached,
           aligned_T=166*(total['A']+total['B']),panel_T=2*sum(x['source_panel_T'] for x in answer),
           held_norm_T=seam,order=order,source166_basis_pairs=done,source166_table_digest=digest(trees),
           endpoint_basis_pairs=entry,unaligned_B186_basis_pairs=JB)

def chartval(a,n,d):
    t=kr(km(n,d))
    c0,c1=charts[a]
    return km((c0,c1),t)^np.array([t[0]^t[1],t[1]])
def liftM(a,j,b,u):
    s=S[b[1]]
    g=M.sqrt(M.t_of(a)^split(j,a)^2048)
    return np.array([S[b[0]]^mul(g,s),s])^mul(view(b,a),u)
def populate():
    fixture=read(chair.parent/"receipts/fixtures.json")["VERIFIED"]
    H=np.load(chair.parent/"tmp/heads.npy",allow_pickle=False,mmap_mode='r')
    assert H.shape==(N,66) and fg.sha(H)==fixture["heads_hash"]
    assert order==fixture["order"] and fixture["weight_hist"][35]==2818
    heads=H.T.reshape((33,2,N))
    # Populate only the words at the two interfaces. This is the homogeneous
    # query recurrence in the real running carry, not the normalized variant.
    states=np.empty((10,2,6,N),dtype=np.uint16)
    flips=np.zeros((17,N),dtype=bool)
    counters=coll.Counter()
    pos=0
    witnesses=[]
    for xs,es in native.inputs(False):
        batch=xs.shape[1];r=slice(pos,pos+batch);h=heads[:,:,r]
        carry=np.zeros((2,batch),np.int32);carry[0]=1
        capture=(pos==102400-2818)
        if capture:
            assert xs.shape==(35,2818)
            w=mul(es,front.XU[xs]);z=mul(I[xs],w)
            # Superset of the four terminal source forms: raw g,g',f,f'
            # and both terms of the front hoist at the zero place.
            g=sumw(z);gp=sumw(mul(z,I[xs]));f=sumw(w);fp=sumw(mul(w,xs))
            witnesses.extend(planes([*h.reshape(66,-1),g,gp,f,fp]))
            A=np.array([g,np.ones_like(g),gp])
            witnesses.extend(planes(front.traverse(h[:4],A,False)))
            # The exact extra terminal map of hoist_block5 at z = 0.
            p0,a1,b1,c2=h[:4];q0=M.kappa(0);q1=M.kappa(1)
            mm=S[b1[0]]^mul(S[q1],S[b1[1]])^mul(S[c2[1]],b1[0])
            tt0=mul(q1,S[a1[1]]^S[c2[1]])^mul(mm,a1[0])
            hh0=mul(q1,S[p0[0]]^mul(S[q0],S[p0[1]]))^mul(q0,mm)^mul(tt0,p0[0])
            witnesses.extend(planes([tt0,mul(hh0,g)]))
        for a in range(3,17):
            raw=np.array([sumw(mul(row[xs],es)) for row in front.geo[a]]).reshape(2,2,batch)
            n=km(carry,raw[0]);d=carry
            init=mul(kr(raw[1]),M.sqrt(split(0,a)))^kr(raw[0])
            e=km(carry,init)
            for i,b in enumerate(h[:2*a-1]):
                j=(i+1)//2;k=split(j,a)
                if i%2:
                    e=e^mul(S[b[1]],n)
                else:
                    g=M.sqrt(M.t_of(a)^k^2048);s=S[b[1]]
                    x=np.array([S[b[0]]^mul(g,s),s])
                    e=mul(e^km(x,n),I[k])
                n,d=mul(d^km(view(b,a),n),I[k]),n
                if a>=7 and i==3:
                    states[a-7,0,:,r]=np.vstack((n,d,e))
                    if capture:
                        # Account for the hoist resident in future raw words
                        # alongside all earlier and later source heads.
                        ehoisted=mul(km(ki(carry),e),M.mul(split(0,a),split(1,a)))
                        witnesses.extend(planes([*raw[0],*ehoisted]))
                if a>=7 and i>=4:
                    counters['zero_post_query_n']+=int((~n.any(axis=0)).sum())
                    counters['zero_post_query_d']+=int((~d.any(axis=0)).sum())
            if a>=7:
                states[a-7,1,:,r]=np.vstack((n,d,e^chartval(a,n,d)))
            flip=~n.any(axis=0)
            if a<9:assert not flip.any()
            flips[a,r]=flip
            n,d=np.where(flip,d,n),np.where(flip,n,d)
            assert n.any(axis=0).all()
            u=ki(n)
            pa=view(km(d,u),a)
            arg=km(e,u);arg[0]^=S[pa[1]]
            pb=view(ks(ki(arg)),a)
            assert np.array_equal(pa,h[2*a-1]) and np.array_equal(pb,h[2*a])
            if a>=7:
                counters['zero_exit_d_before_swap']+=int((~np.any(states[a-7,1,2:4,r],axis=0)).sum())
                counters['zero_exit_n_before_swap']+=int(flip.sum())
            carry=u if a<16 else n
            if capture:
                witnesses.extend(planes(carry))
                witnesses.append(int.from_bytes(np.packbits(flip,bitorder="little").tobytes(),"little"))
                if 9<=a<=15:
                    v=kr(view(pb,a))
                    witnesses.extend(planes([mul(v[0],v[0]^v[1])^mul(2048,sq(v[1]))]))
        pos+=batch
    assert pos==N
    witnesses.append((1<<2818)-1)
    # Test simultaneously over the 2,818 physical trajectories of weight 35.
    r=slice(102400-2818,102400);u=np.zeros(2818,np.int32)
    extra=[]
    for j in range(3,16):
        u^=S[heads[2*j-1,1,r]]
        extra.extend(planes(mul(heads[2*j,:,r],u)))
    assert len(extra)==312
    rank0=tt.rank(witnesses);rank1=tt.rank(witnesses+extra)
    assert rank1-rank0==312,(rank0,rank1)
    # At a single row boundary the entire family is independent even after
    # adjoining all accumulated future heads, incoming carries and terminal jets.
    desc=dict(weighted=102400,historical=14,heads_sha256=fixture["heads_hash"],
            heads_rechecked=2*14*N,cut_sha256=fg.sha(states),
            active_swaps=[int(v.sum()) for v in flips],counts=dict(counters),
            rank_witness=dict(weight=35,rows=2818,linear_features=len(witnesses),
                rank_prior=rank0,rank_plus_M=rank1,extra_bits=rank1-rank0,
                adjacent_15_to_16_bits=11*24))
    return heads,states,desc
# Adjoints of the (xy,xy^2) map. In F-coordinates n = axis*a + b,
# the first outgoing scalar is U*a + sqrt(a)*Y0 + sqrt(b)*Y1.
# Transpose the unchanged 62-table via the nondegenerate trace pairing.
@cache
def dual():
    cols=coord(12,lambda x:sum(M.trace(M.mul(x,1<<i))<<i for i in range(12)))
    return cols,fg.columns_inverse(cols)
@cache
def fused_exit(a):
    axis=L(a,(1,0))
    assert axis[1]
    sk=M.sqrt(split(a-1,a))
    def xy(n):
        x=M.div(n[1],axis[1])
        return x,n[0]^M.mul(axis[0],x)
    def proj(z):
        x,y=xy(scale(L(a,z),sk))
        assert not y
        return x
    v=coord(24,lambda n:xy(un(n)))
    xx=[M.sqrt(x) for x,y in v];yy=[M.sqrt(y) for x,y in v];by=[y for x,y in v]
    t0=coord(24,lambda d:proj(srt(M.kmul(axis,un(d)))))
    t1=coord(24,lambda d:proj(srt(un(d))))
    tc,ti=dual()
    def scaled(z):return pack(scale(axis,z))
    terms=[]
    for nm,hm,w in pair:
        lo,hi=un(w)
        terms.append((pull(hm,xx),pull(lin(tc,lo),t0)^(lin(tc,hi)<<24),scaled(lin(ti,nm))))
    terms.extend((pull(u,yy),pull(v,t1),scaled(w)) for u,v,w in base)
    terms.extend((pull(u,by),v<<24,w) for u,v,w in base)
    assert len(terms)==146
    basis(terms,24,36,lambda n,y:pack(plus(scale(un(n),y>>24),scale(L(a,srt(M.kmul(un(n),un(y&0xffffff)))),sk))),24)
    return tuple(terms)


# Local wire indices. They match ordering within 70 source words, not global
# allocator IDs. Trajectories are packed in Python integers, one bit per lane.
def W(i):return tuple(range(24*i,24*i+24))
def K0(t):return t[:12]
def K1(t):return t[12:]
@cache
def linops(cols):
    r=fg.source_forms(cols,len(cols));n=len(r)
    ops=[]
    for i in range(n):
        j=next(j for j in range(i,n) if r[j]>>i&1)
        if i!=j:
            r[i],r[j]=r[j],r[i];ops.append(('SWAP',i,j))
        for j in range(n):
            if j!=i and r[j]>>i&1:
                r[j]^=r[i];ops.append(('CX',i,j))
    assert r==[1<<i for i in range(n)]
    return ops[::-1]
@cache
def fscale(t):return coord(12,lambda x:M.mul(t,x))
@cache
def spatial(a):return coord(24,lambda x:headmap(a,x))
@cache
def anew(a):return tuple((pull(u,spatial(a)),v,w) for u,v,w in wide)
@cache
def Blast(a):return tuple((pull(u,spatial(a)),v,w) for u,v,w in env["half_terms"](a,a-1,"B",True))
@cache
def normchange(a):return coord(24,lambda x:pack(srt(un(headmap(a-1,x)))))
@cache
def xlin(a,j):return coord(24,lambda x:radical(a,j,x))
SQ=coord(12,lambda t:M.mul(t,t))
SQD=coord(12,lambda t:M.mul(2048,M.mul(t,t)))
ROOT12=coord(12,M.sqrt)
@cache
def aligned_B(a,j):
    return tuple((pull(u,spatial(a)),v,w) for u,v,w in env["half_terms"](a,j,"B",True))
@cache
def first(a):
    sk=M.sqrt(split(2,a))
    return tuple((u,v,pack(scale(un(w),sk))) for u,v,w in env['endpoint_terms'](a,False))
@cache
def diag_axes(a):
    z0,z1,n0,n1,_,_,_,_,_,U,V=env['geometry'](chart(a)['t'][0])
    h=coord(24,lambda x:env['coords'](srt(un(headmap(a,x))),z0,z1))
    n=coord(24,lambda x:env['coords'](un(x),n0,n1))
    return h,n,U,V
@cache
def diag(a):
    # All A increments at this a have the identical two projections.
    h,n,U,V=diag_axes(a)
    terms=[]
    for i,c in enumerate((U,V)):
        terms.extend((pull(u,[v[i] for v in h]),pull(w,[v[i] for v in n]),
                      pack(scale(c,r))) for u,w,r in base)
    assert len(terms)==84
    basis(terms,24,24,lambda x,y:joint(3,a,'A',headmap(a,x),y)>>24,24)
    return tuple(terms)
class Slice:
    """CCX and CZ parity conjugations are fused, reversible linear maps explicit."""
    def __init__(self,a,reverse,h,entry):
        self.a=a;self.rev=reverse;self.ops=coll.Counter()
        self.before=864 if not reverse or a<10 else 877
        self.used=self.before;self.peak=self.before
        self.q=[0]*889
        self.bad_without=0
        self.measured=0
        self.h=h
        for i,z in enumerate(h[:2*a-1]):self.put(W(i),z)
        self.n,self.d,self.e=W(2*a-1),W(35),W(2*a)
        self.put(self.n+self.d+self.e,entry)
        # Fill spectators with nonzero signals. They never serve as helpers.
        for i in range(24*(2*a+1),840):self.q[i]=h[1][i%24]^h[2][(i+5)%24]
        if self.before==877:
            self.q[864]=h[1][3]
            v=[lin(h[2*a-2],row) for row in fg.source_forms(normchange(a),24)]
            w=[lin(v[:12],c) for c in fg.source_forms(SQ,12)]
            w=[r^lin(v[12:],c) for r,c in zip(w,fg.source_forms(SQD,12))]
            fg.accum(v[:12],v[12:],w,base)
            self.put(tuple(range(865,877)),w)
        self.orig=self.q[:]
    def get(self,x):return [self.q[i] for i in x]
    def put(self,x,values):
        for i,v in zip(x,values,strict=True):self.q[i]=v
    def allocate(self,r):
        assert self.used+r<=889
        t=tuple(range(self.used,self.used+r))
        assert not any(self.get(t))
        self.used+=r;self.peak=max(self.used,self.peak)
        return t
    def cx(self,x,y):
        assert not set(x).intersection(y)
        for i,j in zip(x,y,strict=True):self.q[j]^=self.q[i]
        self.ops["CX"]+=len(y)
    def mix(self,x,y,cols):
        assert len(cols)==len(x) and not set(x).intersection(y)
        for i,m in zip(x,cols):
            for j in bits(m):self.q[y[j]]^=self.q[i]
            self.ops['CX']+=m.bit_count()
    def change(self,t,cols,undo=False):
        assert len(t)==len(cols)
        ops=linops(cols)
        for k,l,r in (reversed(ops) if undo else ops):
            i,j=t[l],t[r]
            if k=='SWAP':self.q[i],self.q[j]=self.q[j],self.q[i]
            else:self.q[j]^=self.q[i]
            self.ops[k]+=1
    def scale_word(self,t,f):
        for s in (K0(t),K1(t)):self.change(s,fscale(f))
    def swap(self):
        for i,j in zip(self.n,self.d):self.q[i],self.q[j]=self.q[j],self.q[i]
        self.ops['SWAP']+=24
    def add(self,l,r,t,terms):
        assert len(set(l+r+t))==len(l+r+t)
        out=self.get(t)
        fg.accum(self.get(l),self.get(r),out,terms,self.ops)
        self.put(t,out)
    def retire(self,l,r,t,terms):
        assert len(set(l+r+t))==len(l+r+t) and t==tuple(range(self.used-len(t),self.used))
        # HMR -> zero; verify all coefficients of independent sign masks.
        self.ops["HMR"]+=len(t)
        z=self.get(t)
        self.put(t,[0]*len(t));self.used-=len(t)
        self.bad_without+=sum(x.bit_count() for x in z)
        self.measured+=len(t)
        fg.phase(self.get(l),self.get(r),z,terms,self.ops)
    def norm(self,make):
        # The held norm is exactly N(sqrt(view_{a-1}(PB_{a-1}))).
        b=W(2*self.a-2);p=K0(b);q=K1(b)
        self.change(b,normchange(self.a))
        t=self.allocate(12) if make else tuple(range(865,877))
        self.mix(p,t,SQ);self.mix(q,t,SQD)
        if make:self.add(p,q,t,base)
        else:self.retire(p,q,t,base)
        self.change(b,normchange(self.a),True)
    def scalar(self,j,undo=False):
        v=K1(W(2*j-1))
        if undo:self.change(v,ROOT12,True)
        for i in range(3,j):self.cx(K1(W(2*i-1)),v)
        if not undo:self.change(v,ROOT12)
        return v
    def halve(self,j,typ,mode):
        a=self.a;k=split(j,a);n,d,e=self.n,self.d,self.e
        w=W(2*j-(typ=='A'))
        if self.rev:
            if typ=='B':self.scale_word(e,k)
            self.swap();self.scale_word(d,k)
        if typ=='A':
            self.add(w,n,d,anew(a))
        elif mode=='aligned':
            if j in (2,a-1):
                self.add(w,n,d+e,aligned_B(a,j))
            else:
                z=self.allocate(24)
                self.cx(d,z)
                self.add(w,n,d+e,aligned_B(a,j))
                self.cx(d,z)
                self.diagonal(j,z)
                self.retire(w,n,z,anew(a))
        elif j==2:
            self.add(w,n,d+e,bterms(j,a))
        elif j==a-1:
            self.add(w,n,d+e,Blast(a))
        else:
            u=self.scalar(j)
            z=self.allocate(24)
            if mode=='coefficient':
                # Form U*b on coefficients, not a sampled value. M=X+U*b.
                for side in (K0,K1):self.add(u,side(w),side(z),base)
                self.change(z,spatial(a));self.mix(w,z,xlin(a,j))
                self.add(z,n,e,wide);self.add(w,n,d,anew(a))
                self.mix(w,z,xlin(a,j));self.change(z,spatial(a),True)
                for side in (K1,K0):self.retire(u,side(w),side(z),base)
            else:
                assert mode=='query'
                # Record only the B query difference P. Undo with its own
                # bilinear CZ signs, never by measuring the dirty d.
                self.cx(d,z)
                self.add(w,n,d+e,bterms(j,a))
                self.cx(d,z)
                for side in (K0,K1):self.add(u,side(z),side(e),base)
                self.retire(w,n,z,anew(a))
            self.scalar(j,True)
        if not self.rev:
            self.scale_word(d,M.inv(k));self.swap()
            if typ=='B':self.scale_word(e,M.inv(k))
    def diagonal(self,j,y):
        u=W(2*j-1)
        for t in range(3,j):self.cx(W(2*t-1),u)
        if not self.rev:
            h,n,_,_=diag_axes(self.a)
            for i in range(2):
                graph.append((self.a,j,i,line(self.get(u),h,i),line(self.get(y),n,i)))
        self.add(u,y,self.e,diag(self.a))
        for t in range(j-1,2,-1):self.cx(W(2*t-1),u)
    def run(self,mode,target):
        a=self.a
        if self.before==877:self.norm(False)
        plan=[(2,"B")]+[(j,k) for j in range(3,a-1) for k in "AB"]+[(a-1,"A"),(a-1,"exit"),(a-1,"B")]
        if mode=='aligned':plan.insert(0,(2,"init"))
        for j,k in (reversed(plan) if self.rev else plan):
            if k=="init":self.add(self.n,self.d,self.e,first(a))
            elif k=="exit" and mode=='aligned':self.diagonal(j,self.d)
            elif k=="exit":
                # Immediately before the final B, d still holds the old n.
                u=self.scalar(j)
                self.add(self.d,self.n+u,self.e,fused_exit(a))
                self.scalar(j,True)
            else:self.halve(j,k,mode)
        if self.before==877:self.norm(True)
        assert self.used==self.before and self.peak==(889 if self.before==877 else 888)
        for i in set(range(889))-set(self.n+self.d+self.e):assert self.q[i]==self.orig[i],(a,i)
        assert self.get(self.n+self.d+self.e)==target,(a,mode,self.rev)
        expected=186+(a-4)*(381 if mode=='coefficient' else 369)+99+146+166+42*(self.before==877)
        if mode=='aligned':expected=250+349*(a-3)+42*(self.before==877)
        assert self.ops['CCX']==expected,(a,mode,self.ops)
        assert self.measured==24*(a-4)+12*(self.before==877)
        return dict(a=a,sense='return' if self.rev else 'forward',T=self.ops['CCX'],peak=self.peak,
                    ops=dict(self.ops),omitted_payment_negative_coefficients=self.bad_without)
def panels(heads,states,mode):
    h=[planes(v) for v in heads]
    checks=[];ops=coll.Counter()
    for a in rows:
        enter,out=[planes(s) for s in states[a-7]]
        for rev in (False,True):
            g=Slice(a,rev,h,out if rev else enter)
            rec=g.run(mode,enter if rev else out)
            checks.append(rec);ops.update(rec['ops'])
    return dict(panels=checks,operations=dict(ops),T=ops['CCX'],extra_T=ops['CCX']-61440,
                peak_Q=max(t['peak'] for t in checks),tested_lanes=20*N,
                independent_HMR_coefficients=ops['HMR']*N,
                bit_discrepancies=0,sign_discrepancies=0,dirty_spectator_or_scratch_discrepancies=0)


def normal_form(vs):
    # Unique echelon basis of a binary projection space.
    v=list(vs);pos=0
    for i in range(23,-1,-1):
        m=next((k for k in range(pos,len(v)) if v[k]>>i&1),None)
        if m is None:continue
        v[m],v[pos]=v[pos],v[m]
        for j in range(len(v)):
            if j!=pos and v[j]>>i&1:v[j]^=v[pos]
        pos+=1
    assert pos==len(v)
    return tuple(v)
def rectangle():
    # Test #68's two formulas against #76's F2 ingredients on all linear and
    # quadratic Boolean monomials. The lift and the global grouping are new.
    out=pick(prior,['_mixed16','_toom64','_lin','plan'],dict(cache=cache,t=tt),('polarized_gf16_kernels',))
    out['leaf']=fg.GEN['OUTER2X2_GF4_11']
    sites=coll.Counter(j for a in rows for j in range(3,a-1))
    assert sum(sites.values())==75
    result={}
    for d,m,mod in ((4,3,19),(6,2,67)):
        terms,lincols=out['plan'](d,m)
        f=lambda x,y:tt.mul(x,y,d,mod)
        n=d*(m+2)
        def y(x):
            z=[(x>>(d*i))%(1<<d) for i in range(m+2)]
            return sum(f(z[i],z[m+k])<<(d*(2*i+k)) for i in range(m) for k in range(2))
        tests=[0]+[1<<i for i in range(n)]+[(1<<i)|(1<<j) for i,j in combinations(range(n),2)]
        for x in tests:assert y(x)==tt.value(terms,x)^lin(lincols,x)
        # Standard direct K lift. Common *subspaces* of head projections are
        # necessary even if one allows arbitrary invertible changes at each leaf.
        b=next(i for i in range(2,4096) if tt.pw(i,d)^i^1==0)
        phi=[tt.act([tt.pw(b,i) for i in range(d)],x) for x in range(1<<d)]
        assert all(M.mul(phi[x],phi[y])==phi[f(x,y)] for x in range(1<<d) for y in range(1<<d))
        deg=24//d;places=2*deg-1
        K=lambda x,y:fg.prod24(x,y,2048)
        for w in range(4096,4128):
            p=fg.powers(w,K,places)
            try:cols=fg.columns_inverse([K(z,phi[1<<i]) for z in p[:deg] for i in range(d)])
            except ValueError:continue
            break
        counts=coll.Counter()
        for u in range(places):
            r=fg.powers(u,f,deg)
            F=fg.source_forms([xor(f(x,(v>>(d*i))%len(phi)) for i,x in enumerate(r)) for v in cols],d)
            for a in rows:
                S0=normal_form([pull(x,spatial(a)) for x in F])
                for j in range(3,a-1):counts[j,S0]+=1
        assert sum(counts.values())==75*places
        result[f'OUT{m}x2_GF{1<<d}']=dict(leaf_T=len(terms),degree_2_basis=len(tests),
            common_K_hypothetical_T=places*len(terms),separate_K_T=2*m*99,
            common_head_via_three_F_evaluations_T=3*(24//d-1)*len(terms),
            direct_K_basis_generator=w,places=places,group_size_histogram=dict(coll.Counter(counts.values())),
            common_subspace_pairs=sum(n*(n-1)//2 for n in counts.values()))
    spurious=0
    for a,b in combinations(rows,2):
        t=M.t_of(a)^M.t_of(b)
        assert M.mul(t,t)^t
        spurious+=1
    # Capacities for disjoint complete rectangles on all repeated coefficients.
    # 2x2 GF16 at 33 and 3x2 GF16 at 50. 2x2 GF64 at 55 is weaker.
    def gain(n):
        best=[0]*(n+1)
        for i in range(1,n+1):
            best[i]=max(best[i-1],best[i-2]+33 if i>=2 else 0,best[i-3]+44 if i>=3 else 0)
        return best[-1]
    result.update(multiplicities_per_direction=dict(sites),incompatible_K_view_pairs=spurious,
        best_whole_rectangles_free_matching_saving_T=2*sum(gain(i) for i in sites.values()),
        mixed16_shared_unary_per_2xm_leaf='10m + 4(m+2) = 14m+8')
    return result

graph=[]
def line(word,proj,i):
    # Including the affine constant rules out any affine basis change as
    # well. Distinct restricted spans disprove equality on all legal shots.
    mask=(1<<2818)-1
    v=[(lin(word,z)>>(102400-2818))&mask for z in fg.source_forms([p[i] for p in proj],12)]+[mask]
    out={}
    for x in v:
        while x:
            k=x.bit_length()-1
            if k not in out:
                out[k]=x;break
            x^=out[k]
    for k in sorted(out):
        for j in out:
            if j>k and out[j]>>k&1:out[j]^=out[k]
    return tuple(out[k] for k in sorted(out))
def graph_report():
    assert len(graph)==170
    edges=coll.defaultdict(set)
    for a,j,i,u,v in graph:
        edges[u].add(v);edges[v].add(u)
    pairs=triples=0
    for u,v in combinations(edges,2):
        k=len((edges[u]&edges[v])-{u,v})
        pairs+=k*(k-1)//2
        triples+=k*(k-1)*(k-2)//6
    assert pairs%2==0
    return dict(terms_per_sense=len(graph),distinct_left=len({u for a,j,i,u,v in graph}),
                distinct_right=len({v for a,j,i,u,v in graph}),vertices=len(edges),
                affine_rank_histogram=dict(coll.Counter(len(x) for x in edges)),
                degree_histogram=dict(coll.Counter(len(x) for x in edges.values())),
                whole_2x2=pairs//2,whole_3x2=triples,weight35_rows=2818)
def algebra():
    # For 0!=lambda in K*, the scalar output parity of U*b has
    # 12 independent rows in the bilinear flattening, since K is a field.
    # Check every F input multiplier and the two-dimensional faithful action.
    assert len({M.mul(u,1) for u in range(4096)})==4096
    rank_by_r=[(24-r)+24*(1-2**(-r)) for r in range(1,25)]
    rank_scalar=[(12-r)+24*(1-2**(-r)) for r in range(1,13)]
    assert max(rank_by_r)==42.5 and max(rank_scalar)==30.5
    return dict(depth1_M_joint_per_symbol_bound=max(rank_by_r),
          retained_dual_dimension=1+rank_by_r.index(max(rank_by_r)),
          depth1_scalar_independent_per_symbol_bound=max(rank_scalar),
          single_M_any_AND_depth_lower_bound=24+12-1,
          single_M_mixed_depth1_lower_bound=43,
          fixed_chart_diagonal_break_even_T=67,
          fixed_chart_diagonal_assigned_T=84,
          full_F_rectangle_min_unit_T=min(154/4,3*55/4,5*50/6,5*33/4,7*23/4),
          F_two_fresh_products_floor_with_listed_whole_tiles_T=77)
def budgets(rect):
    s=[a-4 for a in rows]
    n=sum(s)
    assert n==75
    # All costs below leave the original final B in place. Delete all charges
    # for norm eviction to make this comparison optimistic.
    fixed_loss=(186+99+146+166)-(250+332)
    assert fixed_loss==15
    setup_floor=sum((85*m+1)//2 for m in s)*2
    ideal_reuse=2*(35*n-84*12-10*fixed_loss)
    theoretical=2*(35*n-510-10*fixed_loss)+rect['best_whole_rectangles_free_matching_saving_T']
    noncache=2*10*fixed_loss+setup_floor-2*n*35
    rigid=2*10*fixed_loss-2*n*(47-43)
    return dict(build=False,net_saving=None,units="static T across 20 directed panels unless indicated",
        coefficient_fresh_mixed_depth1_min_extra_T=noncache,
        coefficient_fresh_arbitrary_AND_depth_single_setup_min_extra_T=2*10*fixed_loss,
        isolated_query_product_depth1_optimistic_saving_T=-rigid,
        full_cache_unavailable_saving_without_width_charge_T=ideal_reuse,
        full_cache_interrow_coefficients=11,full_cache_extra_Q_at_cut=264,full_cache_Q_with_unchanged_864=1128,
        hypothetical_ceiling_separate_passes_and_listed_direct_K_whole_rectangles_T=theoretical,
        assumptions="One synthesis of each of 12 M per direction, mixed depth one, separate A products, unchanged ends, no other sharing, free direct K matching and no charge for preserving the norm. No implementation at that width.",
        missing="No integrated source change, postpass or competition verification. No global credit including the two archived reuse edits.")
def main():
    files=[src/"stack/code/confluent_ext.py",src/"seam76.py",src/"tower_terms.json",
         src/"polarized_gf16_kernels.py",ret/"aligned_native.py",ret/"aligned_wronskian.py",
         ret/"rank_one_endpoint.py",ret/"minorcircuit_22187.json",prior,chair/"field_gate.py",
         chair/"native76.py",chair/"fixtures76.py",lab/"council/chair/front.py"]
    srcdig={p.relative_to(lab.parent).as_posix():sha(p) for p in files}
    c=census()
    assert c['panel_T']==61440 and c['source166_basis_pairs']==103680
    rect=rectangle()
    print("CENSUS",c['aligned_T'],c['panel_T'],flush=True)
    for a in rows:
        assert len(fused_exit(a))==146 and len(diag(a))==84
    H,states,desc=populate()
    print("TRAJECTORIES",desc['rank_witness'],flush=True)
    modes={}
    for name in ('aligned','query','coefficient'):
        modes[name]=panels(H,states,name)
        print(name,modes[name]['operations'],flush=True)
    assert [t['T'] for t in modes.values()]==[64624,67584,69384]
    gr=graph_report()
    print("JOINT",gr,flush=True)
    ver=dict(scope="S1 from just before chart_enter at B2 through the final aligned B, both directions, including borrowed norm restoration. No surrounding division or whole-circuit run.",
        source_sha256=srcdig,census=c,trajectories=desc,gates=modes,rectangles=rect,
        aligned_diagonal_operands=gr,limited_bounds=algebra(),
        exit_transposed_62=dict(before_T=168,after_T=146,basis_pairs=10*24*36,instances_per_mode=20,
            local_reduction_T=440,scope="Only the two unaligned candidate schedules, already included. Absent as an isolated pair in #76."),
        residual_basis_pairs=10*24*24,source_archived_cache_T_outside_comparison=2)
    projected=budgets(rect)
    receipt=dict(VERIFIED=ver,PROJECTED=projected)
    hand=dict(track="aligned",source_call="confluent_ext.Ext.old_double / half / chart_enter + aligned_native.altered",
         scope=ver["scope"],verified=dict(forward=180,reverse=180,aligned_T=c["aligned_T"],panel_T=c["panel_T"],
            candidate_static_T={n:d['T'] for n,d in modes.items()},best_extra_T=3184,
            peak_Q=889,weighted=102400,historical=14,source_basis_pairs=103680,independent_HMR_coefficients_per_candidate=modes['aligned']['independent_HMR_coefficients'],
            value_errors=0,phase_errors=0,scratch_errors=0,whole_rectangles=gr,
            physical_affine_rank=desc['rank_witness'],order=order),
         projected=projected,missing=["Câștig la costul panoului", "Integrare, postprocesare și calificare oficială"],
         build=False,net_saving=None)
    for name,obj in [('receipt.json',receipt),('handoff.json',hand)]:
        path=here/name
        path.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
        print(name,sha(path),flush=True)
if __name__=="__main__":main()

