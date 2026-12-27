# SPDX-License-Identifier: Apache-2.0
"""Bit-sliced, measurement-coefficient replay of ONLY the changed arithmetic macros.
This uses black-box field/inverse contracts. No Kickmix, circuit writer or WSL.
"""
import ast,sys,types,json,random,zipfile,io,itertools
from types import SimpleNamespace as NS
from functools import cache
from field import *
from extract import kap,order,direct
from r2_patch import build
from r2_kernels import safe_funcs
from tensor_check import archive
import r2_early
NCASE=2048
ONES=(1<<NCASE)-1
def pack(xs,n):
    return [sum((v>>j&1)<<i for i,v in enumerate(xs)) for j in range(n)]
def unpack(z):
    return [sum(((v>>i)&1)<<j for j,v in enumerate(z))for i in range(NCASE)]
def const(n,x):return [ONES if x>>i&1 else 0 for i in range(n)]
def add(*a):
    assert len(set(map(len,a)))==1
    return [total(row)for row in zip(*a)]
def rows(cols):return [sum(((c>>j)&1)<<i for i,c in enumerate(cols))for j in range(len(cols))]
def dotw(x,m):return total(v for i,v in enumerate(x) if (m>>i)&1)
def trans(x,mat):return [dotw(x,m)for m in mat]
def mapfun(x,fn):return trans(x,rows([fn(1<<j)for j in range(len(x))]))
def mul(a,b):
    n=len(a)
    assert len(b)==n
    if n==24:
        ac,bd=mul(a[:12],b[:12]),mul(a[12:],b[12:])
        return add(ac,mapfun(bd,lambda v:f(2048,v)))+add(mul(add(a[:12],a[12:]),add(b[:12],b[12:])),ac)
    mod={6:0x43,12:0x1053}[n]
    v=[0]*(2*n-1)
    for i,x in enumerate(a):
        for j,y in enumerate(b):v[i+j]^=x&y
    for i in reversed(range(n,len(v))):
        for j in range(n):
            if mod>>j&1:v[i-n+j]^=v[i]
    return v[:n]
def inverse(a):
    t=a
    for i in range(len(a)-2):t=mul(mul(t,t),a)
    return mul(t,t)
def by_terms(x,y,ts,n):
    out=[0]*n
    for l,r,w in ts:
        p=dotw(x,l)&dotw(y,r)
        while w:
            j=(w&-w).bit_length()-1
            out[j]^=p;w&=w-1
    return out
def normv(l,h,d):
    op=g if len(l)==6 else f
    return add(mul(l,l),mul(l,h),mapfun(mul(h,h),lambda v:op(d,v)))
class W:
    def __init__(self,cl):self.cl=cl;self.x=0;self.alive=True
def arr(x):return [x] if isinstance(x,W) else x
def val(w):
    w=arr(w)
    assert all(t.alive for t in w)
    return [t.x for t in w]
def store(w,x):
    w=arr(w)
    assert len(w)==len(x) and all(t.alive for t in w)
    for t,v in zip(w,x):t.x=v
def plus(w,x):store(w,add(val(w),x))
class State:
    def __init__(self,base=0):
        self.live=base;self.peak=base;self.charge=0;self.bits=set()
        self.pending=[];self.conditions=[];self.checked=0
    @property
    def num_allocated_qubits(self):return self.live
    def cost(self,t,h=0):
        self.charge+=t;self.peak=max(self.peak,self.live+h)
        assert self.peak<=889,(self.live,h,self.peak)
    def alloc_qubits(self,n):
        self.live+=n;self.cost(0)
        return [W(False) for _ in range(n)]
    def alloc_bits(self,n):
        a=[W(True) for _ in range(n)];self.bits.update(a);return a
    def free(self,w):
        for t in arr(w):
            assert t.alive
            if t.cl:self.bits.remove(t)
            else:assert t.x==0;self.live-=1
            t.alive=False
    def bit_store(self,t,x):
        assert not x
        for v in t:v.x=0
    def x(self,w):
        for t in arr(w):assert t.alive;t.x^=ONES
    def cx(self,x,y):plus(y,val(x))
    def swap(self,a,b):
        assert set(a).isdisjoint(b)
        x=val(a);store(a,val(b));store(b,x)
    def hmr(self,q,m):
        for x,t in zip(arr(q),arr(m)):
            assert x.alive and t.alive and not x.cl and t.cl
            self.pending.append(x.x);t.x=len(self.pending);x.x=0
    def pay(self,m,x):
        for label,p in zip(val(m),x,strict=True):
            if label:self.pending[label-1]^=p
    def cz(self,x,y):
        if not arr(x)[0].cl:x,y=y,x
        assert arr(x)[0].cl and not arr(y)[0].cl
        self.pay(x,val(y))
    def push_condition(self,m):self.conditions.append(m)
    def pop_condition(self):self.conditions.pop()
    def neg(self):
        assert len(self.conditions)==1
        self.pay(self.conditions[-1],[ONES])
    def check(self,live):
        assert not self.bits and self.live==live and not self.conditions
        assert not any(self.pending),[(i,v.bit_count())for i,v in enumerate(self.pending)if v][:8]
        return len(self.pending)*NCASE
    def mark(self,word):
        m=self.alloc_bits(len(word));self.hmr(word,m);return m
    def replace(self,w,v,cost,helpers):
        self.cost(cost,helpers)
        m=self.mark(w);store(w,v);return m
def scale(b,w,c):store(w,mapfun(val(w),lambda x:ks(x,c)))
def add_scaled(b,x,y,c):plus(y,mapfun(val(x),lambda v:f(v,c)))
def view(b,h,j):add_scaled(b,h[12:],h[:12],2*order[j])
def change(b,w,mat):store(w,trans(val(w),mat))
def xor_mul(b,x,y,z):
    assert set(x+y).isdisjoint(z)
    b.cost({6:15,12:42,24:99}[len(x)]);plus(z,mul(val(x),val(y)))
def erase_mul(b,x,y,z):
    m=b.mark(z);b.pay(m,mul(val(x),val(y)));b.free(m)
def phase_product(b,x,y,m,terms):
    if isinstance(terms,int):b.pay(m,mul(val(x),val(y)))
    else:b.pay(m,by_terms(val(x),val(y),terms,len(m)))
def product(b,x,y,z,*args):xor_mul(b,x,y,z)
def accumulate(b,x,y,z,t):
    assert len(z)==48 and set(x+y).isdisjoint(z)
    b.cost(len(t));plus(z,by_terms(val(x),val(y),t,48))
def defer(b,w):return b.replace(w,inverse(val(w)),189,25)
def emit_prefix(b,s,w):
    return NS(old_target_mask=b.replace(w,mul(val(s),val(w)),99,24))
def product_pay(b,x,rec):b.cz(rec.old_target_mask,x);b.free(rec.old_target_mask)
def source_pay(b,x,m):b.cz(m,x);b.free(m)
def quotient(b,s,pairs,cm):
    b.cost(218,24)
    g=inverse(val(s));b.pay(cm,g)
    for w,m in pairs:b.pay(m,mul(g,val(w)))
def flip(O,b,n,d,e):
    return NS(old_source=defer(b,n),old_first=emit_prefix(b,n,d),old_second=emit_prefix(b,n,e)),None
def plain(ex,h,x,y,j,a,rev):
    assert not rev
    b=ex.b;view(b,h,a);product(b,h,x,y);view(b,h,a)
    scale(b,y,fi(kap[a]^kap[j]));b.swap(x,y)
def bterm(ex,h,x,out,c):
    b=ex.b;old=val(h)
    ex.sqrt12(h[:12]);ex.sqrt12(h[12:]);add_scaled(b,h[12:],h[:12],c)
    product(b,h,x,out);store(h,old)
def aterm(ex,h,x,out):
    old=val(h);ex.sqrt12(h[12:])
    for off in (0,12):xor_mul(ex.b,h[12:],x[off:off+12],out[off:off+12])
    store(h,old)
def wide_close(A,b,w):
    b.cost(231,48);store(w,inverse(val(w)))
def make_ext(b,A):
    z=NS(b=b,A=A,Original=NS(A=A),RQ=NS(public_scale=scale,node_view=view),
        sqrt12=lambda x:store(x,mapfun(val(x),root)),sq12=lambda x:store(x,mapfun(val(x),sq)),
        g0=lambda a,j:root((2*order[a])^kap[a]^kap[j]^2048),
        lin=change,xp=xor_mul,erase_product=erase_mul,add_scaled=add_scaled,
        R_ksq=rows([k(1<<i,1<<i)for i in range(24)]))
    z.R_ksqrt=rows(invcols(rows(z.R_ksq)))
    z.plain_query=lambda *a:plain(z,*a);z.b_term=lambda *a:bterm(z,*a)
    z.a_term=lambda *a:aterm(z,*a)
    return z
def maskstub(b,w):return b.replace(w,inverse(val(w)),169,48)
def init_norm(b,l,h,d):
    t=b.alloc_qubits(len(l))
    store(t,normv(val(l),val(h),d));b.cost(42 if len(l)==12 else 15);return t
def erase_norm(b,l,h,w,d):
    m=b.mark(w);b.pay(m,normv(val(l),val(h),d));b.free(m)
def child_pay(b,l,h,d,m):b.pay(m,normv(val(l),val(h),d));b.free(m)
def adj(b,s,w,d):return b.replace(w,mul(mapfun(val(s),conj),val(w)),99,24)
def invnorm(b,s,d):
    t=init_norm(b,s[:12],s[12:],d)
    b.cost(64,12);store(t,inverse(val(t)));return t
def halves(b,t,w):
    return tuple(b.replace(h,mul(val(t),val(h)),42,12) for h in (w[:12],w[12:]))
def kwords(n):
    if n!=6:return n
    return [(1<<i,1<<j,g(1<<i,1<<j))for i in range(6)for j in range(6)]
def setup(src):
    pair,_,_=archive()
    h=safe_funcs_from_src(src['polarized_gf16_kernels.py'],{'_invert_gf2_cols','jb186_terms_for_pair'},
        dict(cache=cache,F12=NS(mul=f,pow=powf,invert=fi),_mc62_x2_terms_local=lambda:[(b,a,w)for a,b,w in pair]))
    ai=NS(emit_prefix=emit_prefix,product=product,repay_source_masks=source_pay,
        free_source_masks=lambda b,m:b.free(m),source_mask=lambda m:m,
        inverse_deferred=defer,repay_product_input=product_pay,phase_affine_quotient=quotient,
        free_product_mask=lambda b,r:b.free(r.old_target_mask),tensor24=lambda d:24,
        phase_product=phase_product,make_record=lambda b,m:NS(old_target_mask=m,guarded=False,builder_id=id(b),closed=False,delta=2048,tensor=24))
    op=NS(A=ai,_adjoint_consume=adj,_inverse_norm=invnorm,_consume_halves=halves)
    ce=NS(_kappa=lambda j:kap[j],F=NS(mul=f,invert=fi),_sqrt=root,_kmul=k,
        _alpha=lambda a:4096^(2*order[a]),HOIST_NODES=tuple(range(3,17)),flip_payment=NS(forward=flip),
        _w3_pre=NS(gf24_inverse_deferred_169=lambda A,b,w:maskstub(b,w),gf24_inverse_closed_231=wide_close))
    b6=next(x for x in range(2,64)if g(g(x,x),x)^x^1==0)
    th=next(x for x in range(2,64)if g(g(g(x,x),g(x,x)),g(g(x,x),g(x,x)))^x==1)
    co6=[1,b6,g(b6,b6)];co6+=[g(a,th)for a in co6]
    qb={12:dict(delta=delta,to_tower=rows(forward),from_tower=rows(cols)),
        6:dict(to_tower=rows(invcols(co6)),from_tower=rows(co6))}
    def pay6(b,w,cm):
        b.cost(4,6);b.pay(cm,trans(inverse(val(w)),qb[6]['to_tower']))
    mods={'kickmix':NS(array=list),'confluent_ext':ce,'polarized_gf16_kernels':NS(**h),
        'tower_inverse':NS(xor_product=xor_mul,phase_product=phase_product,apply_inplace_linear=change,
                init_norm=init_norm,erase_norm=erase_norm,quadratic_basis=qb.__getitem__,kernel=kwords),
        'field_tensor':NS(accumulate_product=accumulate,apply_linear=lambda mat,x:sum(dot(a,x)<<j for j,a in enumerate(mat))),
        'nested_norm_inverse':NS(inverse_six_deferred=lambda b,w:b.replace(w,inverse(val(w)),19,6),repay_norm_entry=child_pay),
        'scalar_inverse_phase':NS(phase_inverse_six=pay6)}
    mods['npclose']=NS(**safe_funcs_from_src(src['stack/code/npclose.py'],{'_body'},{}))
    def phase_linear(b,w,m,col):b.pay(m,trans(val(w),rows(col)))
    env=dict(kernel=kwords,phase_product=phase_product,phase_linear=phase_linear,
            invert_binary_columns=lambda col:rows(invcols(col)),rows_from_columns=rows,
            counts=Counter(),km=mods['kickmix'])
    hoop=safe_funcs_from_src(src['hoist5.py'],{'hoist_block5'},env)['hoist_block5']
    return mods,ai,op,hoop
from functools import cache
from collections import Counter
def safe_funcs_from_src(text,names,env):
    t=ast.parse(text);t.body=[a for a in t.body if isinstance(a,ast.FunctionDef)and a.name in names]
    assert len(t.body)==len(names)
    exec(compile(t,'<isolated #49 change>','exec'),env)
    env.pop('__builtins__',None)
    return env


def run():
    src,_=build()
    rng=random.Random(49728)
    def rnd(b,n=24):
        r=b.alloc_qubits(n);store(r,[rng.getrandbits(NCASE-1)<<1 for _ in range(n)]);return r
    mods,A,O,hoop=setup(src)
    keep={i:sys.modules.get(i)for i in mods}
    try:
        sys.modules.update(mods)
        b=State(840-5*24);ex=make_ext(b,A)
        hs=[rnd(b)for _ in range(5)]
        orig=[val(h) for h in hs]
        carry=b.alloc_qubits(24);b.x(carry[0])
        rec=dict(d1={},d2={},inv2={});cost=[]
        for a in (1,2):
            t=b.charge;carry=r2_early.short_pivot(ex,hs,carry,a,rec)
            assert val(carry)==const(24,1)
            cost.append(b.charge-t)
            # Direct reference using unscaled old queries on all lanes.
            z=4096^(2*order[a])
            n,d,e=orig[2*a-1],const(24,1),orig[2*a]
            for i in range(2*a-1):
                j=(i+1)//2
                q=kap[a]^kap[j]
                H=val(hs[i]);coef=mapfun(H,lambda x:(x&4095)^ks(z,x>>12))
                m=mapfun(H,lambda x:(root(x&4095)^ks(z^root(kap[j]),root(x>>12)))if i%2==0 else root(x>>12))
                e=add(e,mul(m,n))
                n,d=mapfun(add(d,mul(coef,n)),lambda x:ks(x,fi(q))),n
                if i%2==0:e=mapfun(e,lambda x:ks(x,fi(q)))
            assert reduce(int.__or__,n)==ONES,'unexpected singular forward pivot'
            G=inverse(n);C=mul(d,G);R=mul(e,G)
            x=add(R,mapfun(C,lambda x:root(x>>12)));B=mul(inverse(x),inverse(x))
            for w,h in zip((C,B),hs[2*a-1:2*a+1]):
                assert mapfun(w,lambda v:v^f(2*order[a],v>>12))==val(h)
        for a in (2,1):
            t=b.charge;carry=r2_early.short_pivot(ex,hs,carry,a,rec,True)
            cost.append(b.charge-t)
            assert val(carry)==const(24,1)
        assert [val(h) for h in hs]==orig
        check=b.check(864)
        piv=dict(per_macro=cost,peak=b.peak,coefficients=check)
        assert cost==[754,1321,1589,1022],cost
        b=State(840-33*24-24);ex=make_ext(b,A)
        hs=[rnd(b)for _ in range(33)];lo,hi=rnd(b,12),rnd(b,12)
        orig=[val(h)for h in hs]+[val(lo),val(hi)]
        carry=b.alloc_qubits(24);b.x(carry[0])
        ex._pa_raw=(lo,hi);col=[f(1470,1<<i)for i in range(12)]
        ex._pa_coeff=(1470,rows(col),rows(invcols(col)))
        hoop(ex,hs,carry,False)
        assert b.charge==2100 and val(carry)==const(24,1)
        for i in range(33):
            if i<6 or i%2:assert val(hs[i])==orig[i]
        # Independent plain recurrence uses no M polynomial interpolation.
        def reference(y,z,k0,k1):
            n=y;d=const(24,1);e=const(24,0)
            for i,j in enumerate((0,1,1,2)):
                h=orig[i]
                v=mapfun(h,lambda x:(x&4095)^ks(z,x>>12))
                m=mapfun(h,lambda x:root(x>>12)if i&1 else root(x&4095)^ks(z^root(kap[j]),root(x>>12)))
                e=add(e,mul(m,n))
                if i==3:break
                iv=fi(k0 if j==0 else k1)
                n,d=mapfun(add(d,mul(v,n)),lambda x:ks(x,iv)),n
                if i%2==0:e=mapfun(e,lambda x:ks(x,iv))
            return mapfun(e,lambda x:ks(x,f(k0,k1)))
        for a in range(3,17):
            corr=reference(orig[2*a-1],4096^(2*order[a]),kap[0]^kap[a],kap[1]^kap[a])
            assert val(hs[2*a])==add(orig[2*a],corr)
        term=reference(orig[-2]+const(12,0),0,kap[0],kap[1])
        assert val(hi)==add(orig[-1],mapfun(term[:12],lambda x:f(x,f(1470,kap[1]))))
        hoop(ex,hs,carry,True)
        assert [val(h)for h in hs]+[val(lo),val(hi)]==orig and b.charge==4200
        hoist=dict(peak=b.peak,forward=2100,reverse=2100,coefficients=b.check(864))
        b=State(865-96);s,a,u,v=[rnd(b)for _ in range(4)]
        assert reduce(int.__or__,val(s))==ONES^1
        old=[val(x)for x in (s,a,u,v)]
        U=mul(val(s),val(u));V=add(mul(val(s),val(v)),mul(val(a),val(u)))
        store(u,U);store(v,V)
        r2_early.sequential(b,O,s,a,u,v)
        assert b.charge==726,b.charge
        assert [val(x)for x in (s,a,u,v)]==old
        hermite=dict(peak=b.peak,return_pre_trace=b.charge,coefficients=b.check(865))
        return dict(batch=NCASE,paired_pivots=piv,hoist=hoist,hermite=hermite,
            tested_scope='Patched Python functions on bit-sliced wires and an independent HMR coefficient per measured wire. Field, integer charge, and internal reciprocal contracts are modeled. No native build.',errors=0)
    finally:
        for i,v in keep.items():
            if v is None:del sys.modules[i]
            else:sys.modules[i]=v
if __name__=='__main__':print(json.dumps(run(),indent=2))

