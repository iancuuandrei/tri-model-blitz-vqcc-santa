# SPDX-License-Identifier: Apache-2.0
"""Symbolic HMR coefficient interpreter for the new centre schedule only.
No circuit is written. Packed bits run all 4096 denominators concurrently.
"""
import ast,sys,types,json,csv,zipfile,random,itertools
from types import SimpleNamespace as NS
from functools import reduce,cache
from operator import xor
from pathlib import Path
from retime import lin,inv,build,rows,calc
from leaf_patch import changed
N=4096;ONES=(1<<N)-1
src=Path('source').resolve();sys.path.insert(0,str(src))
import narrow19 as nk,half_search
def arr(v):return v if isinstance(v,(list,tuple))else [v]
def fields(v):return [w.x for w in arr(v)]
def bs(v):
    while v:
        a=v&-v;yield a.bit_length()-1;v^=a
class Field:
    def __init__(self,n):self.n=self.degree=n;self.modulus={3:11,6:67,12:4179}[n]
    def mul(self,x,y):
        v=0
        while y:
            if y&1:v^=x
            y>>=1;x<<=1
            if x>>self.n:x^=self.modulus
        return v
    def pow(self,x,n):
        t=1
        while n:
            if n&1:t=self.mul(t,x)
            x=self.mul(x,x);n>>=1
        return t
    def square(self,x):return self.mul(x,x)
    def inv(self,x):return self.pow(x,(1<<self.n)-2)
    invert=inv
F=Field(12);km=NS(array=list,GF2Field=Field)
class Wire:
    def __init__(self,x=0,c=False):self.x=x;self.c=c;self.live=True
class B:
    def __init__(self):
        self.num_allocated_qubits=865;self.peak=865;self.t=0;self.m=[];self.bits=0
    def alloc_qubits(self,n):
        self.num_allocated_qubits+=n;self.peak=max(self.peak,self.num_allocated_qubits)
        assert self.peak<=889
        return [Wire()for _ in range(n)]
    def alloc_bits(self,n):self.bits+=n;return [Wire(c=True) for i in range(n)]
    def free(self,w):
        for v in arr(w):
            assert v.live;v.live=False
            if v.c:self.bits-=1
            else:assert not v.x;self.num_allocated_qubits-=1
    def bit_store(self,w,x):
        assert not x
        for v in arr(w):v.x=0
    def x(self,w):
        for v in arr(w):assert v.live and not v.c;v.x^=ONES
    def cx(self,x,y):
        for a,b in zip(arr(x),arr(y),strict=True):
            assert a.c==b.c and a.live and b.live and a is not b
            b.x^=a.x
    def swap(self,x,y):
        for a,b in zip(arr(x),arr(y),strict=True):a.x,b.x=b.x,a.x
    def hmr(self,w,m):
        for a,b in zip(arr(w),arr(m),strict=True):
            assert not a.c and b.c and a.live and b.live
            b.x=1<<len(self.m);self.m.append(a.x);a.x=0
    def cz(self,x,y):
        for a,b in zip(arr(x),arr(y),strict=True):
            if b.c:a,b=b,a
            assert a.c and not b.c and a.live and b.live
            for i in bs(a.x):self.m[i]^=b.x
    def ccz(self,m,x,y):
        assert m.c and not x.c and not y.c and m.live and x.live and y.live
        for i in bs(m.x):self.m[i]^=x.x&y.x
    def ccx(self,a,b,t):
        assert len({a,b,t})==3 and all(w.live and not w.c for w in (a,b,t))
        t.x^=a.x&b.x;self.t+=1
    def init_and(self,a,b,t):assert not t.x;self.ccx(a,b,t)
    def del_and(self,a,b,t):
        m=self.alloc_bits(1);self.hmr(t,m);self.ccz(m[0],a,b);self.free(m)
def linear(b,x,R):
    before=fields(x)
    assert len(R)==len(x)
    for t,r in zip(x,R):t.x=reduce(xor,(before[j]for j in bs(r)),0)
def pivot(b,x,u):
    p,*tt=bs(u)
    for j in tt:b.cx(x[j],x[p])
    return x[p]
def xlin(b,x,y,cols):
    for w,col in zip(x,cols,strict=True):
        for j in bs(col):b.cx(w,y[j])
terms12=json.load(open(src/'tower_terms.json'))['terms']
data=build()[1]
@cache
def kernel(n):
    if n==12:return terms12
    if n==6:return [(x,y>>6,z&63)for x,y,z in data['norm_terms_r']]
    assert n==3
    return [(1<<i,1<<j,Field(n).mul(1<<i,1<<j)) for i in range(n)for j in range(n)]
def xp(b,x,y,t):
    assert len(x)==len(y)==len(t)
    for a,c,w in kernel(len(t)):
        p=pivot(b,x,a);q=pivot(b,y,c);j,*rest=bs(w)
        for k in rest:b.cx(t[j],t[k])
        b.ccx(p,q,t[j])
        for k in rest:b.cx(t[j],t[k])
        pivot(b,y,c);pivot(b,x,a)
def run_defs(s,fn,names,e):
    ff=[x for x in ast.parse(s).body if isinstance(x,ast.FunctionDef) and x.name in names]
    assert set(x.name for x in ff)==set(names)
    exec(compile(ast.Module(body=ff,type_ignores=[]),fn,'exec'),e)
def envs():
    e=dict(km=km,cache=cache,combinations=itertools.combinations,apply_linear=lin,rows_from_columns=rows,invert_binary_columns=inv,
        apply_inplace_linear=linear,change=linear,parity_pivot=pivot,xor_linear=xlin,xor_product=xp,kernel=kernel,geometry=nk.geometry,
        trial=nk.trial,rep=nk.rep,lin=half_search.lin,F=F,gf64_lift_data=lambda:data,calls=0,compact_calls=0)
    def module(n,names):
        m=types.ModuleType(n);m.__dict__.update({a:e[a]for a in names.split()});sys.modules[n]=m;return m
    def funcs(f,n):run_defs((src/(f+'.py')).read_text(),f,n.split(),e)
    edited=dict(changed())
    with zipfile.ZipFile(src/'vendor/dqi_source.zip')as z:
        def vend(n,names):
            p=next(x for x in z.namelist()if x.endswith('/'+n+'.py'))
            run_defs(z.read(p).decode(),p,names.split(),e)
        vend('tower_inverse','sum_trace quadratic_basis norm_columns phase_linear phase_product erase_norm init_norm')
        vend('lowspace_field','inverse_three transpositions_three')
        vend('nested_norm_inverse','repay_norm_entry inverse_twelve_deferred')
    funcs('neon_kernels','emit_mixed_terms')
    funcs('phase_lift','bits pivots')
    funcs('kernel19','narrow19 schedule')
    funcs('retire_child','retire')
    funcs('stack_core','mask_word')
    block=src/'stack/fixed_input/runs/20261118T033800Z-dqi-block-source/emit_chain.py'
    run_defs(block.read_text(),str(block),['mul_keep'],e)
    e.update(counts=__import__('collections').Counter(),inverse_six_deferred=e['narrow19'])
    module('tower_inverse','quadratic_basis phase_product kernel')
    module('quantum_reciprocal','xor_linear')
    e['framework']=module('lowspace_field','inverse_three')
    e['nni']=module('nested_norm_inverse','repay_norm_entry inverse_twelve_deferred')
    module('kernel19','narrow19');module('retire_child','retire');module('stack_core','counts mask_word')
    sys.modules['kickmix']=km
    run_defs(edited['phase6.py'],'phase6.py',['columns','pay','phase'],e)
    module('phase6','phase')
    run_defs(edited['leaf_schedule.py'],'leaf_schedule.py',['leaf_div'],e)
    return e
def pack(xs):return [Wire(sum(((x>>j)&1)<<i for i,x in enumerate(xs))) for j in range(12)]
def vals(q):return [sum(((v.x>>i)&1)<<j for j,v in enumerate(q))for i in range(N)]
def run():
    env=envs();rng=random.Random(8788)
    f=dict(M=F,xor_product=xp,mul_keep=env['mul_keep'],scaleview=lambda b,x,s:linear(b,x,rows([F.mul(1<<i,s)for i in range(12)])))
    def rand():return [rng.randrange(4096)for i in range(N)]
    for epoch in range(4):
        b=B()
        a,h,y,z=rand(),rand(),rand(),rand();k=2055
        raw=[F.mul(k,i)^F.mul(a[i]^h[i],y[i]^z[i])for i in range(N)]
        u,v=rand(),rand();u[0]=v[0]=0
        q=[pack(a),pack(h)];c=[pack(y),pack(z)];e=pack(raw);ds=[pack(u),pack(v)]
        original=[fields(w)for w in q+c+[e]]
        p=env['leaf_div'](b,f,c,e,q,k,ds,False,None)
        assert b.t==190 and [fields(w)for w in q+c+[e]]==original
        for i,w in enumerate((u,v)):assert vals(ds[i])==[F.mul(x,F.inv(j))for j,x in enumerate(w)]
        n=len(b.m)
        assert sum(bool(t) for t in b.m)<=36
        env['leaf_div'](b,f,c,e,q,k,ds,True,p)
        assert b.t==392 and b.bits==0 and b.num_allocated_qubits==865 and b.peak==889
        assert [fields(w)for w in q+c+[e]]==original and list(map(vals,ds))==[u,v]
        assert not any(b.m),[(i,v.bit_count()) for i,v in enumerate(b.m)if v][:8]
    # Challenge the inverse-only repayment with a missing-mask negative control.
    # A nonzero source and its inverse are detectable without comparing two
    # copies of the same multiply. Coefficients are masks, not sampled signs.
    def trial(suppress,zero):
        q=[pack(rand()),pack(rand())];c=[pack(rand()),pack(rand())]
        e=pack([F.mul(k,0 if zero else i)^F.mul(a^h,y^z) for i,(a,h,y,z) in enumerate(zip(vals(q[0]),vals(q[1]),vals(c[0]),vals(c[1])))])
        ds=[pack(rand()),pack(rand())];old=[fields(w) for w in ds]
        test=B();prior=env['leaf_div'](test,f,c,e,q,k,ds,False,None)
        held=[w.x.bit_length()-1 for w in prior[1]]
        if suppress:
            for w in prior[1]:w.x=0
        env['leaf_div'](test,f,c,e,q,k,ds,True,prior)
        if zero:
            assert not any(x.x for w in ds for x in w)
            expected=[0]*len(test.m)
            for i,mask in enumerate(prior[0]):
                for j,v in enumerate(mask):expected[v.x.bit_length()-1]=old[i][j]
            assert expected==test.m
        else:
            assert all(test.m[h] for h in held)
            assert reduce(lambda x,y:x|y,[test.m[h] for h in held])==ONES^1
        return sum(t.bit_count()for t in test.m)
    neg=trial(True,False);singular=trial(False,True)
    print('ok',b.t,b.peak,len(b.m),n,'negative',neg,'singular residual',singular)
    return dict(packed_trials=N*(epoch+1),denominators=N,old_zero_included=True,coefficients_per_lane=len(b.m),phase_coefficients=(epoch+1)*N*len(b.m),forward=190,reverse=202,peak=b.peak,failures=0,negative_detections_nonzero_denominators=4095,singular_nonzero_input_checks=N,singular_old_target_debt_bits=singular)
if __name__=='__main__':Path('leaf.json').write_text(json.dumps(run(),indent=2))



