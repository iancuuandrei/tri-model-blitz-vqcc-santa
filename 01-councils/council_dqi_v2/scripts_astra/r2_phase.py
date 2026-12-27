"""Synthesize a phase-only 17-T GF64 contraction and validate all HMR histories.
No native simulator, serialization, or submitted-circuit file is used.
"""
from r2_base import *
import ast,inspect
from functools import cache
def linear(R,t):return sum(parity(r&t)<<i for i,r in enumerate(R))
def transpose(C,n):return [sum(((r>>i)&1)<<j for j,r in enumerate(C))for i in range(n)]
def express(X,v):
    d={}
    for i,x in enumerate(X):
        k=1<<i
        while x:
            m=x.bit_length()
            if m not in d:d[m]=(x,k);break
            y,j=d[m];x^=y;k^=j
    mask=0
    while v:
        t,k=d[v.bit_length()];v^=t;mask^=k
    assert word(X,mask)==0 or mask
    return mask
def invcols(cols):
    n=len(cols)
    return transpose([express(cols,1<<i)for i in range(n)],n)
def trace(f,a):return reduce(xor,(f.pow(a,1<<j)for j in range(f.degree)))
@cache
def tower(f,g):
    beta=next(x for x in range(2,f.n+1) if word([f.pow(x,i)for i in range(g.degree+1)],g.modulus)==0)
    y=next(x for x in range(1,f.n+1)if f.pow(x,1<<g.degree)^x==1)
    sub=[f.pow(beta,i) for i in range(g.degree)]
    cols=sub+[f.mul(y,a)for a in sub]
    to=invcols(cols);fr=transpose(cols,f.degree)
    delta=linear(to,f.square(y)^y)
    assert delta<=g.n and trace(g,delta)==1 and all(linear(to,linear(fr,j))==j for j in range(f.n+1))
    return to,fr,delta
def column(f,c):return sum(trace(f,f.mul(c,1<<j))<<j for j in range(f.degree))
def rawdata():
    L=[(6,5),(2,4),(7,6),(1,3),(4,1),(5,2)]
    source=readzip('inverse17.py')
    assert str(L).replace(' ','') in source.replace(' ','')
    c={p.targets[0].id:ast.literal_eval(p.value)for p in ast.parse(source).body if isinstance(p,ast.Assign)}
    return L,c['LINEAR'],c['GATES']
def constants():
    to,fr,delta=tower(F6,F3);assert delta==5
    L,lin,gt=rawdata()
    x=variables(6);X=x+[word(x,p)&word(x,q<<3) for p,q in L]
    a=lambda t:t&7;b=lambda t:t>>3
    def norm(t):return F3.square(a(t))^F3.mul(a(t),b(t))^F3.mul(delta,F3.square(b(t)))
    Y=coords(norm,6,3)
    y=[express(X,v)for v in Y]
    w=coords(lambda t:fieldinv(F3,norm(t)),6,3)
    P=[(i,j<<3) for i,j in L]+list(itertools.combinations(y,2))
    E=X+[word(X,u)&word(X,v) for u,v in P[6:]]
    assert rank(E)==15
    A=x+w+X[6:]
    cm=[express(E,v) for v in A]
    V=[word(cm,m) for m in lin]
    H=[(word(cm,u),word(cm,v),z)for u,v,z in gt]
    T=[column(F6,linear(fr,1<<i))for i in range(6)]
    for i in range(64):
        e=sum(((v>>i)&1)<<j for j,v in enumerate(E))
        h=linear(V,e)
        for u,v,z in H:
            if parity(u&e)&parity(v&e):h^=z
        assert linear(fr,h)==fieldinv(F6,linear(fr,i))
    # Inputs to the kernel are polynomial coordinates. Fold the basis changes into parities.
    def fold(m):return (m&~63)^word(to,m&63)
    return dict(raw=[(fold(u),fold(v))for u,v in P],
                leaf=[(fold(u),fold(v),word(T,z))for u,v,z in H],
                cz=[(fold(v),T[i])for i,v in enumerate(V)])
# Code below is also packaged with its derived masks as a standalone drop-in.
def pivot(builder,wires,mask):
    i=(mask&-mask).bit_length()-1
    assert i>=0
    for j in range(i+1,len(wires)):
        if mask>>j&1:builder.cx(wires[j],wires[i])
    return wires[i]
def pair(builder,wires,u,v):
    a=pivot(builder,wires,u)
    if v&(u&-u):v^=u
    c=pivot(builder,wires,v)
    # If v used the first pivot, undo the unwanted shear in the second wire.
    return a,c,v
def emit17(builder,denominator,numerator,table):
    assert len(denominator)==len(numerator)==6 and len(set([*denominator,*numerator]))==12
    before=builder.num_allocated_qubits
    aux=builder.alloc_qubits(9);q=[*denominator,*aux]
    def gate(u,v,target,repay=False):
        a,b,r=pair(builder,q,u,v)
        if r!=v:builder.cx(a,b)
        if repay:
            m=builder.alloc_bits(1);builder.hmr(target,m[0]);builder.ccz(m[0],a,b);builder.free(m)
        else:builder.ccx(a,b,target)
        if r!=v:builder.cx(a,b)
        pivot(builder,q,r);pivot(builder,q,u)
    for i,(l,r) in enumerate(table['raw']):gate(l,r,aux[i])
    for u,v in table['cz']:
        a=pivot(builder,q,u);b=pivot(builder,numerator,v)
        builder.cz(a,b)
        pivot(builder,numerator,v);pivot(builder,q,u)
    for u,v,w in table['leaf']:
        a,b,r=pair(builder,q,u,v)
        if r!=v:builder.cx(a,b)
        c=pivot(builder,numerator,w)
        builder.ccz(a,b,c)
        pivot(builder,numerator,w)
        if r!=v:builder.cx(a,b)
        pivot(builder,q,r);pivot(builder,q,u)
    for i,(l,r) in reversed(list(enumerate(table['raw']))):gate(l,r,aux[i],True)
    builder.free(aux)
    assert builder.num_allocated_qubits==before
class B:
    # Each signal is a bit-sliced truth table on all 4096 input pairs. Track
    # the nine formal HMR variables separately from the constant phase.
    def __init__(self):
        self.x=variables(12);self.Y=self.x[:];self.static=0;self.m=0;self.rep={};self.p=0;self.peak=12;self.n=0
    @property
    def num_allocated_qubits(self):return len(self.x)
    def alloc_qubits(self,n):
        j=len(self.x);self.x+=[0]*n;self.peak=max(self.peak,len(self.x));return list(range(j,j+n))
    def alloc_bits(self,n):self.m+=n;return [-self.m]
    def free(self,a):
        if a[0]>=0:
            assert all(not self.x[t] for t in a);self.x=self.x[:a[0]]
    def cx(self,a,b):assert a!=b;self.x[b]^=self.x[a];self.n+=1
    def cz(self,a,b):assert a!=b;self.p^=self.x[a]&self.x[b]
    def ccx(self,a,b,c):assert len({a,b,c})==3;self.x[c]^=self.x[a]&self.x[b];self.static+=1
    def ccz(self,a,b,c):
        assert len({a,b,c})==3
        if a<0:self.rep[a]^=self.x[b]&self.x[c]
        else:self.p^=self.x[a]&self.x[b]&self.x[c];self.static+=1
    def hmr(self,a,b):assert b<0;self.rep[b]=self.x[a];self.x[a]=0
def dual():
    ns={'__name__':'dual64'}
    exec(readzip('!dual64_tensor.py'),ns)
    assert ns['certificate']()['binary_products']==42
    return ns['multiplication_tensor']()
def product(terms,x):
    return reduce(xor,(k for l,r,k in terms if parity(l&x)&parity(r&x)),0)
def check59():
    tb=constants();b=B();emit17(b,list(range(6)),list(range(6,12)),tb)
    assert b.x==b.Y and b.m==9 and not any(b.rep.values())and b.static==17 and b.peak==21
    exact=tt(lambda x:trace(F6,F6.mul(fieldinv(F6,x&63),x>>6)),12)
    assert b.p==exact
    # The outer dual product is bilinear. Test every denominator and all 12
    # independent numerator coordinates. This proves all 2^24 combinations.
    to,fr,d=tower(F12,F6)
    terms=dual()
    for x in range(4096):
        a=linear(to,x)&63;h=linear(to,x)>>6
        s=fieldinv(F12,x)
        for j,r in enumerate(transpose(to,12)):
            num=r&63;z=r>>6
            q=reduce(xor,(w for l,m,w in terms if parity((a|(num<<6))&l)&parity((h|(z<<6))&m)),0)
            q^=F6.square(a)^F6.mul(d,F6.square(h))
            assert (q&63)==linear(to,F12.pow(x,65))
            assert (b.p>>q)&1==trace(F12,M(s,1<<j))
    return tb,dict(helpers=b.peak-12,gates=b.static,HMR=b.m,cx=b.n,phase_bits=b.p.bit_count(),
                    pairs=4096,variables_checked=9,outer_tests=4096*12,outer_gates=42+b.static,outer_helpers=12+b.peak-12)
def build():
    tb,stats=check59()
    code='"""Derived GF64 phase contraction. Use as the callee in quotient_phase62."""\nTABLE = '+repr(tb)+'\n\n'
    code+='\n'.join(inspect.getsource(f) for f in (pivot,pair,emit17))
    code+='\nSTATIC_T=17\nHELPERS=9\ndef phase_trace_quotient_six(builder,denominator,numerator):\n    return emit17(builder,denominator,numerator,TABLE)\n'
    compile(code,'phase17_component.py','exec')
    (W/'phase17_component.py').write_text(code,encoding='utf8')
    print(stats);dump('phase.json',dict(stats=stats,table=tb))
if __name__=='__main__':build()
