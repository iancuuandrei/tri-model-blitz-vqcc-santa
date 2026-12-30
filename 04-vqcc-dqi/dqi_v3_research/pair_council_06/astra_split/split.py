# SPDX-License-Identifier: Apache-2.0
"""One complete fixed 35-slot MSB split. Coefficients and the two degrees are quantum.
The simulator uses integers as bit planes. No inverse or location oracle.
Run only via the guarded check.py in this folder.
"""
from pathlib import Path
from functools import lru_cache
from collections import Counter
import sys, importlib.util
HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
sys.path.insert(0, str(BASE / 'pair_council_03/chair'))
from dual import inputs, sha
from check import terms, pack, exp
from boolean import mul, bits, SQ
import retain as tower

# Pure Clifford building blocks of the previous council. No selector is imported as an oracle.
spec = importlib.util.spec_from_file_location('r5_linear', BASE / 'pair_council_05/astra_selector/check.py')
fft = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fft)

R, DATA, WIDTH = 35,840,876
TOP = 2048
LABELS = tuple(tuple(bits(t-TOP)) for t in range(TOP,2*TOP))
@lru_cache(None)
def product_program():
    out=[]
    assert len(terms)==42
    for f,m in terms:
        a,*other=bits(f)
        z,*targets=bits(m)
        out.append((a,tuple(other),z,tuple(targets)))
    return tuple(out)

def linear_probe(f, asc):
    """High half only. old, low and high are simulator snapshots of the same wires.
    Physically: shear += gamma*B, then optionally += B; undo each before returning.
    All coefficients of the implicitly monic word in this basis are constants.
    """
    def rec(h,p,n):
        if not h:
            yield p,f[0]
            return
        i=h-1
        half=1<<i
        upper=n-half
        order=(0,half) if asc else (half,0)
        if upper<=0:
            for tag in order:
                yield from rec(i,p+tag,n)
            return
        g=fft.gamma(i,p)
        old=f[:upper]
        low=[fft.scaled_add(old[j],f[j+half],g) for j in range(upper)]
        for tag in order:
            f[:upper]=[fft.xor_word(low[j],f[j+half]) for j in range(upper)] if tag else low
            yield from rec(i,p+tag,half)
        f[:upper]=old
    try:
        yield from rec(11,TOP,len(f))
    finally:
        # Break the closure's self-cycle so it does not keep an entire bit-sliced
        # coefficient array alive between scans while awaiting cyclic collection.
        del rec

def undo_basis(f):
    g=f.copy()
    for j in range(len(f)):
        col=fft.N[j]
        for i,k in enumerate(col[:-1]):
            if k:g[i]=fft.scaled_add(g[i],g[j],k)
        g[j]=g[j].copy()
        for i,k in reversed(fft.mat_diag(fft.fpow(col[j],4094))):
            g[j][k]^=g[j][i]
    return g

@lru_cache(None)
def line_plan(b,free):
    """Conjunction of enable, 12 tests, b rank bits. Last product goes into x[11].
    Prefix recomputation: retain one link and clear its predecessors when needed.
    """
    length=11+b
    spill=max(0,length-free)
    q=spill+1
    assert 1<=b<=6 and q<=min(11,free)
    stack=list(range(13+b,13+b+free))[::-1]
    live={}
    ops=[]
    def put(j):
        a=live[j-1] if j else 0
        z=live[j]=stack.pop()
        ops.append((1,a,j+1,z))
    def drop(j):
        z=live.pop(j)
        ops.append((0,live[j-1] if j else 0,j+1,z))
        stack.append(z)
    for j in range(q):put(j)
    for j in reversed(range(q-1)):drop(j)
    for j in range(q,length):put(j)
    ops.append((2,live[length-1],length+1,-1))
    # The entering carry flips each rank bit after that bit's last use.
    ops.append((3,live[length-1],length+1,-1))
    for j in reversed(range(q,length)):
        drop(j)
        if j>=12:ops.append((3,live[j-1],j+1,-1))
    for j in range(q-1):put(j)
    for j in reversed(range(q)):drop(j)
    assert not live and len(stack)==free
    assert sum(o[0]==3 for o in ops)==b
    return tuple(ops),length+spill,min(free,length)

def label_step(plan,w,target,others):
    """w = [enable, ~D(t), rank, clean scratch]. CX fan-out conjugates the last CCX.
    No extra qubit for its Boolean difference. Each phase variable is checked separately.
    """
    for op,a,b,j in plan:
        if op==1:
            assert w[j]==0
            w[j]=w[a]&w[b]
        elif op==0:
            sign=w[j]
            w[j]=0
            assert sign^(w[a]&w[b])==0, 'unpaid rank HMR coefficient'
        elif op==2:
            for k in others:target[k]^=target[11]
            target[11]^=w[a]&w[b]
            for k in others:target[k]^=target[11]
        else:
            w[b]^=w[a]

def charge(b,free):
    plan,hmr,used=line_plan(b,free)
    assert sum(x[0]==1 for x in plan)==sum(x[0]==0 for x in plan)==hmr
    return Counter(CCX=(hmr+1)*TOP,HMR=hmr*TOP,CZ_IF=hmr*TOP),used

class Split(tower.Retain):
    """Physical bit ids for data, x, z, carries and field arithmetic.
    Scan and product use separately expanded plane kernels in the same live registers.
    """
    def __init__(self,data,lanes):
        self.one=(1<<lanes)-1
        self.v=[v for w in data for v in w]+[0]*(WIDTH-DATA)
        assert len(self.v)==WIDTH
        self.a=[list(range(12*j,12*j+12)) for j in range(R)]
        self.d=[[k+420 for k in v] for v in self.a]
        self.free=list(range(DATA,WIDTH))[::-1]
        self.spare=set(self.free)
        self.o=Counter()
        self.pending=None
        self.peak=DATA
        self.terms=terms
        self.z=self.alloc(6)
        self.stages=[]
    def alloc(self,n=1):
        assert len(self.free)>=n
        t=[self.free.pop() for _ in range(n)]
        for i in t:
            assert not self.v[i]
            self.spare.remove(i)
        self.peak=max(self.peak,WIDTH-len(self.free))
        return t if n>1 else t[0]
    def event(self,op,*args):
        self.o[op]+=1
    def read(self,t):
        return [self.v[i] for i in t]
    def words_out(self):
        return [self.read(w) for w in self.a+self.d]
    def marker(self,name,i,fn,*args):
        prior=self.o.copy()
        fn(*args)
        delta=self.o-prior
        assert self.pending is None
        self.stages.append(dict(part=name,i=i,T=delta['CCX']+delta['CSWAP'],
            HMR=delta['HMR'],CCX=delta['CCX'],CSWAP=delta['CSWAP']))
    def bill(self):
        assert not self.pending and len(self.free)==30 and all(not self.v[t] for t in self.free)
        assert sum(d['T'] for d in self.stages)==self.o['CCX']+self.o['CSWAP']
        return dict(peak_Q=self.peak, T=self.o['CCX']+self.o['CSWAP'], CCX=self.o['CCX'],
            CSWAP=self.o['CSWAP'], HMR=self.o['HMR'], unpaid=0,
            breakdown={name:{k:sum(d[k] for d in self.stages if d['part']==name)
                  for k in ('T','CCX','CSWAP','HMR')} for name in sorted({s['part'] for s in self.stages})})
    def mac(self,a,b,d):
        """d ^= a*b. Two temporary basis changes of controls, one on the target.
        Lists are plane views of distinct qubits, not workspace in the circuit.
        """
        assert len(set(a+b+d))==36 and self.spare.isdisjoint(a+b+d)
        x,y,z=map(self.read,(a,b,d))
        for i,ls,j,rs in product_program():
            for k in ls:x[i]^=x[k]; y[i]^=y[k]
            for k in rs:z[k]^=z[j]
            z[j]^=x[i]&y[i]
            for k in rs:z[k]^=z[j]
            for k in ls:x[i]^=x[k]; y[i]^=y[k]
        assert x==self.read(a) and y==self.read(b)
        for k,r in zip(d,z):self.v[k]=r
        self.o['CCX']+=42
    def div1(self,d,x,monic,undo=False):
        if not d:return
        if monic and not undo:self.add(x,d[-1])
        seq=range(len(d)-1)
        for j in (seq if undo else reversed(seq)):self.mac(x,d[j+1],d[j])
        if monic and undo:self.add(x,d[-1])
    def div_pair(self,e,den,x,undo):
        # q=X+x. Simultaneously divide a monic polynomial by q twice.
        # P=q^2 E + q*c + e'. Odd/even synthetic divisions are independent.
        if not den:
            self.add(x,e)
            return
        d=[e]+den
        if undo:self.mac(x,d[1],e)
        self.linear(x,SQ)
        if not undo:self.add(x,d[-2])
        ix=range(len(d)-2)
        for j in (ix if undo else reversed(ix)):self.mac(x,d[j+2],d[j])
        if undo:self.add(x,d[-2])
        self.linear(x,SQ,True)
        if not undo:self.mac(x,d[1],e)
    def inv_accum(self,d,w,pivot):
        # XOR conj(d)*w onto a potentially nonzero word. Never HMR this word.
        ports=d+w
        for a,b,v in tower.H:
            i,j,prep=tower.pivots(a,b)
            for s,t in prep:self.cx(ports[s],ports[t])
            k,*rest=bits(v)
            for r in rest:self.cx(pivot[k],pivot[r])
            self.ccx(ports[i],ports[j],pivot[k])
            for r in rest:self.cx(pivot[k],pivot[r])
            for s,t in reversed(prep):self.cx(ports[s],ports[t])
    def scale_pivot(self,d,b,e,h,divide):
        """Controlled b <- b/d or b <- d*b, h=>d!=0 and h=>e=0. e dirty elsewhere.
        N,T,Z,W,H are from the council 2 quadratic tower, on a different schedule.
        """
        assert all(not (self.v[h]&self.v[k]) for k in e)
        bad=self.v[h]
        for k in d:bad&=self.one^self.v[k]
        assert not bad
        def low():
            n=self.form(tower.N,d,6)
            t=self.form(tower.T,n,3)
            z=self.form(tower.Z,t,3)
            return n,t,z
        def clear(n,t,z):
            self.form(tower.Z,t,3,z)
            self.form(tower.T,n,3,t)
            self.form(tower.N,d,6,n)
        n,t,z=low()
        w=self.form(tower.W,n+z,6)
        clear(n,t,z)
        self.inv_accum(d,w,e)
        f=e if divide else d
        s=self.alloc(12)
        self.mac(f,b,s)
        self.swap(b,s,h)
        self.swap(d,e,h)
        self.product(f,0,b,0,erase=s)
        self.swap(d,e,h)
        self.inv_accum(d,w,e)
        n,t,z=low()
        self.form(tower.W,n+z,6,w)
        clear(n,t,z)
    def transfer(self,i,x,back):
        # Address i is the sole shared column. Both outer blocks keep their addresses.
        P,A=self.d[i:],self.a[i:]
        R0,B=self.d[:i][::-1],self.a[:i][::-1]
        e,b=P[0],A[0]
        C,F=P[1:],A[1:]
        h=x[11]
        source,freed=((R0,B),(C,F)) if back else ((C,F),(R0,B))
        def outer(pair,undo):
            den,num=pair
            self.div_pair(e,den,x,undo)
            self.div1([b]+num,x,False,undo)
        outer(source,False)
        self.div1(freed[0],x,True)
        if source[0]:self.scale_pivot(source[0][0],b,e,h,True)
        g=self.alloc(12)
        self.add(b,g,h)
        for den,num in ((C,F),(R0,B)):
            if den:
                self.add(g,num[-1])
                for a,d in zip(den[1:],num[:-1],strict=True):self.mac(g,a,d)
        for l,k in zip(g,b):self.remove_and(l,h,k)
        if freed[0]:self.scale_pivot(freed[0][0],b,e,h,False)
        self.div1(source[0],x,True,True)
        outer(freed,True)
        assert len(self.free)==18
        # The implicit monic coefficients are constants, not allocated wires.

    def bump(self,w,c=None,dec=False):
        """Little-endian reversible +/-1 modulo 2^len(w), optionally controlled."""
        if not w:return
        if dec:
            for a in w:self.x(a)
        if c is None:
            self.bump(w[1:],w[0])
            self.x(w[0])
        else:
            carries=[c]
            for a in w[:-1]:
                t=self.alloc()
                self.ccx(carries[-1],a,t)
                carries.append(t)
            self.cx(carries[-1],w[-1])
            for j in reversed(range(len(w)-1)):
                self.remove_and(carries[j+1],carries[j],w[j])
                self.cx(carries[j],w[j])
        if dec:
            for a in w:self.x(a)
    def shift(self,n,dec):
        for j in bits(n):self.bump(self.z[j:],None,dec)
    def test_equal(self,w,tag,out):
        neg=[v for j,v in enumerate(w) if not ((tag>>j)&1)]
        for t in neg:self.x(t)
        if len(w)==1:self.cx(w[0],out)
        else:
            chain=[w[0]]
            for t in w[1:-1]:
                s=self.alloc()
                self.ccx(chain[-1],t,s)
                chain.append(s)
            self.ccx(chain[-1],w[-1],out)
            for j in reversed(range(1,len(chain))):self.remove_and(chain[j],chain[j-1],w[j])
        for t in neg:self.x(t)
    def ge(self,t,c):
        # Disjoint aligned binary intervals covering [t,64).
        if not t:self.x(c);return
        while t<64:
            u=t&-t
            self.test_equal(self.z[u.bit_length()-1:],t//u,c)
            t+=u
    def scan(self,d,c,v,x,asc,dec):
        assert len(set([c]+v+x))==1+len(v)+12
        used={k for w in d for k in w}
        assert not used.intersection([c]+v+x)
        assert not self.spare.intersection(used.union([c]+v+x))
        plan,pay,num=line_plan(len(v),len(self.free))
        ch,phys=charge(len(v),len(self.free))
        assert phys==num
        self.o.update(ch)
        self.peak=max(self.peak,WIDTH-len(self.free)+num)
        # Reuse the same <=17 clean physical ids for each individual label.
        before=[self.read(w) for w in d]
        f=fft.convert(before,self.one)
        cond=self.v[c]
        rank=self.read(v)
        if dec:rank=[self.one^t for t in rank]
        xbits=self.read(x)
        buf=[0]*num
        total=0
        for t,a in linear_probe(f,asc):
            assert t==(TOP+total if asc else 4095-total)
            z=[cond]+[self.one^u for u in a]+rank+buf
            label_step(plan,z,xbits,LABELS[t-TOP])
            assert not any(z[13+len(v):])
            rank=z[13:13+len(v)]
            total+=1
        assert total==TOP and undo_basis(f)==before+[[self.one]+[0]*11]
        if dec:rank=[self.one^t for t in rank]
        for j,t in zip(v+x,rank+xbits,strict=True):self.v[j]=t
    def left(self,i,x,back):
        odd=i&1
        c=self.alloc()
        self.ge(i+odd,c)
        if i==R-1:
            # Final even i. The only possible hit is the zero of X+d.
            flag=self.alloc()
            self.ccx(c,self.d[i][11],flag)
            self.add(self.d[i],x,flag)
            self.bump(self.z,flag,back)
            self.remove_and(flag,c,self.d[i][11])
        else:
            if odd and back:self.bump(self.z,c,True)
            self.shift(i+1,True)
            down=bool(odd)^back
            self.scan(self.d[i:],c,self.z,x,down,down)
            self.shift(i+1,False)
            if odd and not back:self.bump(self.z,c)
        self.ge(i+odd,c)
        self.release(c)
    def right(self,i,x):
        c=self.alloc()
        self.ge(i+1,c)
        if not i:
            self.add(self.d[0],x,c)
        else:
            width=i.bit_length()
            v=[self.alloc() for _ in range(width)]
            for a in v:self.x(a)
            self.scan(self.d[:i+1][::-1],c,v,x,True,False)
            # -1 + c*(i+1) mod 2^width is i on active lanes and -1 otherwise.
            for j,a in enumerate(v):
                self.x(a)
                if not (i>>j)&1:self.cx(c,a)
                self.release(a)
        self.ge(i+1,c)
        self.release(c)
    def stage(self,i,back):
        x=self.alloc(12)
        if back:self.marker('right',i,self.right,i,x)
        else:self.marker('left',i,self.left,i,x,False)
        self.marker('arithmetic',i,self.transfer,i,x,back)
        if back:self.marker('left',i,self.left,i,x,True)
        else:self.marker('right',i,self.right,i,x)
        for t in x:self.release(t)
        assert len(self.free)==30
    def route(self,back):
        # (V descending | U, R descending | L) -> (U | V, L | R), each ascending.
        def rev():
            for a in (self.a,self.d):
                for i in range(R//2):self.swap(a[i],a[R-1-i])
        if not back:rev()
        for n in (reversed(range(R-1)) if back else range(R-1)):
            m=R-n
            c=self.alloc()
            self.test_equal(self.z,n,c)
            for a in (self.a,self.d):
                for i in range(m//2):self.swap(a[i],a[m-1-i],c)
            self.test_equal(self.z,n,c)
            self.release(c)
        if back:rev()
    def execute(self,back=False,audit=None):
        self.stages=[]
        self.o=Counter()
        self.peak=DATA+6
        if back:self.marker('route',R,self.route,True)
        for i in (reversed(range(R)) if back else range(R)):
            self.stage(i,back)
            if audit:audit(self,i,back)
        if not back:self.marker('route',R,self.route,False)
        return self.bill(),self.stages


