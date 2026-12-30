# Colab V8 adaptation, Apache-2.0
# SPDX-License-Identifier: Apache-2.0
# Modified #92, math and symbolic replay excerpts. See NOTICE and adapt92.py.
import numpy as np, json, hashlib
from collections import Counter
def ones(x):
    while x:
        b=x&-x
        yield b.bit_length()-1
        x^=b

def mix(tab, mask):
    out=0
    for bit in ones(mask):
        out^=tab[bit]
    return out

def factor(seq):
    # A sequence of GF(2) columns in arbitrary ambient dimension.
    # Return independent columns, reconstruction coefficients and kernel.
    piv={}; cols=[]; coeff=[]; ker=[]
    for i,w in enumerate(seq):
        x=int(w); c=0; e=1<<i
        while x:
            t=x.bit_length()-1
            if t not in piv:
                cols.append(int(w)); m=1<<(len(cols)-1)
                piv[t]=(x,c^m,e)
                c=m
                break
            a,b,z=piv[t]
            x^=a;c^=b;e^=z
        if not x:
            ker.append(e)
        coeff.append(c)
    return cols,coeff,ker

def rk(xs):
    return len(factor(xs)[0])

def xt(rows,n):
    return [sum((int(v)>>j&1)<<i for i,v in enumerate(rows)) for j in range(n)]



def anf(w):
    # Positive-polarity Reed-Muller coefficients on a prefix (a down-set).
    w=list(w)
    mask=1
    while mask<len(w):
        for i in range(len(w)):
            if i&mask:
                w[i]^=w[i^mask]
        mask*=2
    return w

def packed_anf(w,n):
    return sum(b<<i for i,b in enumerate(anf([w>>i&1 for i in range(n)])))

def expand(w,n):
    return sum(1<<i for i in range(n) if (i&w)==w)
PHYS=[((3<<5) if b==5 else 1<<b)<<(7*j) for j in range(5) for b in range(6)]
PRIORITY=[6*j+b for b in (5,4,3,2,1,0) for j in range(5)]
class Circuit:
    """Concrete wire format. Bits 0..10 address, 11..45 words, 46..127 work."""
    def __init__(self,mode):
        self.mode=mode
        self.ops=[]; self.free=set(range(46,128)); self.peak=46; self.b=0
        self.writes=[]
    def add(self,gate,*qs):
        self.ops.append((gate,*qs))
    def take(self):
        q=min(self.free)
        self.free.remove(q)
        self.peak=max(self.peak,q+1)
        return q
    def drop(self,q):
        assert q not in self.free and q>=46
        self.free.add(q)
    def write(self,mask,*qs):
        # Conjugate target fanout. Works for every initial word.
        ids=[11+i for i in ones(mask)]
        if not ids:
            return
        if not qs:
            for i in ids:
                self.add("X",i)
        elif len(qs)==1:
            for i in ids:
                self.add("CX",qs[0],i)
        else:
            for i in ids[1:]:
                self.add("CX",ids[0],i)
            self.writes.append(len(self.ops))
            self.add("CCX",*qs,ids[0])
            for i in ids[1:]:
                self.add("CX",ids[0],i)
    def erase(self,q,controls):
        if self.mode=="unitary":
            assert len(controls)==2
            self.add("CCX",*controls,q)
        else:
            self.add("HMR",q,self.b)
            self.add("CZ_IF" if len(controls)==2 else "CCZ_IF",*controls,self.b)
            self.b+=1
        self.drop(q)
    def twist(self,twist):
        if twist=="sccx":
            self.add("CCX",0,1,4)
        if twist=="cx":
            self.add("CX",0,5)
        if twist=="ccx":
            self.add("X",4);self.add("CCX",0,4,5);self.add("X",4)
    def basis(self,n,offset,needed):
        wires={1<<i:offset+i for i in range((n-1).bit_length())}
        need=set(needed)-{0}
        for m in sorted(need,reverse=True):
            while m.bit_count()>1:
                m^=1<<(m.bit_length()-1)
                need.add(m)
        built=[]
        for m in sorted(need):
            if m in wires:
                continue
            j=1<<(m.bit_length()-1)
            q=self.take()
            controls=(wires[m^j],wires[j])
            self.add("CCX",*controls,q)
            wires[m]=q
            if self.mode=="ccz" and m==7 and offset==0:
                # The isolated cubic consumes xy only during construction.
                assert 3 not in needed and built[-1][0]==3
                _,w,c=built.pop()
                self.erase(w,c)
                del wires[3]
                controls=(0,1,2)
            built.append((m,q,controls))
        return wires,built
    def release(self,lst):
        for _,q,c in reversed(lst):
            self.erase(q,c)
    def linear(self,q,a,b,high,low):
        if (a^b)&1:
            self.add("X",q)
        for mask,bank in ((a,high),(b,low)):
            for i in ones(mask&~1):
                self.add("CX",bank[i],q)
    def build(self,hi,lo,terms,n,twist='id',full=False):
        self.twist(twist)
        H=len(hi);M=len(lo)
        assert M==32 and (n+31)//32==H
        high=hi.copy();low=lo.copy()
        tail=(n%32==1 and twist=='id' and not full)
        if tail:
            # One address at the highest h. No live mixed terms need that pivot.
            sub=sum(1<<i for i in range(H-1) if i&(H-1)==i)
        raw=[]
        for a,p,b,q,v in terms:
            if tail:
                a2=(a&((1<<(H-1))-1))|(((a&sub).bit_count()%2)<<(H-1))
                b2=(b&((1<<(H-1))-1))|(((b&sub).bit_count()%2)<<(H-1))
                if (((a^a2)>>(H-1))&p)^(((b^b2)>>(H-1))&q):
                    high[-1]^=v
                a,b=a2,b2
            # (a+q)(b+p) = ap + bq + ab + pq; fold ab and pq for free.
            for j in ones(a&b):
                high[j]^=v
            for j in ones(p&q):
                low[j]^=v
            raw.append((packed_anf(a,H),packed_anf(q,M),packed_anf(b,H),packed_anf(p,M),v))
        high=anf(high);low=anf(low)
        required=set(range(M)) if full else set(i for i,v in enumerate(low) if v)
        for _,p,_,q,_ in raw:
            required.update(ones(p|q))
        hh,hb=self.basis(H,5,set(range(H-int(tail))))
        ll,lb=self.basis(M,0,required)
        self.banks=[len(hb),len(lb)]
        self.term_count=len(raw)
        for i,v in enumerate(high):
            if not i:
                self.write(v)
            elif tail and i==H-1:
                j=1<<(i.bit_length()-1)
                self.write(v,hh[i^j],hh[j])
            else:
                self.write(v,hh[i])
        for i,v in enumerate(low):
            if i:
                if v:self.write(v,ll[i])
            else:self.write(v)
        r=self.take();s=self.take()
        for a,p,b,q,v in raw:
            self.linear(r,a,p,hh,ll);self.linear(s,b,q,hh,ll)
            self.write(v,r,s)
            self.linear(s,b,q,hh,ll);self.linear(r,a,p,hh,ll)
        self.drop(r);self.drop(s)
        self.release(lb);self.release(hb)
        self.twist(twist)
        assert self.free==set(range(46,128))
        return self


def digest(b):
    return hashlib.sha256(b).hexdigest()

def bits(a):
    return int.from_bytes(np.packbits(a,bitorder="little").tobytes(),"little")

def planes(v,width):
    return [bits((v>>i)&1) for i in range(width)]

def fixture(x,y):
    # All rows in both directions followed by two independent dirty targets.
    n=len(x);a=np.tile(np.arange(n,dtype=np.int64),4)
    d=x^y
    z=np.random.default_rng(216+len(x)).integers(1<<35,size=n,dtype=np.int64)
    src=np.concatenate([x,y,z,z^d])
    dst=np.concatenate([y,x,z^d,z])
    first=planes(a,11)
    return first+planes(src,35)+[0]*82,first+planes(dst,35)+[0]*82,(1<<(4*n))-1

def replay(ops,check):
    # Independent packed simulator. The phase is an affine polynomial in
    # fresh measurement bits since none of them can control an X or CX.
    src,goal,allbits=check
    w=src.copy(); phase={-1:0}; active=None
    for i,op in enumerate(ops):
        kind=op[0]
        if kind.startswith("Z_POW"):
            return "rotation",active
        last=kind in ("HMR","CZ_IF","CCZ_IF")
        ids=op[1:-1] if last else op[1:]
        if len(set(ids))!=len(ids) or min(ids)<0 or max(ids)>=128:
            return "wire",active
        if kind=="CX":
            w[op[2]]^=w[op[1]]
        elif kind=="X":
            w[op[1]]^=allbits
        elif kind=="CCX":
            v=w[op[1]]&w[op[2]]
            w[op[3]]^=v
            if active is None and 11<=op[3]<46 and v:
                active=i
        elif kind=="HMR":
            q,b=op[1:]
            assert b not in phase
            phase[b]=w[q]
            w[q]=0
        elif kind=="CZ_IF":
            phase[op[3]]^=w[op[1]]&w[op[2]]
        elif kind=="CCZ_IF":
            phase[op[4]]^=w[op[1]]&w[op[2]]&w[op[3]]
        elif kind=="Z":
            phase[-1]^=w[op[1]]
        else:
            raise ValueError(op)
    if any(phase.values()):return "phase",active
    if w[:11]!=goal[:11]:return "selection",active
    if any(w[46:]):return "dirty",active
    if w[11:46]!=goal[11:46]:return "word",active
    return "ok",active

REG={"selection":list(range(11)),**{"word_"+str(j):list(range(11+7*j,18+7*j)) for j in range(5)}}
def record(pack,name,c,x,y):
    check=fixture(x,y)
    # Write/read the concrete gate stream, not the abstract factorization.
    obj={"name":name,"ops":c.ops,"registers":REG}
    serialized=json.dumps(obj,sort_keys=True,separators=(',',':')).encode()
    pack.write(serialized+b'\n')
    doc=json.loads(serialized)
    ops=doc['ops']
    assert doc['registers']==REG
    status,active=replay(ops,check)
    assert status=='ok' and active is not None,(name,status)
    assert active in c.writes
    counts=Counter(op[0] for op in ops)
    assert set(counts)<=set("X CX CCX HMR CZ_IF CCZ_IF".split())
    assert counts['HMR']==counts['CZ_IF']+counts['CCZ_IF']
    qmax=1+max(max(op[1:-1] if op[0] in ('HMR','CZ_IF','CCZ_IF') else op[1:]) for op in ops)
    assert qmax==c.peak<=128 and (counts["HMR"]==0)==(c.mode=="unitary")
    muts={}
    def test(k,program,want,case=check):
        got,_=replay(program,case)
        assert got==want,(name,k,got,want)
        muts[k]=got
    test("deleted_write",ops[:active]+ops[active+1:],"word")
    for tag,op,want in [('address',('X',10),'selection'),('workspace',('X',46),'dirty'),
                         ('phase',('Z',0),'phase'),('oversize',('X',128),'wire'),
                         ('rotation',('Z_POW',0),'rotation')]:
        test(tag,ops+[op],want)
    altered=check[1].copy()
    altered[45]^=1<<(2*len(x)-1)
    test("last_inverse_target",ops,'word',(check[0],altered,check[2]))
    for kind in ('CZ_IF','CCZ_IF'):
        if counts[kind]:
            i=next(i for i,op in enumerate(ops) if op[0]==kind)
            test('omitted_'+kind,ops[:i]+ops[i+1:],'phase')
    return dict(name=name,A=len(x),gates=dict(counts),q=qmax,z_pow=0,mode=c.mode,
                directed=2*len(x),extra_dirty_directed=2*len(x),phase_all_outcomes=True,
                mutations=muts,ccx=counts["CCX"],mean_T=counts["CCX"]+counts["CCZ_IF"]/2,
                basis_ccx=c.banks,nonseparated_products=c.term_count,
                sha256_json_line=digest(serialized),
                target_sha256=digest(y.astype("<i8").tobytes()))


ORDER=[1,2,4,8,3,5,6,9,10,12,7,11,13,14,15]
def pattern(m):
    # Constant term one, balanced for degrees 1..3.
    anchored=(65535^expand(m,16))
    if m.bit_count()>1 and m!=15:
        anchored^=expand((~m&15)&-(~m&15),16)
    return anchored
