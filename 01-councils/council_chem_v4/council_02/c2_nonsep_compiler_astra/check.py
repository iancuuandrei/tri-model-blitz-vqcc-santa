# SPDX-License-Identifier: Apache-2.0
"""Single-loader experiments for Council 2. Run only under ../guard.py."""
from pathlib import Path
import sys
import os
import gzip
from collections import Counter
from itertools import product
import importlib.util
import hashlib
import time
import json
import psutil
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
OFF = ROOT / 'data/official/verifiers/dfthcsos'
ONE = ROOT / 'sota_strike/chem_astra89_certify_v7apex_267m_allgreen/release/submission.npz'
TWO = ROOT / 'sota_strike/chem_astra_v4apex_rtx5050_allgreen/submission_28_63_24_j5_rank426.npz'
K = 7
def pair(path):
    with np.load(path,allow_pickle=False) as data:
        words = data['angle_words'][:,5*(K-1):5*(K+1)].copy()
    assert words.shape[1]==10 and 0 <= words.min() <= words.max() < 128
    return tuple((w.astype(np.int64) @ (1 << np.arange(0,35,7,dtype=np.int64))) for w in np.hsplit(words,2))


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

def linear_extension(inputs,outputs,size):
    # Construct columns of a map on GF(2)^size with prescribed values.
    piv={}
    for x,y in zip(inputs,outputs):
        while x:
            i=x.bit_length()-1
            if i not in piv:
                piv[i]=x,y
                break
            a,b=piv[i]
            x^=a;y^=b
        if not x:
            assert not y
    ans=[]
    for i in range(size):
        if i not in piv:
            ans.append(0)
        else:
            x,y=piv[i]
            ans.append(y^mix(ans,x^(1<<i)))
    return ans

def paired(a,b):
    # Return X, A+X, B+X. X agrees with A and B on independent inputs.
    d=len(a)
    links=factor(a+b)[2]
    targets=[]; inputs=[]
    for link in links:
        p,q=link&((1<<d)-1),link>>d
        if p and q and rk(inputs+[p,q])==len(inputs)+2:
            common=mix(a,p)
            assert common==mix(b,q)
            inputs.extend((p,q));targets.extend((common,common))
    x=linear_extension(inputs,targets,d)
    return x,[u^v for u,v in zip(a,x)],[u^v for u,v in zip(b,x)]

def grouped(cols, v):
    # Each tuple is (high truth, low truth, high truth, low truth, output).
    # cols index nonzero l and hold a column of bits indexed by h.
    basis,C,_=factor(cols)
    low=xt([0]+C,len(basis))
    if len(basis)%2:
        basis.append(0);low.append(0)
    return [(basis[i],low[i],basis[i+1],low[i+1],v)
            for i in range(0,len(basis),2)]

def shift(i,twist,lo=5):
    l=i&((1<<lo)-1)
    if twist=='cx':
        return i^((l&1)<<lo)
    if twist=='ccx':
        return i^(((l&1)&(1^(l>>4&1)))<<lo)
    return i

PHYS=[((3<<5) if b==5 else 1<<b)<<(7*j) for j in range(5) for b in range(6)]
PRIORITY=[6*j+b for b in (5,4,3,2,1,0) for j in range(5)]

def row_partition(a,b,u,v,H):
    # For A=1840 only l=0..15 of h=57 are present. Complete the last
    # row as a combination of the fully observed rows independently per pair.
    width=len(a)
    rows=xt(a+b,H)
    prefix=(1<<15)-1
    known=prefix|(prefix<<width)
    deps=factor([w&known for w in rows])[2]
    if not deps or not deps[-1]>>(H-1):return None
    rows[-1]=mix(rows[:-1],deps[-1]^1<<(H-1))
    # Characterize row-space elements of the form (z,0), (0,z), (z,z).
    rank=rk(rows)
    ker=factor(xt(rows,2*width))[2]
    left=[k&((1<<width)-1) for k in ker];right=[k>>width for k in ker]
    def orth(A):return factor(xt(A,width))[2]
    X=orth(left);Y=orth(right);Z=orth([x^y for x,y in zip(left,right)])
    # Try even quotas first, rotate the omitted basis vectors if needed.
    for a0 in range(min(5,len(X))):
        for b0 in range(min(5,len(Y))):
            x=(X[a0:]+X[:a0])[:len(X)//2*2]
            y=(Y[b0:]+Y[:b0])[:len(Y)//2*2]
            sel=x+[k<<width for k in y]
            span=factor(sel+[k|(k<<width) for k in Z])[0]
            if len(span)!=rank:continue
            z=[k&((1<<width)-1) for k in span[len(sel):]]
            _,coeff,_=factor(span+rows)
            assert all(i<(1<<rank) for i in coeff)
            hforms=xt(coeff[rank:],rank)
            terms=[];j=0
            for block,mask in zip((x,y,z),(u,v,u^v)):
                for i in range(0,len(block),2):
                    end=i+1==len(block)
                    terms.append((hforms[j+i],block[i]<<1,0 if end else hforms[j+i+1],
                                  0 if end else block[i+1]<<1,mask))
                j+=len(block)
            assert len(terms)==(rank+1)//2
            return terms,[len(x),len(y),len(z)]
    return None

def dense(delta,twist):
    n=len(delta);m=32;H=(n+m-1)//m
    table=[[None]*m for _ in range(H)]
    for i,y in enumerate(delta):
        a=shift(i,twist)
        table[a//m][a%m]=int(y)
    assert all(v is not None for row in table[:-1] for v in row)
    high=[row[0] for row in table]
    low=[x^high[0] for x in table[0]]
    center=[(x^high[h]^low[l]) if x is not None else 0
            for h,row in enumerate(table) for l,x in enumerate(row)]
    if n==1473 and twist=='id':
        # Isolate all directions that only depend on h16 or on the low nibble.
        v=[int(x) for x in delta]
        within=[v[i]^v[i&~15]^v[i&15]^v[0] for i in range(n)]
        out=factor(factor(within)[0]+PHYS)[0]
    else:
        out=PHYS[:]
    assert len(out)==30
    _,coord,_=factor(out+center)
    coords=coord[30:]
    assert max(coords).bit_length()<=30
    mats=[]
    for i in range(30):
        mats.append([sum(((x>>i)&1)<<h for h,x in enumerate(coords[j::32])) for j in range(1,32)])
    terms=[];pairs=[]
    for i in range(0,30,2):
        a,b=mats[i:i+2];u,v=out[i:i+2]
        masked=[x&((1<<(H-1))-1) for x in a+b]
        r0=rk(masked[:31]);r1=rk(masked[31:]);r2=rk(masked)
        g=grouped(a,u)+grouped(b,v)
        x,y,z=paired(a,b)
        opt=grouped(x,u^v)+grouped(y,u)+grouped(z,v)
        if len(opt)<len(g):
            g=opt
        row_split=None
        if n==1840:
            sol=row_partition(a,b,u,v,H)
            if sol and len(sol[0])<=len(g):
                g,row_split=sol
        terms+=g
        # A mixed gate adds at most two high vectors to the joint span.
        lb=(r2+1)//2
        pairs.append(dict(full_rows_rank=[r0,r1,r2],w=len(g),lower=lb,
                          shared_split=[rk(x),rk(y),rk(z)],row_split=row_split))
    profile=dict(pairs=pairs,lower=sum(p['lower'] for p in pairs),
                 independent=sum((rk(mat)+1)//2 for mat in mats),
                 ordinary=sum(rk(mat) for mat in mats),mixed=len(terms))
    if n==1840:
        masked=[[c&((1<<(H-1))-1) for c in m0] for m0 in mats]
        profile['all_axis_ranks']=dict(Counter(map(rk,masked)))
        profile['all_axis_pair_ranks']=dict(Counter(rk(a+b) for j,a in enumerate(masked) for b in masked[:j]))
    return high,low,terms,profile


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

def score_fit(x,y,yp):
    def lanes(v):
        return (v[:,None]>>np.arange(0,35,7))&127
    err=abs((lanes(yp)-lanes(y)+64)%128-64)
    return dict(word_match=int(np.sum(err==0)),word_total=int(err.size),
                exact_rows=int(np.sum(y==yp)),circular_mae_ticks=round(float(err.mean()),6),
                differing_bits=sum(int(a).bit_count() for a in y^yp),real_previous_sha256=digest(x.astype('<i8').tobytes()))

def synthesize(x,y,d,L,variant='local'):
    n=len(x); H=(n+31)//32
    # In the shared variant only four low masks have child-local parameters.
    # All additional low modes have independent parent parameters.
    t=4 if variant=='shared' else L
    masks=ORDER[:L] if variant!='cubic' else [1,2,4,8,7]
    P=[pattern(m) for m in masks]
    assert len(P)==L and rk([65535]+P)==L+1 and t<=d<=30*t
    rows=[[] for _ in range(30)]
    extra={}
    for i in range(d):
        rows[PRIORITY[i%30]].append(P[((i%30)+(i//30))%t])
    for i in range(t,L):
        ch=PRIORITY[d+i-t]
        assert not rows[ch]
        extra[ch]=P[i]
    # Prove independence using the whole flattened block, including short tails.
    free=[sum(v<<(35*l) for l in ones(p)) for v,row in zip(PHYS,rows) for p in row]
    short=(1<<(35*((n-1)%16+1)))-1
    assert rk(free)==rk([v&short for v in free])==d
    data=[int(v) for v in (x^y)]
    high=[0]*H;lo=[0]*32;terms=[];approx=[0]*n
    # Fit nearest binary codewords. Two 16-row children share one offset bit.
    for ch,(v,row) in enumerate(zip(PHYS,rows)):
        b=next(ones(v))
        allcodes=[mix(row,i) for i in range(1<<len(row))]
        a=[0]*len(row);z=[0]*len(row);par=0
        for h in range(H):
            block=data[32*h:32*h+32]; valid=(1<<len(block))-1
            goal=sum(((u>>b)&1)<<i for i,u in enumerate(block))
            best=None
            for offset in (0,1):
                base=valid*offset
                if row:
                    j0=min(range(len(allcodes)),key=lambda j:((goal^base^allcodes[j])&valid&65535).bit_count())
                    j1=min(range(len(allcodes)),key=lambda j:(((goal^base)>>16^allcodes[j])&(valid>>16)).bit_count())
                    candidate=base^allcodes[j0]^(allcodes[j1]<<16)
                    elt=(((candidate^goal)&valid).bit_count(),offset,j0,j1,0,candidate)
                    if best is None or elt<best:best=elt
                else:
                    for e in range(1+int(ch in extra)):
                        u=extra.get(ch,0)*e
                        candidate=base^u^(u<<16)
                        elt=(((candidate^goal)&valid).bit_count(),offset,0,0,e,candidate)
                        if best is None or elt<best:best=elt
            _,offset,j0,j1,e,candidate=best
            high[h]^=v*offset
            par|=e<<h
            for j in ones(j0): a[j]|=1<<h
            for j in ones(j0^j1): z[j]|=1<<h
            for j in ones(candidate&valid):
                approx[32*h+j]^=v
        for j,p in enumerate(row):
            terms.append((a[j],p|(p<<16),z[j],p<<16,v))
        if ch in extra:
            p=extra[ch]
            terms.append((par,p|(p<<16),0,0,v))
    yp=x^np.array(approx,dtype=np.int64)
    interaction=[sum((approx[j+i]^approx[j])<<(35*(j//16)) for j in range(0,n-15,16)) for i in range(1,16)]
    r=rk(interaction)
    assert r==L,(n,variant,d,L,r)
    # Quotient by pure high and pure low on the fully known rectangle.
    # Each mixed CCX writes into one output direction, even after fanout.
    v=np.array(approx[:n//32*32],dtype=np.int64).reshape(-1,32)
    rect=v^v[:,0:1]^v[0:1]^v[0,0]
    output_lb=rk(rect.ravel())
    if n!=1840:
        assert output_lb==len(terms),(n,d,L,variant,output_lb,len(terms))
    local_lb=0
    for bit in (next(ones(u)) for u in PHYS):
        cols=[bits(row) for row in ((rect.T[1:]>>bit)&1)]
        local_lb+=(rk(cols)+1)//2
    return high,lo,terms,yp,dict(L16=r,local_L=t,d_per_16=d,parent_extra=len(extra),variant=variant,
                                 mixed_out_rank=output_lb,fixed_axis_rank2_lb=local_lb,
                                 fit=score_fit(x,y,yp))

def twist_scan(delta):
    # Every nonzero linear parity plus nonlinear perturbations; rank on a
    # completely observed Cartesian prefix is a lower bound for any completion.
    n=len(delta);full=(n//16)&~1
    v=delta[:16*full].reshape(full,16)
    results={}
    g0=np.arange(16,dtype=np.int64)
    def marks(u):
        d=u^u[:,0:1]^u[0:1]^u[0,0]
        return (rk(d.ravel()),rk([sum(int(z)<<(35*i) for i,z in enumerate(row)) for row in d]))
    for kind in ('identity','cx','ccx1','ccx2'):
        hist=Counter()
        for m in (range(1) if kind=='identity' else range(1 if kind=='cx' else 0,16)):
            x=np.array([(int(i)&m).bit_count()&1 for i in g0])
            if kind.startswith('ccx'):x^=(g0&3)==3
            if kind=='ccx2':x^=(g0&12)==12
            mutated=v[np.arange(full)[:,None]^x[None,:],g0]
            hist[marks(mutated)]+=1
        results[kind]={f'm{m}_bank{r}':c for (m,r),c in sorted(hist.items())}
    return dict(full_rows=full,counts=results)

def positive_twist(delta):
    # A controlled counterexample using a true fitted scalar field.
    H=(len(delta)//16)&~1
    d=delta[:H*16].reshape(H,16)
    b=d[:,0].copy()
    a=np.arange(16)
    zz=b[np.arange(H)[:,None]^((a&3)==3)]
    def rank(y):return rk((y^y[0]^y[:,0:1]^y[0,0]).ravel())
    return dict(before=rank(zz),after=rank(zz[np.arange(H)[:,None]^((a&3)==3),a]))

def control_circuit(x,y,mode):
    # A real bank sample repeated along a synthetic nonlinear address orbit.
    b=[int(z) for z in (x^y)[::16]]
    if len(b)%2:b.append(b[-1])
    hi=b[::2]; dif=[a^z for a,z in zip(hi,b[1::2])]
    terms=[]
    for v in PHYS:
        bit=next(ones(v))
        f=sum(((z>>bit)&1)<<i for i,z in enumerate(dif))
        terms.append((f,65535<<16,0,0,v))
    yp=x^np.array([b[(a>>4)^int((a&3)==3)] for a in range(len(x))],dtype=np.int64)
    return Circuit(mode).build(hi,[0]*32,terms,len(x),'sccx'),yp


def projected_resources():
    spec=importlib.util.spec_from_file_location('prepare',OFF/'scoreinfra/costs_prepare.py')
    module=importlib.util.module_from_spec(spec);sys.modules['prepare']=module
    spec.loader.exec_module(module)
    rec={}
    for R,B,C in [(11,127,37),(28,63,24)]:
        model=module.SpinFreeData_V1(R,B,C,76,10,7)
        o=model.outer_state_prep_qubit_cost();i=model.inner_state_prep_qubit_cost()
        rec[str(76+R*B)]=dict(
            Q=o['persistent']+i['persistent']+35+max(o['temporary'],i['temporary'],82),
            T_nl=model.outer_state_prep()+model.inner_state_prep()+model.givens_rotations())
    return rec

def run():
    assert sys.flags.isolated and sys.dont_write_bytecode
    assert len(psutil.Process().cpu_affinity())==1 and not os.getenv('CUDA_VISIBLE_DEVICES')
    start=time.perf_counter()
    files=[ONE,TWO,OFF/'scoreinfra/circuits.py',OFF/'verify.py',
           OFF/'scoreinfra/costs_prepare.py',HERE.parent/'guard.py',HERE/'check.py',
           HERE.parents[1]/'DISCOVERY_ARCHIVE/SCHEMA.json']
    receipt=dict(status='VERIFIED',scope='single k=7, zero-based; explicit local reversible gate IR; no official SCORE or KMB',
                 input_sha256={str(f.relative_to(ROOT)):digest(f.read_bytes()) for f in files},
                 pair_columns=[30,40],J=5,brot=7,projected_cost_inputs=projected_resources(),
                 raw={},families=[],circuits=[])
    # SCHEMA.json uses required, type, enum and pattern only.
    import re
    schema=json.loads(files[-1].read_text(encoding="utf-8-sig"))
    disc=json.loads(Path('discovery.json').read_text(encoding="utf-8-sig"))
    assert isinstance(disc,dict) and set(schema['required'])<=disc.keys()
    for k,spec in schema['properties'].items():
        assert isinstance(disc[k],{'string':str,'boolean':bool}[spec['type']])
        assert 'pattern' not in spec or re.fullmatch(spec['pattern'],disc[k])
        assert 'enum' not in spec or disc[k] in spec['enum']
    assert disc['discovery_id']=='D-CHEM-0026'
    receipt['discovery_schema_valid']=True
    rec=receipt['circuits'];best={}
    dest='circuits.jsonl.gz'
    with gzip.GzipFile(dest,'wb',compresslevel=3,mtime=0) as pack:
        for path in (TWO,ONE):
            x,y=pair(path)
            N=len(x)
            info=receipt['raw'][str(N)]=dict(
                prev_sha256=digest(x.astype('<i8').tobytes()),next_sha256=digest(y.astype('<i8').tobytes()),
                twist=twist_scan(x^y),control=positive_twist(x^y),cases={})
            for tw in (('id','ccx') if N==1840 else ('id','cx')):
                hi,lo,terms,profile=dense(x^y,tw)
                info['cases'][tw]=profile
                for mode in ('unitary','hmr'):
                    c=Circuit(mode).build(hi,lo,terms,N,tw,True)
                    r=record(pack,f'raw_{N}_{tw}_{mode}',c,x,y)
                    rec.append(r)
                    print(r['name'],r['mean_T'],r['q'],'write floor',profile['lower'],'actual',len(terms),flush=True)
            for mode in ('unitary','hmr'):
                c,yp=control_circuit(x,y,mode)
                rec.append(record(pack,f'control_twist_{N}_{mode}',c,x,yp))
            sizes=(1840,) if N==1840 else (1473,1462)
            for n in sizes:
                if n==1840:
                    jobs=[(d,L,'local') for L,D in ((7,[120,125,180,186]),(12,[105,176]),(15,[93,170])) for d in D]
                else:
                    jobs=[(d,L,'shared') for d,L in product((8,12,16,20),range(7,13))]
                    jobs+=[(d,L,'local') for d,L in product((8,12,16,20),range(7,13)) if d>=L]
                    jobs.extend((30,L,'local') for L in (7,8,12))
                    if n==1473:jobs.append((20,5,'cubic'))
                for d,L,version in jobs:
                    hi,lo,terms,yp,profile=synthesize(x[:n],y[:n],d,L,version)
                    entry=dict(A=n,d=d,low=L,**profile,results={})
                    receipt['families'].append(entry)
                    for mode in (('unitary','hmr','ccz') if version=='cubic' else ('unitary','hmr')):
                        name=f'fit_{n}_{version}_d{d}_L{L}_{mode}'
                        c=Circuit(mode).build(hi,lo,terms,n)
                        r=record(pack,name,c,x[:n],yp)
                        rec.append(r)
                        t=r['mean_T']
                        entry['results'][mode]=dict(name=name,mean_T=t,q=r['q'],projected_15x=15*t)
                        if version!='cubic':
                            expected=(51 if n==1840 else 39)+L+profile['local_L']-4
                            expected=(2 if mode=='unitary' else 1)*expected+d+profile['parent_extra']+int(n==1473)
                            assert t==expected,(name,expected,t)
                        if n!=1840 and version!='cubic':
                            for limit in [8,12,16,20]:
                                if d>=limit:
                                    key=f'{n}_{limit}_{mode}'
                                    if key not in best or t<best[key]['T']:
                                        best[key]=dict(T=t,name=name,q=r['q'])
                    if n==1840 or (d==20 and L in (5,7,12)):
                        print(n,version,d,L,[(m,s['mean_T']) for m,s in entry['results'].items()],profile['fit']['circular_mae_ticks'],flush=True)
    receipt['verified_template_minima_L16_7_to_12']=best
    receipt['streams_sha256']=digest(Path(dest).read_bytes())
    receipt['summary']=dict(circuits=len(rec),directed=sum(r['directed'] for r in rec),
                            dirty_directed=sum(r['extra_dirty_directed'] for r in rec),
                            mutations=sum(len(r['mutations']) for r in rec),max_q=max(r['q'] for r in rec),
                            branches="symbolic GF2, distinct independent outcome per HMR, no conditioned bit flips")
    receipt['one_core']=psutil.Process().cpu_affinity()
    receipt['seconds']=round(time.perf_counter()-start,4)
    json.dumps(receipt,indent=2)
    receipt['peak_rss_bytes']=psutil.Process().memory_info().peak_wset
    assert receipt['peak_rss_bytes']<880_000_000 and receipt['seconds']<360
    for _ in range(2):
        Path('receipt.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')
        current=psutil.Process().memory_info().peak_wset
        if current<=receipt['peak_rss_bytes']:break
        receipt['peak_rss_bytes']=current
    print(receipt['summary'],receipt['peak_rss_bytes'],receipt['seconds'],flush=True)
    print(receipt['projected_cost_inputs'],best,flush=True)
if __name__=='__main__':
    run()

