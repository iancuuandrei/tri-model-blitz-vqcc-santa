# SPDX-License-Identifier: Apache-2.0
"""Reversible G1 and G2 translations and Newton maps from sorted h9 in the fixed DQI benchmark.
Only invocation: python -I -B ..\guard.py check.py
"""
from collections import Counter
import hashlib
from itertools import groupby
import json
from pathlib import Path
import sys
import numpy as np
import psutil

HERE = Path(__file__).resolve().parent
R7 = HERE.parents[1] / "pair_council_07"
assert __debug__ and sys.flags.isolated and sys.dont_write_bytecode
assert Path.cwd() == HERE

def sha(buf):
    return hashlib.sha256(memoryview(buf)).hexdigest()

def subset(mask):
    return [i for i in range(mask.bit_length()) if (mask >> i) & 1]

def xor(xs):
    a = 0
    for b in xs:
        a ^= b
    return a

def mul(a, b):
    c = 0
    while b:
        if b & 1:
            c ^= a
        a = (a << 1) ^ (0x1053 if a & 2048 else 0)
        b >>= 1
    return c

def power(x, n):
    t = 1
    while n:
        if n & 1:
            t = mul(t, x)
        x = mul(x, x)
        n //= 2
    return t

def inv(x):
    assert x
    return power(x, 4094)

def span(basis):
    a = [0]
    for b in basis:
        a.extend([x ^ b for x in a])
    return a

# R6 chair/tower.py, receipts/tower.json. h9 stores indices in this basis, not raw field integers.
BASIS = [1, 937, 1198, 70, 196, 1441, 12, 959, 1853, 808, 1328, 2937]
assert BASIS == json.loads((R7.parent / "pair_council_06/receipts/tower.json").read_text())["VERIFIED"]["basis"]
EL = span(BASIS)
IX = {x:i for i,x in enumerate(EL)}
assert len(IX) == 4096 and all(power(x,8)==x for x in EL[:8])
Y = [power(x,8)^x for x in EL[::8]]
assert len(set(Y)) == 512
# Tag the root y=0 with a complement bit of the linear image. Its removal is linear.
TAG = next(i for i,e in enumerate(BASIS) if e not in set(Y))

def tensor():
    """Multiply 9 input bits (projection of a prefix) by 12 general bits for 36 CCX."""
    h = 12
    conjugates = [power(h, 8**i) for i in range(4)]
    assert len(set(conjugates)) == 4
    s = 1
    for x in conjugates[1:]:
        s = mul(s, inv(h ^ x))
    # Tr_{K/F8}(s h^i) = 0 for i < 3 by interpolation at the four conjugates.
    # Coordinates of K and of the trace-zero image.
    xb = [mul(power(h,j),a) for j in range(4) for a in BASIS[:3]]
    left = {x:i for i,x in enumerate(span([mul(s,a) for a in xb[:9]]))}
    right = {x:i for i,x in enumerate(span(xb))}
    assert len(right)==4096 and set(left)==set(Y)
    def ev(c,n,z):
        if z is None:
            return (c >> (3*(n-1))) & 7
        return IX[xor(mul(EL[(c>>(3*i))&7], power(z,i)) for i in range(n))]
    pts = EL[:5]
    terms = []
    for z in pts+[None]:
        # Interpolation for coefficient polynomials of degree at most five, including infinity.
        scale = s
        for t in pts:
            if z != t:
                scale = mul(scale,h^t)
                if z is not None:
                    scale = mul(scale,inv(z^t))
        al = [ev(left[Y[1<<i]],3,z) for i in range(9)]
        bl = [ev(right[b],4,z) for b in BASIS]
        for i in range(3):
            for j in range(i,3):
                mask = (1<<i) | (1<<j)
                a = sum(((v&mask).bit_count() & 1)<<k for k,v in enumerate(al))
                b = sum(((v&mask).bit_count() & 1)<<k for k,v in enumerate(bl))
                o = power(937,i+j)
                if i == j:
                    o ^= xor(power(937,i+k) for k in range(3) if k!=i)
                c = IX[mul(o,scale)]
                assert a and b and c
                terms.append((a,b,c))
    for i in range(9):
        for j in range(12):
            out = xor(c for a,b,c in terms if (a>>i)&1 and (b>>j)&1)
            assert EL[out] == mul(Y[1<<i],BASIS[j])
    assert len(terms) == 36
    return s,terms

SCALE, TERMS = tensor()
# Conjugate each CCX with reversible, unconditional changes of basis.
def compiler(terms):
    """Make a literal list of CX/CCX per product on local wires p0..8, b0..11, out0..11."""
    def pivot(mask,base,transpose=False):
        bits = [x+base for x in subset(mask)]
        p = bits[0]
        return p,[(p,q) if transpose else (q,p) for q in bits[1:]]
    ops = []
    for a,b,c in terms:
        i,t = pivot(a,0)
        j,u = pivot(b,9)
        k,v = pivot(c,21,True)
        ops.extend(t+u+v)
        ops.append((i,j,k))
        ops.extend(reversed(t+u+v))
    assert all(len(set(op))==len(op) for op in ops)
    # Simulate the resulting local gates on the 108 pairs and independent dirty outputs.
    for i in range(9):
        for j in range(12):
            seed = ((i*1369+j*53+7) & 4095)
            v = (1<<i) ^ (1<<(9+j)) ^ (seed<<21)
            for op in ops:
                v ^= ((v>>op[0]) & (v>>op[-2]) & 1) << op[-1]
            assert v == (1<<i) ^ (1<<(9+j)) ^ ((seed^IX[mul(Y[1<<i],BASIS[j])])<<21)
    return ops

OPS = compiler(TERMS)
# In each rank-one term, CX gates before and after the CCX. Use two loops, without gate dispatch.
def grouped(ops):
    part = []
    out = []
    for op in ops:
        if len(op)==2:
            part.append(op)
        else:
            out.append((part,op))
            part = []
    return out,part
GROUPS, END = grouped(OPS)
assert len(GROUPS)==36

def pack(data):
    planes = []
    for col in data.T:
        for i in range(12):
            b = ((col>>i)&1).astype(np.uint8)
            planes.append(int.from_bytes(np.packbits(b,bitorder="little"),"little"))
    return planes

def unpack(planes,n):
    a = np.zeros((n,len(planes)//12),np.uint16)
    for i,x in enumerate(planes):
        b = np.frombuffer(x.to_bytes((n+7)//8,"little"),np.uint8)
        a[:,i//12] ^= (np.unpackbits(b,bitorder="little",count=n).astype(np.uint16) << (i%12))
    return a

class Circuit:
    """One integer bit-plane per live wire. Every HMR has a separately checked phase coefficient."""
    def __init__(self,data,n):
        self.v = data.copy()+[0]*36
        assert len(self.v)==876
        self.n = n
        self.one = (1<<n)-1
        self.free = set(range(840,876))
        self.peak = 840
        self.ops = Counter()
        self.paid = 0
        self.sections = {}
        self.last = Counter()
        self.loc = [list(range(12*i,12*i+12)) for i in range(35)]
        self.p = [a[3:] for a in self.loc]
        self.b = [list(range(420+12*i,432+12*i)) for i in range(35)]

    def alloc(self):
        w = min(self.free)
        self.free.remove(w)
        assert self.v[w]==0
        self.peak = max(self.peak,876-len(self.free))
        return w

    def x(self,a):
        self.v[a] ^= self.one
        self.ops["X"] += 1

    def cx(self,a,b):
        assert a!=b
        self.v[b] ^= self.v[a]
        self.ops["CX"] += 1

    def ccx(self,a,b,c):
        assert len({a,b,c})==3
        self.v[c] ^= self.v[a] & self.v[b]
        self.ops["CCX"] += 1

    def clean(self,c,*predicates):
        """One formal independent measurement, immediately paying its complete linear coefficient."""
        assert c>=840 and c not in self.free
        sign = self.v[c]
        self.v[c] = 0
        self.ops["HMR"] += 1
        for pair in predicates:
            assert c not in pair and not self.free.intersection(pair)
            if len(pair)==1:
                sign ^= self.v[pair[0]]
                self.ops["Z_IF"] += 1
            else:
                i,j = pair
                assert i!=j
                sign ^= self.v[i]&self.v[j]
                self.ops["CZ_IF"] += 1
        assert sign==0
        self.paid += self.n
        self.free.add(c)

    def mark(self,name):
        assert len(self.free)==36 and not any(self.v[840:])
        delta = self.ops-self.last
        self.sections[name] = dict(T=delta["CCX"],operations=dict(delta))
        self.last = self.ops.copy()

    def report(self):
        assert self.paid==self.n*self.ops["HMR"]
        assert sum(entry["T"] for entry in self.sections.values())==self.ops["CCX"]
        return dict(T=self.ops["CCX"],Q=self.peak,ops=dict(self.ops),sections=self.sections,
                    independent_HMR_lane_checks=self.paid,HMR_errors=0)

    def ladder(self,w,stop=None):
        """AND of all wires. List fresh outputs with their two controls."""
        a = w[0]
        hist = []
        for b in w[1:stop]:
            c = self.alloc()
            self.ccx(a,b,c)
            hist.append((c,a,b))
            a = c
        return hist

    def undo(self,hist):
        for c,a,b in reversed(hist):
            self.clean(c,(a,b))

    def eq(self,a,b=None):
        """Equality to another prefix or zero. Undo the CX/X changes after the AND erasure."""
        for bit,x in enumerate(a):
            if b is not None:
                self.cx(b[bit],x)
            self.x(x)
        chain = self.ladder(a)
        return a,b,chain

    def uneq(self,record):
        a,b,chain = record
        self.undo(chain)
        for bit,x in enumerate(a):
            self.x(x)
            if b is not None:
                self.cx(b[bit],x)

    def product(self,p,b,c):
        wires = p+b+c
        assert len(wires)==33 and len(set(wires))==33
        v = [self.v[i] for i in wires]
        for prep,(i,j,k) in GROUPS:
            for a,x in prep:
                v[x] ^= v[a]
            v[k] ^= v[i]&v[j]
        for a,x in END:
            v[x] ^= v[a]
        assert all(v[i]==self.v[wires[i]] for i in range(21))
        for i in range(21,33):
            self.v[wires[i]] = v[i]
        self.ops["CX"] += len(OPS)-36
        self.ops["CCX"] += 36
        self.ops["projected_products"] += 1

    def step(self,p,r,back,inject):
        # If back, remove the injection before ascending synthetic division.
        def add():
            for i,wire in enumerate(p):
                for b in subset(IX[Y[1<<i]]):
                    self.cx(wire,self.b[0][b])
        if back and inject:
            add()
        for j in (range(1,r+1) if back else range(r,0,-1)):
            self.product(p,self.b[j-1],self.b[j])
        if not back and inject:
            add()

    def site(self,layer,r,back,inject):
        if not r and not inject:
            return
        if layer==1:
            if not r:
                self.step(self.p[0],r,back,inject)
                return
            record = self.eq(self.p[r-1],self.p[r])
            flag = record[-1][-1][0]
            self.x(flag)
            p = self.p[r]
        else:
            # Three comparison targets are the two exterior prefixes and the left member.
            # The right member of the pair remains intact throughout the selector.
            i = 2*r
            p = self.p[i+1]
            left = self.eq(self.p[i-1],self.p[i]) if i else None
            pair = self.eq(self.p[i],p)
            right = self.eq(self.p[i+2],p)
            e = pair[-1][-1][0]
            j = right[-1][-1][0]
            flag = self.alloc()
            if left:
                h = left[-1][-1][0]
                self.x(h)
                self.ccx(h,e,flag)
                self.x(h)
            else:
                self.cx(e,flag)
            self.x(e)
            self.ccx(e,j,flag)
            self.x(e)
        masked = [self.alloc() for _ in range(9)]
        for x,y in zip(p,masked):
            self.ccx(flag,x,y)
        self.step(masked,r,back,inject)
        for x,y in zip(p,masked):
            self.clean(y,(flag,x))
        if layer==1:
            self.x(flag)
            self.uneq(record)
        else:
            # f = e + h e + j + e j. h is the constant zero at i=0.
            self.clean(flag,(e,),(j,),(e,j),*([(h,e)] if left else []))
            self.uneq(right)
            self.uneq(pair)
            if left:
                self.uneq(left)

    def walk(self,layer,back,inject):
        n = 35//layer
        for r in (reversed(range(n)) if back else range(n)):
            self.site(layer,r,back,inject)
        self.mark(("divide" if back else "multiply")+("_affine" if inject else "_linear"))

    def tag(self,layer):
        """E_i tests all zero suffix-locator coefficients before i. Checkpoint every eight slots."""
        dest = self.b[0][TAG]
        count = 36-layer
        for word in self.loc[:count]:
            for x in word[:3]:
                self.x(x)
        checkpoints = []
        prev = None
        for start in range(0,count,8):
            end = min(start+8,count)
            base = [] if prev is None else [prev]
            seq = base+sum([w[:3] for w in self.loc[start:end]],[])
            history = []
            for i in range(start,end):
                h = self.ladder(([] if prev is None else [prev])+self.loc[i][:3])
                history += h
                curr = h[-1][0]
                rec = self.eq(self.p[i+layer-1])
                z = rec[-1][-1][0]
                if prev is None:
                    self.x(curr)
                else:
                    self.cx(prev,curr)
                self.ccx(z,curr,dest)
                if prev is None:
                    self.x(curr)
                else:
                    self.cx(prev,curr)
                self.uneq(rec)
                prev = curr
            if end==count:
                self.undo(history)
            else:
                checkpoints.append((seq,history[-1][0]))
                self.undo(history[:-1])
        for seq,c in reversed(checkpoints):
            partial = self.ladder(seq,stop=-1)
            self.clean(c,(partial[-1][0],seq[-1]))
            self.undo(partial)
        for word in self.loc[:count]:
            for x in word[:3]:
                self.x(x)
        self.mark("tag_y0")

    def run(self,layer,inverse):
        if inverse:
            self.tag(layer)
        self.walk(layer,True,inverse)
        middle = self.v[:840]
        self.walk(layer,False,not inverse)
        if not inverse:
            self.tag(layer)
        return self.v[:840],middle,self.report()

def poly_eval(f,t):
    v = 0
    for a in reversed(f):
        v = mul(v,t)^a
    return v

def by_linear(f,x):
    return [a^mul(b,x) for a,b in zip([0]+f,f+[0])]

def make(labels,weights):
    """External test vector constructor only, field weights g, labels in tower coordinates."""
    assert labels==sorted(set(labels)) and all(labels) and all(weights)
    assert len(labels)==len(weights)<=35
    out = [0]*(35-len(labels))
    num = out.copy()
    for p,items in groupby(zip(labels,weights),key=lambda t:t[0]>>3):
        D,N = [1],[]
        for x,g in items:
            t = EL[x&7]
            N = [a^mul(g,b) for a,b in zip(by_linear(N,t),D)]
            D = by_linear(D,t)
        assert all(IX[d]<8 for d in D)
        out.extend((p<<3)^IX[d] for d in D[:-1])
        num.extend(IX[n] for n in N)
    return out+num

def moments(labels,weights):
    z = [0]*70
    for x,g in zip(labels,weights):
        for j in range(70):
            z[j] ^= g
            g = mul(g,EL[x])
    return z

def decode(row):
    """Independent word inverse using simple residues, only for checking restored h9."""
    offset = next((i for i in range(35) if row[i]),35)
    assert not any(row[35:35+offset])
    xs,gs = [],[]
    for p,locs in groupby(range(offset,35),key=lambda i:row[i]>>3):
        ids = list(locs)
        D = [EL[row[i]&7] for i in ids]+[1]
        N = [EL[row[i+35]] for i in ids]
        derivative = [v if j&1 else 0 for j,v in enumerate(D) if j]
        pre = len(xs)
        for v in range(8):
            if not poly_eval(D,EL[v]):
                x = (p<<3)+v
                g = mul(poly_eval(N,EL[v]),inv(poly_eval(derivative,EL[v])))
                assert x and g
                xs.append(x)
                gs.append(g)
        assert len(xs)-pre==len(ids)
    return xs,gs

def ground(labels,layer):
    roots = [Y[p] for p,ls in groupby(labels,key=lambda x:x>>3) if len(list(ls))>=layer]
    f = [1]
    for y in roots:
        f = by_linear(f,y)
    code = [IX[x] for x in f[-2::-1]]
    code += [0]*(35-len(code))
    if 0 in roots:
        code[0] ^= 1<<TAG
    # Decode the genuine unpadded monic relation from its code, even when d=0.
    flag = int(0 in roots)
    actual = [EL[w] for w in code]
    for bit in (0,1):
        if (actual[0]^(BASIS[TAG] if bit else 0)) in set(Y):
            assert bit==flag
            actual[0] ^= BASIS[TAG] if bit else 0
            break
    d = max([i+1 for i,c in enumerate(actual) if c]+[0])+flag
    assert d==len(roots) and [*reversed(actual[:d]),1]==f
    return code

def custom():
    vectors = []
    def add(labels,weights=None):
        labels = sorted(labels)
        if weights is None:
            weights = [1]*len(labels)
        row = make(labels,weights)
        assert decode(row)==(labels,weights)
        vectors.append((row,moments(labels,weights),labels))
    for k in range(36):
        add([8*(1+i)+(i%8) for i in range(k)])
    for m in range(1,128):
        add([1+j for j in range(7) if m&(1<<j)]+[8,9,10,16,24,25])
    for m in range(1,256):
        add([1,2,3]+[8+j for j in range(8) if m&(1<<j)]+[16,24])
    add([8*i+j for i in range(1,5) for j in range(8)]+[40,41,42],[1]*32+[1,2,3])
    add([8*i+j for i in range(1,8) for j in range(i)]+list(range(1,8)))
    add([8*i+j for i in range(1,18) for j in range(2)]+[511*8])
    add([1]+[8*i+j for i in range(1,18) for j in range(2)])
    add([1,2]+[8*i+j for i in range(1,17) for j in range(2)]+[511*8])
    add([1,2,3,4,5,6,7],[1,1,1,1,1,2,3])
    xs = [1,2,3]+[8*i+j for i in range(1,5) for j in range(8)]
    def lagrange(x):
        factor = 1
        for y in xs:
            if x!=y:
                factor = mul(factor,EL[x]^EL[y])
        return inv(factor)
    add(xs,[lagrange(x) for x in xs])
    assert vectors[-1][1][:35]==[0]*34+[1]
    return vectors

def coerce_inputs():
    ref = json.loads((R7/"receipts/pencil.json").read_text())["VERIFIED"]
    data = {}
    seen = {}
    for filename,key in (("moments","sha_input"),("direct9","sha_h9")):
        arr = np.load(R7/("tmp/"+filename+".npy"),allow_pickle=False,mmap_mode="r")
        assert arr.shape==(116993,70) and arr.dtype==np.uint16
        seen[key] = sha(arr)
        assert seen[key]==ref[key]
        data[filename] = arr
    return data["direct9"],data["moments"],seen

def exp_tables():
    exp = [1]
    for i in range(4094):
        exp.append(mul(2,exp[-1]))
    assert len(set(exp))==4095 and mul(2,exp[-1])==1
    log = np.full(4096,8190,np.int16)
    log[exp] = np.arange(4095)
    return np.array(exp+exp+[0]*8191,np.uint16),log
EXP,LOG = exp_tables()

def reference(data,layer):
    """Use end-of-run tests and unconstrained multiplication, independent of paired selectors."""
    p = data[:,:35]>>3
    assert np.all(p[:,1:]>=p[:,:-1])
    pad = np.argmax(data[:,:35]!=0,axis=1)
    pad[np.all(data[:,:35]==0,axis=1)] = 35
    z = (np.count_nonzero(p==0,axis=1)-pad)>=layer
    d = z.astype(np.int16)
    cnt = 35//layer
    coeff = np.zeros((len(data),cnt+1),np.uint16)
    coeff[:,0] = 1
    y = np.array(Y,dtype=np.uint16)
    for i in range(layer-1,35):
        valid = (p[:,i]>0) & (p[:,i]==p[:,i+1-layer])
        if i<34:
            valid &= (p[:,i]!=p[:,i+1])
        d += valid
        who = np.nonzero(valid)[0]
        if len(who):
            m = (i+1)//layer
            t = LOG[y[p[who,i]]]
            coeff[who,1:m+1] ^= EXP[LOG[coeff[who,:m]]+t[:,None]]
    out = np.zeros((len(data),35),np.uint16)
    out[:,:cnt] = np.argsort(EL).astype(np.uint16)[coeff[:,1:]]
    out[z,0] ^= 1<<TAG
    assert np.all(d<=cnt)
    return out,d,dict(tagged=int(z.sum()),degree_histogram=np.bincount(d,minlength=cnt+1).tolist())

def main():
    raw,s,hashes = coerce_inputs()
    extra = custom()
    n0 = len(raw)
    # Additional dirty cases use the same locator with deliberately unrelated numerators.
    dirty_rows = np.asarray([a for a,_,_ in extra],np.uint16)
    dirty_rows[:,35:] = np.arange(len(extra)*35,dtype=np.uint16).reshape((-1,35))*37 & 4095
    zero_rows = np.array(dirty_rows,copy=True)
    zero_rows[:,35:] = 0
    data = np.vstack([raw,np.asarray([a for a,_,_ in extra],np.uint16),dirty_rows,zero_rows])
    n = len(data)
    assert np.all(data<4096)
    real_s_rows = sorted(set(range(0,n0,1024)) | set(range(102400,102440)) | {n0-1})
    for i in real_s_rows:
        xs,gs = decode(raw[i].tolist())
        assert moments(xs,gs)==s[i].tolist()
    print("checked registered arrays and adversarial cases",n0,len(extra),flush=True)
    info = dict(scope="Two independent XOR oracles on the sorted h9 boundary plus their Newton substeps. No S-to-h9 circuit.",
                hashes=hashes,weighted=102400,directed=14593,extra_valid=len(extra),
                extra_zero_or_arbitrary_numerators=2*len(extra),total=n,
                raw_rows_checked_all_70_moments=len(real_s_rows),custom_checked_all_70_moments=len(extra),
                tag_bit_tower=TAG,tag_value_polynomial=BASIS[TAG],h=12,scale=SCALE,
                tensor_basis_pairs=108,product_CCX=36,product_CX=len(OPS)-36,
                product_trace_sha256=hashlib.sha256(json.dumps(OPS).encode()).hexdigest(),
                layers={})
    packed = pack(data)
    for layer in (1,2):
        expected,d,stats = reference(data[:n0],layer)
        ext_codes = np.array([ground(xs,layer) for _,_,xs in extra],np.uint16)
        enc = np.vstack((expected,ext_codes,ext_codes,ext_codes))
        goal = pack(data[:,35:]^enc)
        print("G",layer,"computed independent reference",flush=True)
        a,middle,fwd = Circuit(packed,n).run(layer,False)
        assert a[:420]==packed[:420] and a[420:]==goal
        b,mid2,rev = Circuit(a,n).run(layer,True)
        assert b==packed and middle==mid2
        # The two affine substeps must alone convert a Newton vector to/from the checked offset.
        assert middle[:420]==packed[:420]
        assert fwd["T"]==rev["T"] and max(fwd["Q"],rev["Q"])<=876
        k = 35//layer
        assert fwd["ops"]["projected_products"]==k*(k-1)
        assert rev["ops"]["projected_products"]==k*(k-1)
        restored = unpack(b,n)
        assert np.array_equal(restored,data)
        for i in real_s_rows:
            assert moments(*decode(restored[i].tolist()))==s[i].tolist()
        for i,(r,sm,x) in enumerate(extra,n0):
            assert moments(*decode(restored[i].tolist()))==sm
        info["layers"]["G"+str(layer)] = dict(
            **stats,raw_code_sha256=sha(expected),
            weighted_degrees=np.bincount(d[:102400],minlength=k+1).tolist(),
            output_sha256=sha(unpack(a,n)[:n0]),restored_h9_sha256=sha(restored[:n0]),
            forward=fwd,inverse=rev,middle_match=True,errors=0,restoration_errors=0)
        print("G",layer,fwd["T"],rev["T"],fwd["Q"],"checked all",n,flush=True)
        del restored,a,middle,b,mid2,enc,goal
    info["source_sha256"] = sha(Path(__file__).read_bytes())
    info["peak_RSS_bytes"] = psutil.Process().memory_info().peak_wset
    (HERE/"receipt.json").write_text(json.dumps({"VERIFIED":info},indent=2)+"\n",encoding="utf-8")

if __name__=="__main__":
    main()
