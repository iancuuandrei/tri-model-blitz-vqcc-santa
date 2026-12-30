# SPDX-License-Identifier: Apache-2.0
"""Isolated binary-field arithmetic for the #76 bounded-distance RS decoder."""
import ast, csv, hashlib, io, json, os, sys, zipfile
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[1]
SRC = LAB/"source76"
BASE = LAB.parent/"dqi_astra76_grandfusion_q889"
PRIOR = LAB/"s3_chien_s2_council_01"
assert HERE == Path.cwd() and sys.flags.isolated and sys.dont_write_bytecode
assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
assert all(os.environ[k+"_NUM_THREADS"] == "1" for k in ("OPENBLAS","MKL","NUMEXPR","OMP"))

def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def sha(data):
    return hashlib.sha256(data).hexdigest()

def bits(x):
    while x:
        yield (x & -x).bit_length()-1
        x &= x-1

def rank(rows):
    basis = {}
    for z in rows:
        v = int(z)
        while v:
            i = v.bit_length()
            if i not in basis:
                basis[i] = v
                break
            v ^= basis[i]
    return len(basis)

def rawmul(x, y, mod=0x1053):
    out = 0
    bit = 1 << (mod.bit_length()-1)
    while y:
        if y & 1:
            out ^= x
        x <<= 1
        if x & bit:
            x ^= mod
        y >>= 1
    return out

def tables():
    exp = np.zeros(16385, dtype=np.int32)
    log = np.full(4096, 8192, dtype=np.int32)
    a = 1
    for i in range(4095):
        assert log[a] == 8192
        exp[i] = exp[i+4095] = a
        log[a] = i
        a = rawmul(a,2)
    assert a == 1
    inv = np.zeros(4096, dtype=np.int32)
    inv[1:] = exp[4095-log[1:]]
    return exp,log,inv

EXP,LOG,I = tables()
X = np.arange(4096,dtype=np.int32)

def mul(x,y):
    return EXP[LOG[x]+LOG[y]]

def sq(x):
    return mul(x,x)

def power(x,n):
    t = 1
    while n:
        if n&1:
            t = mul(t,x)
        n >>= 1
        x = sq(x)
    return t

def trace(x):
    y = x
    for _ in range(11):
        y = sq(y)^x
    return y

CONJ = power(X,64)
NC = mul(CONJ,X)
TR = trace(X)
assert set(TR.tolist()) == {0,1} and np.array_equal(CONJ[NC], NC)
RIPPLE = tuple(range(31,14,-2))

def norm(d,k):
    return mul(d[0],d[0]^d[1]) ^ mul(k,sq(d[1]))

def prod(x,y,k):
    a=mul(x[0],y[0])
    return np.array([a^mul(k,mul(x[1],y[1])), a^mul(x[0]^x[1],y[0]^y[1])])

def divmod2(x,k):
    buf=x.copy()
    for i in range(len(buf)-1,1,-1):
        buf[i-1]^=buf[i]
        buf[i-2]^=mul(buf[i],k)
    return buf[:2],buf[2:]

def append_product(y,p):
    z=np.zeros((len(y)+1,*y.shape[1:]),dtype=np.int32)
    z[:-1]^=mul(y,p[0])
    z[1:]^=mul(y,p[1])
    return z

def eval_at(p,b):
    v=p[-1]
    for w in p[-2::-1]:
        v=mul(v,b)^w
    return v

def read_anchor():
    # Text members only, no archive extraction or execution.
    with zipfile.ZipFile(SRC/"vendor/dqi_source.zip") as a:
        key,=[k for k in a.namelist() if k.endswith("/fused_crt_synthesis.py")]
        assert a.getinfo(key).file_size<10000
        src=a.read(key)
        assert b"for beta, target in enumerate(N)" in src
        assert src.count(b"accumulate_product(builder, D[0], P[0], target)")==2
        assert b"Arithmetic.emit_closing(builder, flat(D[:2]), flat(P)" in src
    npcl=(SRC/"stack/code/npclose.py").read_bytes()
    ce=(SRC/"stack/code/confluent_ext.py").read_bytes()
    assert b"RIPPLE_SLOTS = tuple(range(31, 14, -2))" in ce
    assert b"for i in range(32, -1, -1)" in ce and b"Pw, i, guarded=False" in ce
    assert b"old_product_mask" in npcl and b"phase_inverse_six(builder, c, child_mask)" in npcl
    with zipfile.ZipFile(BASE/"evidence.zip") as e:
        def entry(n):
            key="isolated/"+n
            assert key.endswith((".json",".csv")) and e.getinfo(key).file_size < 800000
            return e.read(key)
        slots=list(csv.DictReader(io.StringIO(entry("receipts/accounting/synthesis_slots.csv").decode())))
        st=json.loads(entry("stack/full.resources.json"))
        ledger=json.loads(entry("stack/calls.json"))
        order=json.loads(entry("stack/placement.json"))["order"]
        gt=json.loads(entry("stack/google_terms.json"))
    assert order == load(PRIOR/"receipts/fixtures.json")["VERIFIED"]["order"]
    assert order == load(BASE/"RESULTS.json")["extract_order"]
    assert gt == load(SRC/"tower_terms.json")["terms"]
    assert all(l==r for l,r,w in gt) and len(gt)==42 and len(slots)==33
    stats={}
    for name,total in (("synthesis",27720),("synthesis_return",36102)):
        s,=[z for z in st["stages"] if z["stage"]==name]
        assert [s[key] for key in ("entry","peak","exit","static_T")]==[865,889,865,total]
        assert sum(t["static_T"] for t in ledger if t["stage"]==name)==total
        stats[name]={k:s[k] for k in ("entry","peak","exit","static_T","conditional_T")}
    a=sum(t["static_T"] for t in ledger if t["stage"]=="synthesis_return" and "npclose.py" in t["path"])
    assert a == 33*338
    rows=[]
    for i,s in enumerate(slots):
        r=34-i
        t=2*order[(i+1)//2]
        k=2048^t^rawmul(t,t)
        assert [int(s[j]) for j in ("return_slot","r","quadratic_node","forward","point_products","return_total")] == [i,r,t//2,42*(r+2),42*r,42*r+338]
        assert (s["head_mask_delayed"]=="True") == (i in RIPPLE)
        assert not np.any((sq(X)^X^k)==0)
        rows.append((i,r,t,k))
    stats.update(order=order,source_sha256={"fused_crt_synthesis.py":sha(src),"npclose.py":sha(npcl),
      "confluent_ext.py":sha(ce),**{f:sha((SRC/f).read_bytes()) for f in
        ["tower_terms.json","inverse17.py","retire_child.py","polarized_gf16_kernels.py","pair67.py","return_pass.py","coefficient_replay.py"]}},
      point_forward=sum(r+2 for _,r,_,_ in rows),point_return=sum(r for _,r,_,_ in rows),
      closing_calls=33,closing_static_T=a,other_nested_T=36102-a,
      head_deferred=list(RIPPLE))
    return rows,stats

def grid(r,k):
    # H vanishes on the r scalar evaluation points. alpha^2=alpha+k.
    H=np.array([1],dtype=np.int32)
    for b in range(r):
        H=append_product(H,(b,1))
    w=divmod2(H,k)[0]
    M=int(norm(w,k))
    b=np.arange(r,dtype=np.int32)
    V=(b[:,None]^b[None,:])^np.eye(r,dtype=np.int32)
    deriv=np.ones(r,dtype=np.int32)
    for row in V:
        deriv=mul(deriv,row)
    den=I[mul(deriv,sq(b)^b^k)]
    assert M and den.all()
    return H,w,M,den
