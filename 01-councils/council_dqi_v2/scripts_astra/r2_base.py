"""Round 2 inputs. Same single-core resource guard as blind Round 1."""
from common import *
import math, io, re, csv, gzip, collections, itertools
from functools import reduce
from operator import xor
from random import Random
from wiremodel import GF2Field
import common
R1=OUT
W=BASE/'round2'
W.mkdir(exist_ok=True)
common.OUT=W
ROOM=BASE.parent
S51=SRC.parent/'dqi_neon_xhigh_reinvent_sub300b'
S53=SRC.parent/'dqi_astra_compiler_rearchitect_sub300b'
P49=ROOM.parent/'council_dqi/scripts_astra/candidate49.diff'
F12=GF2Field(12)
F6=GF2Field(6)
F3=GF2Field(3)
F4=GF2Field(4)
M=F12.mul
def parity(x):return x.bit_count()&1
def digest_files(fs):return {p.name:sha(p) for p in fs}
def readjson(p):return json.loads(p.read_text(encoding='utf8'))
def savecsv(n,rows):
    with (W/n).open('w',newline='',encoding='utf8') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys());writer.writeheader()
        writer.writerows(rows)
def readcsv(p):
    with p.open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))
def readzip(n):
    with archive(ZIP) as z:
        if n.startswith('!'):
            with zipfile.ZipFile(io.BytesIO(z.read('vendor/dqi_source.zip'))) as v:
                return v.read(next(k for k in v.namelist() if k.endswith('/'+n[1:]))).decode('utf-8-sig').replace('\r','')
        return z.read(n if n in z.namelist() else next(k for k in z.namelist() if k.endswith('/'+n))).decode('utf-8-sig').replace('\r','')
def rows(xs):
    p={}
    for x in xs:
        while x:
            k=x.bit_length()
            if k not in p:p[k]=x;break
            x^=p[k]
    return [p[k] for k in sorted(p,reverse=True)]
def rank(xs):return len(rows(xs))
def mod(x,base):
    for y in base:
        if x^y<x:x^=y
    return x
def span(G):
    v=[0]
    for g in G:v+=[x^g for x in v]
    return v
def word(X,m):return reduce(xor,(x for i,x in enumerate(X) if m>>i&1),0)
def tt(f,n):return sum(int(f(i))<<i for i in range(1<<n))
def coords(f,n,k):return [tt(lambda x:(f(x)>>i)&1,n) for i in range(k)]
def variables(n):return coords(lambda x:x,n,n)
def anf(v,n):
    m=1
    while m<1<<n:
        a=sum(1<<x for x in range(1<<n) if x&m==0)
        v^=(v&a)<<m;m*=2
    return v
def fieldinv(f,x):return f.invert(x) if x else 0
def mul24(x,y):
    a=x&4095;b=x>>12;c=y&4095;d=y>>12
    return (M(a,c)^M(2048,M(b,d)))|((M(a,d)^M(b,c)^M(b,d))<<12)
def bar(x):return x^(x>>12)
def inv24(x):return mul24(bar(x),fieldinv(F12,mul24(x,bar(x))))
N=102400
R=math.log(2)/-math.log(.5+2*math.sqrt(-math.expm1(-128*math.log(2)/N)))
def score(q,t):return R*q*q*t/1e9
