"""Round 2 files are separate from the Round 1 receipts."""
from common import *
from collections import Counter,defaultdict
from fractions import Fraction
from itertools import combinations, product
LANE=S/'invsqrt_neon_q36_end_main_sub59k'
LS=LANE/'src_v2'
LO=LANE/'output'
WAVE=S/'invsqrt_astra_wave11_62837_sub58k'/'src'
PEER=HERE.parent
ZERO=S/'invsqrt_fable52_reinvent_zerodiv'
def report(name,d,refs=()):
    dump('r2_'+name,d,[HERE/'r2_env.py',*refs])
def words(x,j=22):
    return [int.from_bytes(np.packbits((x>>a)&1,bitorder='little'),'little') for a in range(j)]
def bits_to_w(out,size):
    acc=np.zeros(size,dtype=I)
    for v in reversed(out):
        acc<<=1
        acc+=np.unpackbits(np.frombuffer(v.to_bytes((size+7)//8,'little'),np.uint8),bitorder='little')[:size]
    return acc
def wire(a):return int(a[1:])
def parse(line):
    t=line.split()
    c=wire(t[-1]) if 'if' in t else None
    ids=tuple(wire(q) for q in t if q.startswith('q'))
    if t[0]=='HMR':ids+= (wire(t[2]),)
    if t[0]=='BIT_STORE0':ids+=(wire(t[1]),)
    if t[0]=='Z_POW':
        z=Fraction(t[2])*(1<<63)
        assert z.denominator==1
        ids+=(int(z)&MASK,)
    return t[0],ids,c
def opdata(g,d,q,m):
    if g=='X':q[d[0]]^=m
    elif g=='CX':q[d[1]]^=q[d[0]]
    elif g=='CCX':q[d[2]]^=q[d[0]]&q[d[1]]
    elif g=='SWAP':a,b=d;q[a],q[b]=q[b],q[a]
    elif g=='CSWAP':
        a,b,c=d; t=(q[b]^q[c])&q[a];q[b]^=t;q[c]^=t
    else:raise ValueError((g,d))
def ph(g,d,q,m):
    if g=='NEG':return m
    if g=='Z':return q[d[0]]
    if g=='CZ':return q[d[0]]&q[d[1]]
    if g=='CCZ':return q[d[0]]&q[d[1]]&q[d[2]]
    raise ValueError(g)
def rankput(B,x,r=0):
    while x:
        h=x&-x
        if h not in B:B[h]=(x,r);return None
        a,b=B[h];x^=a;r^=b
    return r
def deps(where):
    return [where/p for p in ['vendor/root.py','vendor/norm_root.py','core.py','vendor/invsqrt_fc_arith.py','vendor/invsqrt_fc_kit.py','vendor/invsqrt_fc_narrow.py','front.py','folded.py','bm.py','endpoint.py','router.py','scale.py','angles.py','vendor/imodel.py']]
