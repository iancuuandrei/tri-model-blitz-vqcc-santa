"""Read-only local accounting for Kickmix v2 InvSqrt oracles.
Run with python -B inspect_inv.py in this directory, after the two vqk rechecks.
Operation offsets are zero-based, excluding the 23 register declarations.
"""
import collections, struct, hashlib, json, math
from pathlib import Path
from fractions import Fraction
from functools import lru_cache
from typing import NamedTuple
root = Path(r'D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_ultra_research_sub55k')
key = root / 'work/key13/output'
comp = Path(__file__).parent / 'public/compare'
files = {'key13':key/'invsqrt.kmb', '2f35':comp/'2f3501ecf914.kmb'}
class Op(NamedTuple):
    i:int
    gate:str
    q:tuple
    p:Fraction
    dest:object
    cond:object
    depth:int
    @property
    def product(self):return len(self.q)==3

def decode(buf):
    raw=memoryview(buf)
    _,version,width,ncb,nreg,nops,*_=struct.unpack_from('<16s4I9Q',raw)
    assert (version,nreg)==(2,1) and width in (36,37)
    cols={}; pos=104
    for k in range(12):
        j,n=struct.unpack_from('<QQ',raw,pos)
        assert j==k
        pos+=16
        seg=raw[pos:pos+n]
        if j==1: codes=list(seg)
        if 2<=j<=9:cols[j]=iter(seg.cast('I'))
        if j==10: angles=iter([int.from_bytes(seg[o:o+16],'little') for o in range(0,n,16)])
        pos+=n
    assert pos==len(buf) and len(codes)==nops
    # A conditional measurement creates a new independent variable on the active path.
    # Represent a bit by its decision diagram, without assuming independent guards.
    nodes=[(-1,0,0),(-1,1,1)]
    @lru_cache(None)
    def split(t,off,on):
        if off==on:return off
        nodes.append((t,off,on))
        return len(nodes)-1
    @lru_cache(None)
    def select(mask,one,zero):
        if mask<2:return one if mask else zero
        if one==zero:return one
        if (one,zero)==(1,0):return mask
        v=(mask,one,zero)
        t=max(nodes[x][0] for x in v)
        def branch(z):return select(*(nodes[x][z] if nodes[x][0]==t else x for x in v))
        return split(t,branch(1),branch(2))
    @lru_cache(None)
    def mass(x):
        if x<2:return Fraction(x)
        _,a,b=nodes[x]
        return (mass(a)+mass(b))/2
    bits=[0]*ncb; stack=[1]
    ids={0:'NEG',1:'POP',16:'Z',17:'X',19:'ROT',32:'CZ',33:'CX',34:'SWAP',
         48:'CCZ',49:'CCX',50:'CSWAP',64:'STORE0',65:'STORE1',66:'INV',80:'HMR'}
    for i,code in enumerate(codes):
        op=code&127
        n=(op>>4)&3
        q=tuple(next(cols[[0,7,5,2][n]+j]) for j in range(n))
        w=next(cols[8]) if code&64 else None
        b=next(cols[9]) if code&128 else None
        g=ids[op]
        mask=stack[-1] if b is None else select(stack[-1],bits[b],0)
        if op==1:
            if b is None:stack.pop()
            else:stack.append(mask);g='PUSH'
        if w is not None:
            prev=bits[w]
            if op==80:new=split(i,0,1)
            elif op==66:new=select(prev,0,1)
            else:new=op-64;assert new in (0,1)
            bits[w]=select(mask,new,prev)
        if op==19:
            a=next(angles)
            exponent=0 if not a else 129-(a & -a).bit_length()
            if exponent<=2:g='Cliff'
            elif exponent==3:g='T'
        yield Op(i,g,q,mass(mask),w,b,len(stack)-1)
    assert len(stack)==1
    assert all(next(it,None)==None for it in list(cols.values())+[angles])

def load(name):
    data=files[name].read_bytes()
    receipt=json.loads((comp/('recheck_'+name+'.json')).read_bytes())
    assert hashlib.sha256(data).hexdigest()==receipt['circuit_sha256']
    return list(decode(data))

def cost(ops):
    return sum((t.p for t in ops if t.product),Fraction())
def stats(ops):
    g=[x for x in ops if x.product]
    return dict(static=len(g),certain=sum(x.p==1 for x in g),expected=float(cost(g)),
            measurements=sum(t.gate=='HMR' for t in ops),
            direct_t=float(sum(t.p for t in ops if t.gate=='T')),
            fine=float(sum(t.p for t in ops if t.gate=='ROT')),
            guarded=sum(x.depth>0 or x.cond!=None for x in g),
            by_type={kind:float(sum(x.p for x in g if x.gate==kind)) for kind in ['CCX','CSWAP','CCZ']})

def summarize(name):
    r=json.loads((comp/('recheck_'+name+'.json')).read_bytes())
    ops=load(name)
    st=stats(ops); m=r['min_margin_units']; fine=st['fine']
    assert st['static']==r['max_toffoli_count'] and fine==r['rotation_count']
    assert len(ops)==r['num_ops']
    eps=math.pi*m/2**64/fine
    rot=fine*(0.56*math.log2(1/eps)+5.3)/4
    st['charge']=rot+st['direct_t']/4
    st['score']=r['num_qubits']*(st['expected']+st['charge'])
    st['sha256']=r['circuit_sha256']
    st['probabilities']={str(p):c for p,c in sorted(collections.Counter(x.p for x in ops if x.product).items())}
    return st
if __name__=='__main__':
    for name in files:print(name,json.dumps(summarize(name),indent=2))
