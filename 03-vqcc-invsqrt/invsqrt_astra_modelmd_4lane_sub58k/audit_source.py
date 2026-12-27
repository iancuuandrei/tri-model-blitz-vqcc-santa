# SPDX-License-Identifier: Apache-2.0
"""Independent arithmetic and affine-lifetime checks on a freshly extracted generator."""
import hashlib,sys,json,collections
from pathlib import Path
import numpy as np
from fractions import Fraction
base=Path(__file__).parent.resolve()
root=base/'verified'
sys.path.insert(0,str(root))
import angles,oracle,residue,verify_logic
from core import Tape,K
from head import init
from router import observable
from numeric import reference
N=3133452
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
result={}
# Exhaust all high-bit input triples and divisor encodings of the folded head.
c=Tape(36);c.alloc(9)
v=list(range(7));r=list(range(7,31))
init(c,v,r)
s=K.Sim(1024,36)
i=np.arange(1024,dtype=np.int64)
s.set_word(v,i//8);s.set_word(r[17:20],i%8)
start=s.q.copy()
s.run(c.ops)
want=(((i+4)%8-4)-3*(1+2*(i//8)))%128
assert np.array_equal(s.get_word(r[17:]),want)
s.run(c.rev(c.ops))
assert np.array_equal(start,s.q) and not s.sign.any()
result.update(head_truth_rows=1024,head_errors=0)
# Replay the shared carry function with direct evaluation of its arithmetic inputs.
seen=np.zeros(524288,bool);st=np.zeros(128,np.uint8)
classes=[];mx=0
for i in range(1,N+1,65536):
    x=np.arange(i,min(i+65536,N+1),dtype=np.int64)
    k,q,p,u,y,r=oracle.words(x,'root')
    seen[p+262144]=1
    C=(u>>8)-(p>>7)
    a=(((u^(u>>24))>>14)|((u>>7&1)<<5)|((C&1)<<6))
    np.bitwise_or.at(st,a,1<<((C>>1)&1))
    top=(u>>8)^(u>>24)
    assert np.array_equal(a&31,top>>6)
    if i==1:
        obs=observable(y[:15],k[:15])
        target,tol=reference(x[:15])
        adjust=np.array(angles.fit()['delta'],dtype=np.int64)
        residual=((obs.astype(np.uint64)<<28)-target).view(np.int64)+((obs[:,None]>>np.arange(33))&1)@adjust
        for j in range(15):
            classes.append(dict(x=j+1,shift=int(k[j]),phase_word=int(obs[j]),slack=int(tol[j]-abs(residual[j]))))
    if np.any(k<=8):
        mask=(k<=8)
        eu=(y<<k)
        for j in range(8):
            eu|=(((y>>((j&~3)+((j-k)&3)))&1)&(k>j)).astype(np.int64)<<j
        obs=observable(y,k)
        assert np.all(eu[mask]==obs[mask])
assert not np.any(st==3)
idx=np.flatnonzero(st)
xs=[idx>>j&1 for j in range(7)]
def apply(fn,signals):return verify_logic.run(fn,dict(zip(fn['inputs'],signals)))
z=apply(residue.common,xs)
A,B=apply(residue.forms,xs+z)
assert np.all((A^(B&xs[5]))==(st[idx]-1))
result.update(inputs=N,quotients=int(seen.sum()),reachable_carry_keys=int(len(idx)),carry_errors=0,
              exceptional_x=classes)
# Check transcript widths and charge each active block exactly.
lines=(root/'output/invsqrt.kmx').read_text().splitlines()
hist=collections.Counter()
stack=[];conds={};arbs=[];t=0
for line in lines[23:]:
    f=line.split();op=f[0];b=f[-1] if 'if' in f else None
    if op=='PUSH_CONDITION':stack.append(b)
    if op=='POP_CONDITION':stack.pop()
    if op=='HMR':
        assert not stack and b is None and f[-1] not in conds
        conds[f[-1]]=frozenset()
    if op=='BIT_STORE0':
        assert not stack and f[1]!=b and not conds[b]
        conds[f[1]]|={b}
    if op in ('CCX','CCZ','CSWAP'):
        assert not stack
        hist[0 if b is None else 1+len(conds[b])]+=1
    if op=='Z_POW':
        assert not stack and b is None
        a=Fraction(f[2])*4
        if a.denominator>1:arbs.append(f[1])
        elif a.numerator%2:t+=1
expected=sum(Fraction(v,2**k) for k,v in hist.items())
assert not stack and expected==1521 and t==4 and len(arbs)==33
result.update(dynamic_toffolis=str(expected),static_toffolis=sum(hist.values()),conditional_by_exponent=dict(hist),
    free_hmr_variables=len(conds),direct_t=t,rotations=len(arbs),phase_wires=sorted(set(arbs)),
    kmb_sha256=sha(root/'output/invsqrt.kmb'),source_sha256=sha(base/'source.zip'))
(base/'independent.json').write_text(json.dumps(result,indent=2)+'\n')
print({k:v for k,v in result.items() if k!='exceptional_x'},flush=True)
