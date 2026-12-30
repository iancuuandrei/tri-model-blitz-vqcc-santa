# SPDX-License-Identifier: Apache-2.0
"""A bounded-space reversible ordered locator selector, over the Council 5 fixed field.
Run with python -I -B ..\guard.py check.py. No reference selector, DLL or external verifier.
"""
from pathlib import Path
from collections import deque, Counter
from functools import lru_cache
import sys, time, hashlib, json
import psutil
import numpy as np

HERE = Path(__file__).resolve().parent
R = HERE.parents[1]
sys.path.insert(0, str(R / 'pair_council_03/chair'))
from dual import inputs, sha
from check import pack, vmul, terms
from boolean import mul, bits, matrix_ops
OLD = json.loads((R/'pair_council_03/receipts/locator.json').read_text(encoding="utf-8"))["VERIFIED"]
Q = 876
LEVELS = tuple(range(35, 4, -2))

def live(r):
    i = 35-r
    return 840 if i < 6 else 855-3*i

# A continuous line of temporary ANDs. A move creates a pebble by CCX, or measures it
# with HMR and pays the product by CZ_IF while the two sources are still present.
@lru_cache(None)
def path(L, K):
    assert 1 <= K <= L
    if K == L:
        return tuple(range(L))
    q, prev = deque([0]), {0:None}
    while q:
        s = q.popleft()
        if s >> (L-1):
            p = []
            while s:
                p.append((s ^ prev[s]).bit_length()-1)
                s = prev[s]
            return tuple(reversed(p))
        allowed = (s << 1) | 1
        if s.bit_count() == K:
            allowed &= s
        while allowed:
            z = allowed & -allowed
            allowed ^= z
            t = s ^ z
            if t not in prev:
                prev[t] = s
                q.append(t)
    raise AssertionError((L,K))

# indices 0..L+1 are controls, index L+2 is the target of the last product.
# In scan mode, slots 0..11 hold complemented D(t), slots 12..L+2 the rank.
# In erase mode, slots 0..m-1 hold complemented non-pivot rank bits, then ~D_j.
@lru_cache(None)
def compile_line(m,K,erase):
    L = m+10
    p = path(L,K)
    free, at = list(range(L+3+K-1,L+2,-1)), {}
    ops, opened = [], set()
    for pos,i in enumerate(p + p[::-1]):
        left = at[i-1] if i else 0
        right = i+1
        if i not in at:
            at[i] = free.pop()
            ops.append(('T',left,right,at[i]))
            if i not in opened:
                if not erase and i == 10:
                    ops.append(('A',at[i],L+2,0))
                if erase and i == m-2:
                    ops.append(('X',at[i],0,L+2))
                opened.add(i)
        else:
            z = at.pop(i)
            ops.append(('H',left,right,z))
            free.append(z)
            if not erase and i >= 11 and i not in (p+p[::-1])[pos+1:]:
                # Last use ever of the original rank bit. The entering carry is live.
                ops.append(('X',left,0,right))
        if pos+1 == len(p):
            ops.append(('P' if erase else 'B',at[L-1],L+1,L+2))
            if not erase:
                ops.append(('X',at[L-1],0,L+1))
    assert not at and len(free)==K and len(opened)==L
    cnt = Counter(a[0] for a in ops)
    assert cnt['T']==cnt['H']==len(p) and cnt['X']==(1 if erase else m)
    assert cnt['P']==int(erase) and cnt['B']==cnt['A']==int(not erase)
    return tuple(ops)

def line(values,program,K):
    """Bit-plane execution. A and B store simulator-only CCX differences, never new qubits.
    A' is fused into one output bit by CX conjugation, B' toggles the top rank bit.
    """
    base = len(values)
    values += [0]*K
    a = b = 0
    for op,x,y,z in program:
        if op=='T':
            assert not values[z]
            values[z]=values[x]&values[y]
        elif op=='H':
            phase = values[z]
            values[z] = 0
            phase ^= values[x]&values[y]
            assert not phase, 'unpaid HMR'
        elif op=='X':
            values[z] ^= values[x]
        elif op=='A':
            a = values[x]&values[y]
        elif op=='B':
            b = values[x]&values[y]
            values[z] ^= b
        else:
            assert op=='P'
            values[z] ^= values[x]&values[y]
    assert not any(values[base:])
    return values[:base],a,b

def dims(r,sp):
    m=(r-2).bit_length()
    extra=24*int(sp)
    K=min(10+m,Q-live(r)-24-extra-m-1)
    assert K>0
    return m, K, live(r)+24+extra+m+1+K

def ledger(r,sp):
    m,K,peak=dims(r,sp)
    length=len(path(10+m,K))
    # One CCX for a and the carry into the top bit for b (one CCX).
    # At cleanup one CCX suffices beyond the line plus one CX.
    P = (4095+r)*length
    t = P+2*4095+r
    return dict(m=m,K=K,line_T=length,word_permutation_T=length+1,
                per_nonzero_label_T=length+2,AB_T=t,AB_HMR=P,
                T=(2*t+42 if sp else t),HMR=(2*P if sp else P),
                peak_Q=peak,layout="SP" if sp else "AB",
                pebble_path_0_based=list(path(m+10,K)))

# Physical linear evaluation. W_i vanishes on 0..(2^i-1), W_i(2^i)=1.
def fpow(x,n):
    z=1
    while n:
        if n&1:z=mul(z,x)
        x=mul(x,x); n>>=1
    return z

def poly_times(a,b):
    v=[0]*(len(a)+len(b)-1)
    for i,x in enumerate(a):
        if x:
            for j,y in enumerate(b):
                if y:v[i+j]^=mul(x,y)
    return v

def ev(f,t):
    v=0
    for c in f[::-1]:
        v=mul(v,t)^c
    return v

def basis():
    W=[[0,1]]
    for i in range(1,6):
        w=W[-1]
        z=poly_times(w,w)
        for j,c in enumerate(w):z[j]^=c
        a=ev(z,1<<i)
        assert a
        W.append([mul(c,fpow(a,4094)) for c in z])
    N=[[1]]
    for i in range(1,36):
        N.append(poly_times(N[i&(i-1)],W[(i&-i).bit_length()-1]))
    for i,w in enumerate(W):
        assert not any(x and j.bit_count()!=1 for j,x in enumerate(w))
        assert not any(ev(w,t) for t in range(1<<i)) and ev(w,1<<i)==1
    return W,N

W,N=basis()

@lru_cache(None)
def matrix(c):
    return tuple(tuple(i for i in range(12) if mul(c,1<<i)>>j&1) for j in range(12))

@lru_cache(None)
def mat_diag(c):
    return matrix_ops(lambda a:mul(c,a))

def xor_word(dst,src):
    return [x^y for x,y in zip(dst,src)]

def scaled_add(dst,src,c):
    if c==1:return xor_word(dst,src)
    if not c:return dst
    v=dst.copy()
    for j,row in enumerate(matrix(c)):
        z=v[j]
        for i in row:z^=src[i]
        v[j]=z
    return v

def convert(d,one):
    """Triangular Clifford basis change, including the implicit monic constant."""
    r=len(d)
    f=[w.copy() for w in d]+[[one]+[0]*11]
    for j in range(r,-1,-1):
        col=N[j]
        ops=mat_diag(fpow(col[j],4094))
        for i,k in ops:f[j][k]^=f[j][i]
        for i,c in enumerate(col[:-1]):
            if c:f[i]=scaled_add(f[i],f[j],c)

    assert f[-1]==[one if fpow(N[r][-1],4094) >> i & 1 else 0 for i in range(12)]
    return f

@lru_cache(None)
def gamma(i,prefix):
    return ev(W[i],prefix)

def probes(f):
    """Recursive order high then low, one reversible shear to change child, then restore.
    The simulator keeps references to old words as common subexpressions of linear gates.
    For low-child g the physical directions are +g*B_j, +B_j, +B_j, +g*B_j.
    """
    def walk(h,p,n):
        if h==0:
            if p:yield p,f[0]
            return
        i=h-1
        half=1<<i
        nB=n-half
        if nB<=0:
            yield from walk(i,p+half,n)
            yield from walk(i,p,n)
            return
        g=gamma(i,p)
        # +g*B, +B, descend high, +B, descend low, +g*B.
        old=f[:nB]
        low=[scaled_add(old[j],f[j+half],g) for j in range(nB)]
        f[:nB]=[xor_word(low[j],f[j+half]) for j in range(nB)]
        yield from walk(i,p+half,half)
        f[:nB]=low
        yield from walk(i,p,half)
        f[:nB]=old
    yield from walk(12,0,len(f))

def verify_linear():
    # Simulate every independent bit input (including 12 bits of the leading term).
    # This proves the Clifford compression and all constants at every smaller r as well.
    d=[[1<<(12*j+i) for i in range(12)] for j in range(36)]
    f=[w.copy() for w in d]
    for j in range(35,-1,-1):
        for i,k in mat_diag(fpow(N[j][-1],4094)): f[j][k]^=f[j][i]
        for i,c in enumerate(N[j][:-1]):
            if c:f[i]=scaled_add(f[i],f[j],c)
    frozen=[w.copy() for w in f]
    count=0
    for t,out in probes(f):
        assert t==4095-count
        z=1
        for j in range(36):
            m=linear_rows(z)
            assert all((out[i]>>(12*j))&4095==m[i] for i in range(12))
            z=mul(z,t)
        count+=1
    assert count==4095 and f==frozen
    return count*36*12

@lru_cache(None)
def linear_rows(c):
    # Independent multiply by a fixed scalar, in the polynomial basis.
    return [sum((mul(c,1<<j)>>i&1)<<j for j in range(12)) for i in range(12)]


def wipe(c,d,r,m,K,one):
    # Value at entry is start+k. A translation takes start to 0.
    start=(1<<m)-(r-1)
    for i in bits(start): c[i]^=one
    program=compile_line(m,K,True)
    for j in range(1,r+1):
        v=(start+j)^start
        u,*rest=bits(v)
        for i in rest:c[i]^=c[u]
        x=[one^b for i,b in enumerate(c) if i!=u]
        x.extend(one^b for b in d[r-j])
        x.append(c[u])
        vals,_,_=line(x,program,K)
        assert vals[:-1]==x[:m+12]
        c[u]=vals[-1]
        for i in rest:c[i]^=c[u]
    assert not any(c), 'rank did not clear'

def scan(d,one,m,K):
    """The input is D only. Return two target deltas, no data-dependent control flow."""
    r=len(d)
    f=convert(d,one)
    start=(1<<m)-(r-1)
    c=[one if start>>i&1 else 0 for i in range(m+1)]
    program=compile_line(m,K,False)
    u,v=[0]*12,[0]*12
    prev=4096
    for t,w in probes(f):
        assert prev==t+1
        prev=t
        x=[one^b for b in w]
        y,a,b=line(x+c,program,K)
        assert x==y[:12]
        c=y[12:]
        for j in bits(t):
            u[j]^=a
            v[j]^=b
    assert prev==1
    # The monic word in a changed basis is a compile-time constant; reverse the shear.
    g=f.copy()
    for j in range(r+1):
        col=N[j]
        for i,z in enumerate(col[:-1]):
            if z:g[i]=scaled_add(g[i],g[j],z)
        g[j]=g[j].copy()
        for i,k in reversed(mat_diag(fpow(col[j],4094))):g[j][k]^=g[j][i]
    assert g[:-1]==d and g[-1]==[one]+[0]*11
    wipe(c,g[:-1],r,m,K,one)
    return u,v

def product(a,b):
    # Two distinct work words. Conjugate each CCX with CX to obtain the prescribed forms.
    w=[0]*12
    for mask,dest in terms:
        x=y=0
        for j in bits(mask):
            x ^= a[j]
            y ^= b[j]
        xy=x&y
        for j in bits(dest):w[j]^=xy
    return w

def op_pair(t,d,one,sp=False):
    """Drop-in XOR with arbitrary targets. SP uses two AB scans and one product.
    The second identical scan has exactly the same controls and independent HMR signs.
    Reuse the identical subexpression in the simulator, count both invocations.
    """
    r=len(d)
    m,K,_=dims(r,sp)
    a,b=scan(d,one,m,K)
    if sp:
        u,v=xor_word(a,b),product(a,b)
        assert not any(xor_word(a,a)+xor_word(b,b))
    else:u,v=a,b
    return [xor_word(t[0],u),xor_word(t[1],v)]

def exhaustive():
    tests=[]
    for r in LEVELS:
        sp=(r<9)
        m,K,_=dims(r,sp)
        # All predicate words and rank states. Carry/tag output cannot alias any control.
        n=1<<(m+13)
        one=(1<<n)-1
        z=[one//((1<<(1<<i))+1) for i in range(m+13)]
        before=z[12:]
        vals,a,b=line(z.copy(),compile_line(m,K,False),K)
        h=one//((1<<4096)-1)
        assert vals[:12]==z[:12] and a==h&before[-1]
        carry=h
        for i,w in enumerate(before):
            assert vals[12+i]==w^carry
            if i==m:assert b==carry
            carry&=w
        after,_,_=line(z.copy(),compile_line(m,K,True),K)
        expected=one
        for w in z[:m]:expected&=w
        hit=one
        for w in z[m:-1]:hit&=w
        assert after[:-1]==z[:-1] and after[-1]==z[-1]^(expected&(one^hit))
        tests.append(dict(r=r,rank_predicate_pairs=n,line_T=len(path(m+10,K))))
    return tests

def from_roots(x):
    """Fixture construction, no access from the selector."""
    n,r=x.shape
    d=np.zeros((n,r+1),dtype=np.uint16)
    d[:,0]=1
    for i,v in enumerate(x.T):
        old=d[:,:i+1].copy()
        d[:,1:i+2]=old
        d[:,0]=0
        d[:,:i+1]^=vmul(old,v[:,None])
    assert (d[:,r]==1).all()
    return d[:,:r].copy()



def bits012(n):return [(n>>i)&1 for i in range(12)]

if __name__=="__main__":
    from run_checks import run
    run(sys.modules[__name__])
