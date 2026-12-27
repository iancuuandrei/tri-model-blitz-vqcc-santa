# SPDX-License-Identifier: Apache-2.0
"""Reflection B circuit. No reference-circuit gates are imported."""
from rev import Circuit,bitvec,Emit,idx
from pathlib import Path
import math,json,sys
def norm(c):
    c.mark='normalize'
    K=c.take(4)
    if c.smart:
        # k >= 8 implies k < 12. The 4-bit flag for 4 <= k < 8
        # is the shared 'at least 4' prefix XOR the at-least-8 flag.
        c.multi_and([q^1 for q in c.x[14:]],K[2])
        c.multi_and([K[2]]+[q^1 for q in c.x[6:14]],K[3])
        c.xor(K[3],K[2])
    for j in (3,2,1,0):
        s=2<<j
        if j<2 or not c.smart:c.multi_and([q^1 for q in c.x[22-s:]],K[j])
        for z in reversed(range(s,22)):c.swap(K[j],c.x[z],c.x[z-s])
    return K
def subshift(c,R,op,off,det):
    """Rounded, signed fixed-point shift. Positions below the working LSB are discarded."""
    low=max(0,off)
    def val(i):return op[i-off] if 0<=i-off<len(op) else 0
    if low<len(R):c.add([val(i) for i in range(low,len(R))],R[low:],val(low-1),det)
def root(c,R,f,h):
    c.mark='root'
    assert len(R)==22+f
    digits=[1]
    for j in range(h):
        s=R.pop()
        b=s^1
        if j<h-1:
            # Leading 1, all previous digits, b, 1-b, 1 in descending order.
            subshift(c,R,[1,s,b]+digits,2*(8-j)+f,b)
        c.xor(1,s)
        digits.insert(0,s)
    return digits
def bm(c,q,D,a,h,g,l,lo=None):
    c.mark='divide'
    if lo is not None:assert len(lo)==g
    R=(lo if lo is not None else c.take(g))+q[:-1]+c.take(1)
    if g and lo is None:c.xor(1,R[g-1])
    c.xor(1,R[-1])
    H=h+g
    sh=H+a-22
    subshift(c,R,D,sh+1,1)
    subshift(c,R,D,sh,1)
    Y=[]
    for j in range(l):
        s=R.pop()
        c.xor(1,s)
        Y.insert(0,s)
        if j+1<l:subshift(c,R,D,sh-j-1,s)
    Y+=c.take(1)
    c.xor(1,Y[-1])
    return Y
def local(c,begin):
    """Close nested temporary layers now, reusing the scratch bank after the block."""
    todo=c.layers[begin:]
    del c.layers[begin:]
    r=c.layer()[0]
    for label,a,b in todo:r.ops.extend(a.ops)
    for label,a,b in reversed(todo):r.ops.extend(b.ops)
def route(c,Y,K,offset=0,reference=False):
    c.mark='shift'
    n=len(Y)
    for j,p in enumerate(K):
        step=1<<j
        if reference:
            # Independent permutation factorization. Two controlled reversals.
            for block in (Y,list(Y[:step]),list(Y[step:])):
                for u in range(len(block)//2):c.swap(p,block[u],block[-1-u])
            continue
        for start in range(math.gcd(step,n)):
            for u in range(1,n//math.gcd(step,n)):
                c.swap(p,Y[start],Y[(start+u*step)%n])
    c.mark='emit'
    for i,wire in enumerate(Y):
        if i>=10:
            c.angles([0]*(offset+i)+[wire])
            continue
        mark=len(c.layers)
        used=[]
        gt=K[0] if not i&1 else 0
        for j in range(1,4):
            if not gt:
                if not (i>>j)&1:gt=K[j]
                continue
            t=c.take(1)[0];used.append(t)
            inv=1-((i>>j)&1)
            c.tmp_and(gt^inv,K[j]^inv,t)
            gt=t^inv
        top=c.take(1)[0];used.append(top)
        # One controlled product, then split a single bit between its two destinations.
        c.tmp_and(gt,wire,top)
        c.xor(top,wire)
        c.angles([0]*(offset+i)+[wire]+[0]*(n-1)+[top])
        local(c,mark)
        c.drop(used)
def reflect(Q=53,a=9,f=7,h=26,g=2,l=25,mode=3,fold=False,smart=False,reference=False):
    assert a==9 and mode in (0,3,5)
    c=Circuit(Q,smart=smart)
    K=norm(c)
    c.mark='reflect'
    D=[1]+c.take(21-a)
    for s,t in zip(c.x[a+1:],D[1:]):c.xor(s,t)
    for t in c.x[:a+1]:c.xor(1,t)
    # Centre at 1536 and add the unit missing from one's reflection.
    frac=c.take(f)
    if mode:
        # The predicates are evaluated on original low bits. The increment above
        # can carry through them, so use a separately scheduled correction layer.
        big=D[-1]^1
        t=c.x[a]^c.x[a-1]^1
        u=c.x[a]^c.x[a-2]^1
        c.xor(big,frac[f-5])
        c.tmp_and(big,t,frac[f-4])
        if mode==3:c.tmp_and(frac[f-4],u,frac[f-3])
        else:
            c.tmp_and(frac[f-4],u,frac[f-3])
            c.xor(frac[f-3],frac[f-4])
    c.add(bitvec(1-1536**2,22),c.x)
    work=frac+c.x
    q=root(c,work,f,h)
    Y=bm(c,q,D,a,h,g,l,work[-g:] if fold else None)
    route(c,Y,K,25-l,reference=reference)
    return c
if __name__=='__main__':
    Q=int(sys.argv[1]) if len(sys.argv)>1 else 53
    c=reflect(Q)
    print(c.stats(),flush=True)
    fit=json.loads(Path('B_fit.json').read_text())
    c.dump('reflect.kmx',fit['angles'])
    stats=c.stats()
    stats['modeled_score']=stats['Q']*(stats['toffoli']+fit['charge'])
    Path('reflect.json').write_text(json.dumps(stats,indent=2))
    print(stats['modeled_score'])
