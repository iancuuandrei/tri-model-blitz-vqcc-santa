# SPDX-License-Identifier: Apache-2.0
"""Unitary direct midpoint transducer. Yield a KMX stream in bounded fragments.
Each fragment uses the same fixed physical qubit numbers and no classical data.
The register header is part of the stream only once, never once per fragment."""
from bound import WIN,mobius
from digits import *
from fractions import Fraction
Q=35
ADDR=list(range(22))
E=list(range(22,26))
WORK=[33,34]
P=WIN[0]
# Low padding for 3*N*2^(p-24), then the actual argument, then two overflow
# positions and a sign. After computing -3*N plus a constant there is no N copy.
W=list(range(26,26+P-24))+ADDR+list(range(26+P-24,33))
assert len(W)==P+1 and sorted(W+E+WORK)==list(range(Q))
HEADER=''.join(f'APPEND_TO_REGISTER q{i} r0\n' for i in ADDR)+'REGISTER r0 "x"\n'
def x(q):return 'X q%d'%q
def cx(q,z):return 'CX q%d q%d'%(q,z)
def ccx(a,b,z):return 'CCX q%d q%d q%d'%(a,b,z)
def cswap(a,b,z):return 'CSWAP q%d q%d q%d'%(a,b,z)
def zp(z,v):return 'Z_POW q%d %.40f'%(z,float(2*v))
def free(excluded):return [i for i in range(Q) if i not in excluded]
def mc(q,t):
    """XOR product of q onto t. Dirty ladder plus echo, no initialized carries."""
    n=len(q)
    if n==0:return [x(t)]
    if n==1:return [cx(q[0],t)]
    if n==2:return [ccx(q[0],q[1],t)]
    d=free(q+[t])
    if len(d)<n-2:
        cut=(n+1)//2
        a=mc(q[:cut],d[0])
        b=mc([d[0]]+q[cut:],t)
        return a+b+a+b
    # Top action reads the last dirty bit. The two sweeps differ only in
    # whether the nonlinear product originating at q0*q1 was injected.
    u=[ccx(q[i],d[i-2],d[i-1]) for i in range(2,n-1)]
    a=[ccx(q[0],q[1],d[0])]
    h=[ccx(q[-1],d[n-3],t)]
    return h+u[::-1]+a+u+h+u[::-1]+a+u
def addbit(q,ctl=None):
    out=[]
    for i in reversed(range(len(q))):
        out+=mc(q[:i]+([] if ctl is None else [ctl]),q[i])
    return out
def add_const(q,v):
    out=[]
    for i in range(len(q)):
        if v>>i&1:out+=addbit(q[i:])
    return out
def leftrotate(q,d,c):
    # Reverse the sequence and each of its two new pieces.
    ops=[]
    for row in (q,q[:d],q[d:]):
        ops.extend(cswap(c,row[i],row[-1-i]) for i in range(len(row)//2))
    return ops
def match(q,target,v):
    pad=[x(q[i]) for i in range(len(q)) if not (v>>i&1)]
    return pad+mc(q,target)+pad
def init():
    out=[]
    for i in reversed(range(4)):
        n=2<<i
        out+=match(ADDR[-n:],E[i],0)
        out+=leftrotate(ADDR,n,E[i])
    yield 'scale',out
    # x -> 3x by adding twice each original bit from high to low.
    out=[]
    for j in reversed(range(22)):
        out+=addbit(W[P-24+j+1:],ADDR[j])
    yield 'triple',out
    out=[x(w) for w in W]+add_const(W,centre(P,0,0,3)+1)
    yield 'initial difference',out
def phase():
    # 24 cyclically shifted digit wires. Explicit wrap correction and offset.
    p,n,J,L,r=WIN
    B=W[-n:]
    u,g=WORK
    out=[]
    for i,c in enumerate(E):out+=leftrotate(B,1<<i,c)
    yield 'place',out
    base=Fraction(1,1<<35)
    constant=base*Fraction(2*(1<<24)+1,2)
    ops=[zp(b,base*(1<<i)) for i,b in enumerate(B)]
    ops+=[x(u),zp(u,constant),x(u)]
    for i in range(10):
        # flag k>i on the reachable range of k
        test=[]
        for k in range(i+1,11):test+=match(E,g,k)
        ops+=test+[zp(g,constant*(1<<i)),ccx(B[i],g,u),
                    zp(u,base*((1<<24)-1)*(1<<i)),ccx(B[i],g,u)]+test[::-1]
    yield 'kick',ops
    yield 'unplace',out[::-1]
def anf_gate(data,q,t,cond):
    """Given len(q)<=6, evaluate a single Boolean function into t.
    The available 'cond' lines need only be zero conditional on the prefix.
    Compute all nonlinear monomials of the first three variables once, then
    scatter a parity of them for each remaining monomial."""
    n=len(q)
    if n<=3:
        return [gate for m,c in enumerate(data) if c for gate in mc([q[i] for i in range(n) if m>>i&1],t)]
    a,b=q[:3],q[3:]
    assert len(cond)>=4+max(0,len(b)-1)
    reg={1:a[0],2:a[1],4:a[2]}
    prep=[]
    for slot,j in enumerate((3,5,6,7)):
        k=j&-j
        reg[j]=cond[slot]
        prep.append(ccx(reg[k],reg[j^k],reg[j]))
    out=prep[:]
    def walk(m,prior,depth):
        c=data[m*8:m*8+8]
        if any(c):
            acc=[reg[i] for i in range(1,8) if c[i]]
            if prior is None:
                if c[0]:out.append(x(t))
                out.extend(cx(w,t) for w in acc)
            elif not acc:
                out.append(cx(prior,t))
            else:
                y=acc[0]
                f=[cx(w,y) for w in acc[1:]]
                if c[0]:f.append(x(y))
                out.extend(f+[ccx(prior,y,t)]+f[::-1])
        for i in range(m.bit_length(),len(b)):
            mm=m|(1<<i)
            if prior is None:walk(mm,b[i],1)
            else:
                u=cond[3+depth]
                z=ccx(prior,b[i],u)
                out.append(z)
                walk(mm,u,depth+1)
                out.append(z)
    walk(0,None,0)
    return out+prep[::-1]
def boolean(vals,q,t=33,e=34):
    """XOR one Boolean table into t. The prefix flag e starts and ends at 0.
    Other wires may be dirty, including the complete remainder and scale."""
    a=len(q)
    assert len(vals)==1<<a
    # Remove unused low address bits first.
    while a and np.array_equal(vals[::2],vals[1::2]):
        q=q[1:]
        vals=vals[::2]
        a-=1
    if a<=8:
        coeff=mobius(vals,a)
        return [gate for m,c in enumerate(coeff) if c for gate in mc([q[i] for i in range(a) if m>>i&1],t)]
    # For 13 inputs use seven prefix wires and six low inputs. For shorter
    # addresses the last AND chain needs fewer conditional clean bits.
    b=min(6,(a-1)//2)
    A=q[b:]
    B=q[:b]
    flag=mc(A,e)
    out=[]
    state=0
    coeff=vals.reshape((-1,1<<b)).copy()
    for i in range(b):
        z=coeff.reshape((-1,2,1<<i))
        z[:,1,:]^=z[:,0,:]
    for k in range(len(coeff)):
        flip=k^(k>>1)
        h=flip^(len(coeff)-1)
        d=coeff[h]
        if not any(d):continue
        out.extend(x(w) for i,w in enumerate(A) if (flip^state)>>i&1)
        state=flip
        out+=flag
        # All prefix wires now equal one on e=1. Use X to make them clean.
        if not any(d[1:]):out+=[cx(e,t)]
        else:
            z=[x(w) for w in A]
            f=anf_gate(d,B,A[0],A[1:])
            out+=z+f+[ccx(e,A[0],t)]+f[::-1]+z
        out+=flag[::-1]
    out.extend(x(w) for i,w in enumerate(A) if state>>i&1)
    return out
def stage(j,rev=False):
    a,sym,w=tables(*WIN)[j]
    m=P-j
    sign=W[m]
    win=W[:m]
    prefix=W[-a:]
    flip=[x(sign)]
    # After x(sign), sign is the output digit b. Complementing the remainder
    # on the negative-add branch conjugates +D into -D (modulo 2^m).
    frame=[cx(sign,q) for q in win] if sym else []
    name='digit %02d'%j
    if not rev:yield name+' sign',flip+frame
    else:yield name+' sign',frame[::-1]
    for i in (reversed(range(m+1)) if rev else range(m+1)):
        prior=(w>>(i-1))&1 if i else 0
        nxt=(w>>i)&1 if i<m else 0
        arr=prior^nxt
        if rev and i<m:yield name+' increment',addbit(win[i:],33)[::-1]
        l=boolean(arr,prefix)
        if l:yield name+' lookup',l[::-1] if rev else l
        if not rev and i<m:yield name+' increment',addbit(win[i:],33)
    if not rev:yield name+' sign',frame[::-1]
    else:yield name+' sign',frame+flip
def pipeline():
    for tag,op in init():yield tag,op
    for j in range(23):yield from stage(j)
    last=[x(W[-24])]
    yield 'last',last
    yield from phase()
    yield 'undo last',last
    for j in reversed(range(23)):
        for tag,op in stage(j,True):yield 'undo '+tag,op
    for tag,op in reversed(list(init())):yield 'undo '+tag,op[::-1]
def kmx():
    yield HEADER
    for tag,op in pipeline():
        if op:yield '\n'.join(op)+'\n'
if __name__=='__main__':
    for fragment in kmx():sys.stdout.write(fragment)


