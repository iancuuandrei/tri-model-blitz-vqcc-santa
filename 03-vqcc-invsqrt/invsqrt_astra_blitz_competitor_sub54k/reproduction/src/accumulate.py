# SPDX-License-Identifier: Apache-2.0
"""Partial products in a borrowed affine basis. Two low digits are erased by quadratic forms."""
from net import *
from curve import *
from lift import lift_inputs
from collections import defaultdict
import itertools,random

def frame(c,wires,forms):
    # Row reduce the requested linear forms to independent pivot wires.
    a=forms[:]; piv=[];ops=[]
    for j in range(len(a)):
        if not a[j]:raise ArithmeticError('singular row')
        p=next(i for i in range(len(wires)) if (a[j]>>i)&1 and wires[i] not in piv)
        for i in range(len(wires)):
            if (a[j]>>i)&1 and i!=p:
                ops.append((wires[i],wires[p]))
                for l in range(j+1,len(a)):
                    if a[l]>>p&1:a[l]^=1<<i
        piv.append(wires[p])
    for a,b in ops:c.cx(a,b)
    return piv,ops

def indep(items,m):
    v={}
    for i in [*items,m]:
        while i:
            j=i.bit_length()-1
            if j in v:i^=v[j]
            else:v[j]=i;break
        else:return False
    return True

def pack(raw):
    # All coefficients are reduced modulo the active accumulator. Use one
    # polarity for every add and compensate inverted controls in the offset.
    groups=[[] for i in range(10)]
    bias=raw[0]
    for m,s in sorted(raw.items()):
        if not m:continue
        for j in range(10):
            if (abs(s)>>j)&1:
                if s<0:bias-=1<<j
                groups[j].append((m,s<0))
    bias%=1024
    for j in range(10):
        if bias>>j&1:groups[j].append((0,True))
    # A virtual carry-in accepts a second independent signal of weight 1.
    rng=random.Random(840)
    best=None
    for trial in range(54):
        rows=[]
        for j,g in enumerate(groups):
            rng.shuffle(g)
            for x in g:
                possible=[]
                for i,(row,forms) in enumerate(rows):
                    if row[j] is not None and (j>0 or row[-1] is not None):continue
                    if x[0] and not indep(forms,x[0]):continue
                    possible.append((len(forms),i))
                if possible:i=max(possible)[-1]
                else:
                    i=len(rows)
                    rows.append(([None]*11,[]))
                row,forms=rows[i]
                row[j if row[j] is None else -1]=x
                if x[0]:forms.append(x[0])
        score=(len(rows),sum(len(f) for r,f in rows))
        if best is None or score<best[0]:best=score,[r for r,f in rows]
    return best[1]

def low(c,T,L,parity):
    g=c.alloc()[0];acc=[g]+L+[parity]
    for r in pack(formula()):
        forms=[m for item in r if item is not None for m,b in [item] if m]
        w,seq=frame(c,T,forms)
        wires=dict(zip(forms,w))
        word=[];inv=[]
        for item in r:
            if item is None:word.append(None);continue
            m,invert=item
            if not m:word.append(ONE);continue
            word.append(wires[m])
            if invert:inv.append(wires[m])
        c.flip(inv)
        plus(c,word[:-1],acc,word[-1])
        c.flip(inv)
        for a,b in reversed(seq):c.cx(a,b)
    # The low two bits of a sum of linear bits have degree at most two.
    x=np.arange(4096)^2048
    for j,w in enumerate((g,L[0])):
        p=spec(bits(x,12),(function()>>j)&1)
        assert not p[0]
        emit(c,T,w,p)
    c.free_([g])
    # L0 remains zero while the top word is updated. Restore original T0 later.
    c.free_([L[0]])

@lru_cache(None)
def steps():
    h,b,k=lift_inputs()
    q=k>>1
    result=[]
    # Construct the six monotone threshold changes, fitted on the union of
    # the before/after points of every possibly reachable interval.
    for j in range(1,7):
        a=(q>=j).astype(int)
        w=4 if j==1 else 3
        first=int(h[a==1].min())>>w
        last=int(h[a==0].max())>>w
        for bin0 in range(first,last+1):
            mask=h>>w==bin0
            program=spec([k[mask]&1,b[mask]]+bits(h[mask],w),a[mask])
            result.append((j,w,bin0,program))
    return result

def highbits(c,T,L,carry,outs):
    h=T[5:11]
    for u in h:c.cx(T[-1],u)
    for pos,out in outs.items():
        # Coarse-bin offsets use only a few most significant bits.
        v=np.arange(64)
        ans=np.zeros(64,dtype=int)
        for j in range(1,7):
            h0,_,k=lift_inputs()
            shift=4 if j==1 else 3
            last=int(h0[(k>>1)<j].max())>>shift
            if ((j^(j-1))>>pos)&1:ans^=(v>>shift)>last
        p=spec(bits(v>>3,3),ans)
        emit(c,h[3:],out,p,L[1:6])
    for j,w,b,pr in steps():
        write=[t for k,t in outs.items() if ((j^(j-1))>>k)&1]
        if not write:continue
        flag=c.alloc()[0]
        args=[carry,L[-1]]+h[:w]
        begin=len(c.ops)
        emit(c,args,flag,pr,L[1:6])
        inv=c.mirror(c.ops[begin:])
        selects=h[w:]
        for m,v in enumerate(selects):
            if not (b>>m&1):c.x(v)
        for dst in write[1:]:c.cx(write[0],dst)
        dirty_poly(c,selects+[flag],write[0],[tuple(range(len(selects)+1))],L[1:6])
        for dst in write[1:]:c.cx(write[0],dst)
        for m,v in enumerate(selects):
            if not (b>>m&1):c.x(v)
        if len(pr[0])<=len(c.free)+1:
            m=c.hmr(flag)
            c.free_([flag])
            emit(c,args,None,pr,phase=m)
        else:
            c.ops.extend(inv);c.free_([flag])
    for u in h:c.cx(T[-1],u)

def attach(c,T,L,carry,idx):
    outs=dict(zip(idx,c.alloc(len(idx))))
    start=len(c.ops)
    highbits(c,T,L,carry,outs)
    c.install(start,lambda:highbits(c,T,L,carry,outs))
    if idx[0]==0:
        plus(c,[carry,outs[0],outs[1]],T)
    else:
        plus(c,[outs[2]],T[3:])
    start=len(c.ops)
    debt={j:c.hmr(t) for j,t in outs.items()}
    def rev():
        highbits(c,T,L,carry,outs)
        for j,t in outs.items():c.z(t,debt[j])
    c.install(start,rev)
    c.free_(outs.values())

def correction_stage(c,P):
    c.tag('curve_low')
    T=P[7:];L=c.alloc()+P[:7];carry=c.alloc()[0]
    low(c,T,L,carry)
    c.tag('curve_high')
    attach(c,T,L,carry,[0,1])
    attach(c,T,L,carry,[2])
    c.reclaim([L[0]])
    c.xor(L[0],T[0],carry)
    c.xor(carry,L[0],T[0])
    c.free_([carry])
    return L+T

if __name__=='__main__':
    print('pack',len(pack(formula())),[(j,w,b,cost(p),len(p[0])) for j,w,b,p in steps()],flush=True)
    c=Tape(36);c.alloc(8)
    U=correction_stage(c,list(range(19)))
    print('summary',c.summary(),flush=True)
    def data(x):
        p=x%521000-260500
        return p,2*p+correction()[(p>>7)+2048]
    def init(s,x):s.set_word(range(19),data(x)[0])
    test(c,[U],lambda x:[data(x)[1]],initial=init,n=16384)

