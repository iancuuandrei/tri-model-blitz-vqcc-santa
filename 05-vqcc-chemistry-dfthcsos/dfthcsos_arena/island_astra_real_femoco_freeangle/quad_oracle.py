# SPDX-License-Identifier: Apache-2.0
"""Four-address folded GF(2) interpolation with three measured derivative banks."""
import numpy as np
from oracle import Circuit,zeta,ones,ints,complete

def stream(circ,coeff,h,base):
    """Keep only live prefixes, repair their HMR phases in the same banks.

    With ten axes, visiting the largest next axis first guarantees the
    five-wire bound. Every retained non-last ancestor skips a distinct
    axis. In the last child we can immediately measure the parent and
    carry its phase obligation as one additional bit of that monomial.
    """
    pool=list(range(127,circ.temp+base-1,-1))
    serial=base
    def defer(q,mask):
        nonlocal serial
        circ.add("HMR",q,write=1+serial)
        h[mask]|=1<<serial
        serial+=1
        pool.append(q)
    def walk(mask,src):
        circ.fan(coeff[mask],src)
        lo=mask.bit_length()
        dropped=False
        for i in range(9,lo-1,-1):
            child=mask|(1<<i)
            if src is None:
                walk(child,i)
                continue
            if not pool:
                assert i==9 and coeff[child]
                circ.term(src,i,coeff[child])
                continue
            q=pool.pop()
            circ.put(src,i,q)
            if i==lo and mask.bit_count()>=2 and i<9:
                defer(src,mask)
                dropped=True
            done=walk(child,q)
            if not done:
                if dropped:
                    defer(q,child)
                else:
                    circ.erase(src,i,q)
                    pool.append(q)
        return dropped
    walk(0,None)
    assert len(set(pool))==len(pool)==128-circ.temp-base

def quad_batch(delta,save=True):
    n,b,j=12,12,3
    d=b*j
    m=1024
    a=delta[:m]
    g=zeta(a)
    shifts=[delta[m:2*m],delta[2*m:3*m],list(reversed(delta[3*m:]))]
    h=[0]*m
    banks=[]
    base=0
    for plane in shifts:
        # Unused addresses of the fourth plane lie on the low end after
        # reversing the ten low wires.
        hraw=[0]*(m-len(plane))+[x^y for x,y in zip(a[m-len(plane):],plane)]
        use=0
        for bitset in hraw:use|=bitset
        locations=list(ones(use))
        banks.append(locations)
        for i,v in enumerate(zeta(hraw)):
            h[i]|=sum(((v>>t)&1)<<(base+idx) for idx,t in enumerate(locations))
        base+=len(locations)
    circ=Circuit(n,b,j,save)
    def reflect():
        circ.put(10,11,127)
        for i in range(10):
            circ.add("CX",127,i)
        circ.erase(10,11,127)
    reflect()
    stream(circ,[v|(s<<d) for v,s in zip(g,h)],h,base)
    work=circ.temp+base
    index=0
    for branch,bank in enumerate(banks,1):
        inv=[10+k for k in range(2) if not (branch&(1<<k))]
        for i in inv:circ.add("X",i)
        circ.put(10,11,work)
        for target in bank:
            circ.add("CCX",work,circ.temp+index,n+target)
            index+=1
        circ.erase(10,11,work)
        for i in inv:circ.add("X",i)
    for i in range(base):
        circ.add("HMR",circ.temp+i,write=1+i)
    circ.phase(h,10)
    reflect()
    assert circ.qubits<=128
    return circ,base

def quad_plan(words,live):
    # Signed canonical codes have a zero top bit. On a free angle we can
    # select the opposite face's word, or retain the modular code if that
    # would violate the constraints on the other faces.
    words=words.copy()
    rows=np.arange(1024)
    for addr in [rows+1024,rows+2048,3072+(rows^1023)]:
        valid=addr<len(words)
        loc=addr[valid]
        words[loc]=np.where(live[loc],words[loc],words[rows[valid]])
    out=[]
    prev=[0]*len(words)
    for start in range(0,75,3):
        packed=ints(words[:,start:start+3],12)
        out.append([x^y for x,y in zip(packed,prev)])
        prev=packed
    return out,words
