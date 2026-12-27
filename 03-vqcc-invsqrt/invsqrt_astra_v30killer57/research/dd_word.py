# SPDX-License-Identifier: Apache-2.0
"""A complete, costly DD6 HO construction. Materialize macros only on demand.
The walk checks every reachable P. Physical primitives are proved independently.
"""
from carry import Add, proof, OUT
from arithmetic import N,front,pair_table
from collections import Counter
import numpy as np
import json

def kg(ctrl,t,clean):
    """Single-clean AND cascade. Each dirty intermediate is conditionally one."""
    n=len(ctrl)
    if n<3:
        yield (('X','CX','CCX')[n],*ctrl,t)
        return
    q=[clean]+list(ctrl);free={0};live=set(range(1,n+1));steps=[]
    while len(live)>2:
        i=max(h for h in free if sum(x>h for x in live)>=2)
        a,b=sorted(x for x in live if x>i)[:2]
        steps.append(('CCX',q[a],q[b],q[i]))
        if i:steps.append(('X',q[i]))
        live.remove(a);live.remove(b);free.remove(i)
        live.add(i);free.update([a,b])
    yield from steps
    yield ('CCX',*(q[i] for i in sorted(live)),t)
    yield from steps[:0:-1]
    yield ('erase',*steps[0][1:])

def check_kg(n):
    x=np.arange(1<<n,dtype=np.uint32)
    one=(1<<len(x))-1
    bits=[int.from_bytes(np.packbits((x>>j)&1,bitorder='little'),'little') for j in range(n)]
    v=bits+[0,0]
    bill=0
    for g,*wire in kg(range(n),n,n+1):
        m=one
        for w in wire[:-1]:m&=v[w]
        if g=='erase':assert v[wire[-1]]==m
        v[wire[-1]]^=m
        bill+=g=='CCX'
    assert v==bits+[1<<(len(x)-1),0]
    # The target is not a control, hence this also proves the other target value.
    assert bill==cost(n)
    return bill

def cost(n):return 0 if n<2 else 1 if n==2 else 2*n-4

def transpose(left,right):
    """A CNOT basis change conjugates a 22-control NOT to exactly this swap."""
    z=left^right
    assert z and z<1<<14 and left>>14==right>>14
    pivot=(z&-z).bit_length()-1
    ops=[('CX',pivot,i) for i in range(14) if i!=pivot and z>>i&1]
    base=left^(z^(1<<pivot) if left>>pivot&1 else 0)
    ops+=[('X',i) for i in range(23) if i!=pivot and not base>>i&1]
    yield from ops
    yield from kg([i for i in range(23) if i!=pivot],pivot,23)
    yield from reversed(ops)

def debit():
    """Decrement the 20-bit input in place. The fresh least bit is one."""
    for j in range(19,-1,-1):
        ys=list(range(1,j+1))
        for i in ys:yield ('X',i)
        yield from kg(ys,j+1,23)
        for i in ys:yield ('X',i)
    yield ('X',0)

def optimize(u,K):
    """Minimize the price within the shared prefix XOR tree.
    q20 is complemented during decoding to address U+2^20.
    """
    ix=u+(1<<20)
    a=np.zeros((1<<21,4),np.int32)
    a[ix]=(K[:,None]!=np.arange(4)[None,:])*cost(21)
    # Leaf targets are kept separately because an unoccupied leaf is free.
    leaf=np.zeros(1<<21,np.int8)-1
    leaf[ix]=K
    assert np.array_equal(leaf[ix],K)
    choices={}
    for depth in reversed(range(21)):
        p=a[::2]+a[1::2]
        arg=np.argmin(p,axis=1).astype(np.int8)
        m=p.min(axis=1)+cost(depth)
        choices[depth]=np.where(p>m[:,None],arg[:,None],np.arange(4,dtype=np.int8)[None,:])
        a=np.minimum(p,m[:,None])
    result=[]
    prev=np.array([0],np.int8)
    for depth in range(22):
        if depth<21:y=choices[depth][np.arange(1<<depth),prev]
        else:y=np.where(leaf<0,prev,leaf)
        idx=np.flatnonzero(prev!=y)
        result.extend((depth,int(i),int(prev[i]^y[i])) for i in idx)
        if depth<21:prev=np.repeat(y,2)
    assert np.array_equal(y[ix],K)
    assert sum(cost(n) for n,i,b in result)==a[0,0]
    return result

def decoder(program):
    # q0..11 and q14..22 are the low and high U fields. q12,13 are K.
    x=list(range(12))+list(range(14,23))
    yield ('X',22)
    for n,i,b in program:
        ctrl=x[21-n:]
        target=12 if b&1 else 13
        frame=[('X',q) for j,q in enumerate(ctrl) if not i>>j&1]
        if b==3:frame.append(('CX',12,13))
        yield from frame
        yield from kg(ctrl,target,23)
        yield from reversed(frame)
    yield ('X',22)

def check():
    gates=[check_kg(k) for k in range(23)]
    # q0..22 hold 2P-1, K, and the nine high address bits. q23,24 are
    # clean. The other ten wires (root and scale) remain untouched.
    p=front(np.arange(1,N+1,dtype=np.int64),6)[3]
    pp=np.unique(p)
    H,pairs,_=pair_table(6,4)
    s=2*pp-1;u=2*pp+H[pp]
    assert s.min()>=-(1<<20) and u.min()>=-(1<<20) and u.max()<(1<<20)
    # An unsigned address order works even across zero.
    key=(((s>>12)&511)<<14)|(s&4095)
    dst=key+H[pp]+1
    assert np.all((key>>14)==(dst>>14)) and np.all(dst>=key)
    assert len(np.unique(key))==len(key) and len(np.unique(dst))==len(key)
    # Replay every transposition and the inverse permutation using the
    # token initially occupying each address. Zero means no legal token.
    keep=np.flatnonzero(key!=dst)
    idx=keep[np.argsort(key[keep])[::-1]]
    tokens=np.zeros(1<<23,dtype=np.int32)
    ids=np.arange(1,len(key)+1,dtype=np.int32)
    tokens[key]=ids
    for a,b in zip(key[idx].tolist(),dst[idx].tolist()):
        tokens[a],tokens[b]=tokens[b],tokens[a]
    assert np.array_equal(tokens[dst],ids)
    K=(dst>>12)&3
    assert np.array_equal((((dst>>14)+K)&511)*4096+(dst&4095),u&((1<<21)-1))
    # Forward HMR of K and inverse evaluation on U pay both K phases.
    program=optimize(u,K)
    restoration=sum(g[0]=='CCX' for g in decoder(program))
    add=proof(Add().build())
    assert restoration==sum(cost(n) for n,i,b in program)
    for a,b in zip(key[idx[::-1]].tolist(),dst[idx[::-1]].tolist()):
        tokens[a],tokens[b]=tokens[b],tokens[a]
    assert np.array_equal(tokens[key],ids)
    dec=sum(g[0]=='CCX' for g in debit())
    for i in idx[:128]:
        assert sum(g[0]=='CCX' for g in transpose(int(key[i]),int(dst[i])))==cost(22)
    low=len(idx)*cost(22)
    doc=dict(inputs=N,unique_P=len(pp),pairs=pairs,pre_decrement=dec,swaps=len(idx),products_per_swap=cost(22),
        shared_prefix_terms=len(program),shared_prefix_recovery=restoration,
        recovery_histogram=dict(Counter(n for n,_,_ in program)),adder=add,peak_including_6_v_and_4_k=35,
        low_one_way=low,expected_HO=2*(dec+low)+add['expected']+restoration,
        independent_MCX_control_counts=[0,22],tested_control_patterns=sum(1<<j for j in range(23)),
        low_replay_errors=0,inverse_replay_errors=0,carry_recovery_errors=0,
        scope='Complete HO at permutation and gate-template level. No integrated DD6 KMB or submission score.')
    print(doc,flush=True)
    (OUT/'dd_word.json').write_text(json.dumps(doc,indent=2)+'\n')
if __name__=='__main__':check()
