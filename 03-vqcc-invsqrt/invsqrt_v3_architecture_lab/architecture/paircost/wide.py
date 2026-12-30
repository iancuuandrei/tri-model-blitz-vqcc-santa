"""One common coefficient generator, then two signed arithmetic updates.
The hidden products of the XOR-AND network are temporary, with CZ sign repairs.
"""
from correction import *
from logic import plain, factors

def projection_circuit(c,inputs,outputs,table,cut=4):
    # Split the ANF in two groups. Each remaining term is at most quadratic
    # on the nonlinear basis of the two groups. Row reduce each quadratic.
    mask=(1<<cut)-1
    v=anf(table)
    active=[j for j,z in enumerate(v) if z]
    left={j&mask for j in active}
    right={j&~mask for j in active}
    initial=len(c.ops)
    basis={1<<i:w for i,w in enumerate(inputs)}
    def wire(m):
        if m not in basis:
            b=m&-m
            basis[m]=c.and_compute(wire(m-b),wire(b))
        return basis[m]
    for m in sorted(left|right):
        if m:wire(m)
    erase=c.mirror(c.ops[initial:])
    sig=list(basis.values());ind={k:i for i,k in enumerate(basis)}
    terms=[[tuple(ind[m] for m in (j&mask,j&~mask) if m) for j in active if v[j]>>i&1] for i in range(len(outputs))]
    for w,t in zip(outputs,terms):
        plain(c,w,sig,t)
    c.ops.extend(erase);c.free_(sig[len(inputs):])
    # Output destruction by measurement, replaying only the hidden linear basis.
    def drop():
        old=len(c.ops)
        for k,w in list(basis.items())[len(inputs):]:
            c.reclaim([w])
            b=k&-k;c.and_compute(basis[k-b],basis[b],w)
        inverse=c.mirror(c.ops[old:])
        for w,t in zip(outputs,terms):plain(c,None,sig,t,phase=c.hmr(w))
        c.ops.extend(inverse);c.free_(sig[len(inputs):])
    return drop

def selector(c,j,m,half,e):
    # W=m-C+L*(2m+1-2C) with C=2**(3+j) and L=1 XOR e.
    # The next digit of B enters as adder carry-in, outside W.
    c.x(e)
    word=c.alloc(len(m)+2)
    for i,w in enumerate(word):c.cx(m[min(i,len(m)-1)],w)
    c.flip(word[len(m)-1:])
    a=[c.and_compute(e,w) for w in m]
    top=c.alloc()[0];c.xor(top,e,a[-1])
    c.cx(e,a[-1])
    NW.hybrid_add(c,[e]+a+[top],word,None,{},len(c.free))
    c.cx(e,a[-1])
    c.xor(top,e,a[-1]);c.free_([top])
    for w,z in zip(m,a):c.and_erase(e,w,z)
    c.x(e)
    return word

def pair_word(c,j,k,sl,tgt):
    e,s=k[j:j+2]
    c.cx(s,e)
    m=sl[3-j:];b=sl[2-j]
    begin=len(c.ops)
    word=selector(c,j,m,b,e)
    undo=c.mirror(c.ops[begin:])
    signext=c.alloc(max(0,len(tgt)-len(word)))
    for w in signext:c.cx(word[-1],w)
    for w in tgt:c.xor(w,ONE,s)
    if getattr(c,'repairing',False):
        NW.hybrid_add(c,word[:len(tgt)],tgt,b,{},len(c.free))
    else:plus(c,(word+signext)[:len(tgt)],tgt,b)
    for w in tgt:c.xor(w,ONE,s)
    for w in signext:c.cx(word[-1],w)
    c.free_(signext)
    c.ops.extend(undo);c.free_(word)
    c.cx(s,e)

def build_wide(c,P):
    # The two signed pair contributions are always even. Discard bit zero
    # of T and the two pairs. Keep all four upper carry bits through the lift.
    idx=P[11:];k=P[7:11]
    c.tag('COEFFICIENTS')
    c.x(P[-1])
    ws=c.alloc(21);t=ws[:14];sl=ws[14:]
    at=len(c.ops)
    full=(T>>1)+((B>>1)<<14)
    drop=projection_circuit(c,idx,ws,full)
    comput=c.ops[at:];mid=len(c.ops)
    drop();clear=c.ops[mid:];del c.ops[mid:]
    c.install(at,lambda:c.ops.extend(clear))
    c.x(P[-1])
    c.tag('T_ADD')
    frac=c.alloc(3);ext=c.alloc(4)
    tgt=frac+P[:7]+ext
    c.xor(frac[2],ONE,k[0])
    plus(c,t,tgt)
    for j in (0,2):
        c.tag('PAIR'+str(j))
        pair_word(c,j,k,sl,tgt)
    c.tag('FRACTION_RESTORE')
    at=len(c.ops);debt=[c.hmr(w) for w in frac]
    def reconstruct():
        c.repairing=True
        c.xor(frac[2],ONE,k[0])
        NW.hybrid_add(c,t[:3],frac,None,{},len(c.free))
        for j in (0,2):pair_word(c,j,k,sl,frac)
        c.repairing=False
        for w,m in zip(frac,debt):c.z(w,m)
    c.install(at,reconstruct);c.free_(frac)
    c.tag('DROP')
    c.x(P[-1])
    at=len(c.ops)
    # The qubits originally used for the coefficient basis may now hold
    # the carry. Reassign them to currently unused positions for the replay.
    old=sorted(set(w for o in comput if o[0]=='ANDC' for w in [o[3]]))
    assert len(c.free)>=len(old)
    tmp=c.alloc(len(old));mp=dict(zip(old,tmp))
    ident={w:mp.get(w,w) for w in range(c.cap)}
    fresh={op[2]:c.bit() for op in clear if op[0]=='HMR'}
    def mapped(ops):
        sizes=dict(X=1,Z=1,CX=2,CZ=2,CCX=3,ANDC=3,ANDE=3,HMR=1,NEG=0)
        for op in ops:
            k=sizes[op[0]]
            yield (op[0],*(ident[v] for v in op[1:k+1]),*(fresh.get(v,v) for v in op[k+1:]))
    c.ops.extend(mapped(clear))
    c.install(at,lambda:c.ops.extend(mapped(comput)))
    c.free_(tmp);c.free_(ws)
    c.x(P[-1])
    c.tag('LIFT_ADD')
    add_mod(c,ext,P[7:])
    c.tag('LIFT_RESTORE')
    at=len(c.ops);flags=[c.hmr(w) for w in ext[1:]]
    def recover():
        a=P[12:18]
        for w in a:c.cx(P[-1],w)
        projection_circuit(c,a+[P[6],ext[0]],ext[1:],complete(carry_data(True)))
        for w in a:c.cx(P[-1],w)
        for w,m in zip(ext[1:],flags):c.z(w,m)
    c.install(at,recover)
    c.free_(ext[1:]);c.cx(P[7],ext[0])
    return [ext[0]]+P

