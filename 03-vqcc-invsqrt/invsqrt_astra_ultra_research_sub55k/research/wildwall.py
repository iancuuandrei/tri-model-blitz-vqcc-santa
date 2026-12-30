# SPDX-License-Identifier: Apache-2.0
"""Shared square-root prefix, exact centre recoding, odd division, a triangular
Wallace/ANF correction, signed final division, scaled calibrated phase.
All carries are paid for, including measured erasure. The pure Wallace network
is out-of-place so each internal AND can be reversed at zero product cost."""
from wildcr import *
import core
from core import root
from front import div1
from wildanf import *
from collections import defaultdict
def compressor(c,a,b,d,own):
    # carry = d xor (a xor d)(b xor d). The majority controls and the sum are
    # kept in a triangular basis until the inverse reaches this node.
    assert len({a,b,d})==3
    c.cx(d,a);c.cx(d,b)
    carry=c.and_compute(a,b)
    c.cx(d,carry)
    c.cx(d,b);c.cx(d,a)
    if a not in own:
        s=c.alloc()[0];c.cx(a,s)
    else:s=a
    c.cx(b,s);c.cx(d,s)
    own.update([s,carry])
    return s,carry
def wallace(c,P,m,cut,t,deg,f,bias):
    n=25-m;guard=25-cut
    assert len(P)==n+1
    sign=P[-1];a=P[:-1]
    for w in a:c.cx(sign,w)
    columns=defaultdict(list);own=set()
    # Full result in [0,2^(2n-25+1)). Modulo the roundoff columns,
    # an unsigned offset is sufficient on the reachable set.
    hbits=2*n-25+1;end=hbits+guard
    extra=square(n,cut)[1]+(bias<<(23-cut))
    c.tag('higher_powers')
    trig=hi(n,t,deg,f).tolist()
    if deg==3:
        # Positive magnitude table. Negative entries are reflected and receive
        # the two's complement carry at the retained fractional cut.
        assert all(trig[j]+trig[j+(1<<t)]==0 for j in range(1<<t))
        vbits=max(trig).bit_length()
        T=c.alloc(vbits)
        lookup(c,a[-t:],T,trig[:1<<t])
        for w in T:c.cx(sign,w)
        for j,w in enumerate(T):columns[guard-f+j].append(w)
        columns[guard-f].append(sign)
        for j in range(guard-f+len(T),end):columns[j].append(sign)
        for j in range(end):
            if (extra>>j)&1:
                b=c.alloc()[0];c.x(b);columns[j].append(b);own.add(b)
    else:
        vals=[((z<<(guard-f))+extra)&((1<<end)-1)for z in trig]
        T=c.alloc(end)
        lookup(c,a[-t:]+[sign],T,vals)
        for j,w in enumerate(T):columns[j].append(w);own.add(w)
    c.tag('triangular_products')
    for wt,i,j in cols(n,cut):
        if i==j:b=a[i]
        else:
            b=c.and_compute(a[i],a[j])
            own.add(b)
        columns[wt-cut].append(b)
    c.tag('Wallace')
    fa=ha=0;out=[]
    for j in range(end):
        pile=columns[j]
        # Three-to-two compression until two bits or less remain.
        while len(pile)>=3:
            at=next((k for k,w in enumerate(pile) if w in own),-1)
            a1=pile.pop(at);a2=pile.pop();a3=pile.pop()
            s,c1=compressor(c,a1,a2,a3,own)
            pile.append(s);columns[j+1].append(c1)
            fa+=1
        if len(pile)==2:
            a1,a2=pile
            assert a1!=a2
            c1=c.and_compute(a1,a2)
            columns[j+1].append(c1);own.add(c1)
            if a1 in own:s=a1
            elif a2 in own:s=a2;a2=a1
            else:s=c.alloc()[0];c.cx(a1,s)
            c.cx(a2,s)
            ha+=1
        elif len(pile)==1:s=pile[0]
        else:s=None
        if j>=guard:out.append(s)
    for w in a:c.cx(sign,w)
    assert len(out)==hbits
    return out,dict(full_adders=fa,half_adders=ha,columns=len(cols(n,cut)),high_bits=hbits,guard=guard)
def emit(m,config,mods,cap=600):
    c=Tape(44);c.tag('normalize')
    q,k=normalize(c,False)
    assert all(i in c.free for i in range(36,44))
    c.free=[w for w in c.free if w<36];c.cap=36;c.next=36
    c.tag('ROOT');root.st_root(c,q,7)
    c.tag('CENTRE');root.st_centre(c,q,7)
    v=q[15:]
    D=div1(c,q[:15],v)
    c.tag('rebase')
    drop=7-m
    assert drop in (1,2)
    c.x(D[17])
    if drop==2:c.x(v[0])
    D=D+v[:drop];v=v[drop:]
    # Widen only from here on. Up to here the normalizer needs extra scratch
    # when the first 16-way predicate is synthesized as a clean chain.
    if cap>c.cap:
        c.free=list(range(cap-1,c.cap-1,-1))+c.free;c.cap=cap;c.next=cap
    c.tag('DIV2')
    d=[ONE]+v+[ONE]
    Z=c.alloc(m+2)+D
    P=divide(c,Z,d)
    start=len(c.ops)
    H,extra=wallace(c,P,m,*config)
    c.tag('accumulate')
    # Copy 2P+2^27, signed through bit 26, with the most significant
    # nonzero position flipped to incorporate the leading constant.
    num=c.alloc(29)
    for x,y in zip(sext(P,27),num[1:28]):c.cx(x,y)
    c.x(num[27]);plus(c,H,num)
    c.tag('MAIN')
    Y=divide(c,c.alloc(m)+num,d)
    c.tag('phase_shift')
    z=scale(c,Y[:27],k,1)
    plus(c,[ONE],z)
    z=z[1:]
    undo=c.rev(c.ops)
    stages=[]
    for (i,key,n),(j,_,_) in zip(c.tags,c.tags[1:]+[(len(c.ops),'',0)]):
        sub=c.ops[i:j]
        stages.append(dict(stage=key,entry=n,peak=c.stage_peaks[key],forward=c.toffolis_exp(sub),reverse=c.toffolis_exp(c.rev(sub))))
    for j,q0 in enumerate(z[:35]):c.zp(q0,(1<<(29+j))+(mods[j]if j<len(mods) else 0))
    c.ops.extend(undo)
    assert c.toffolis_exp()==sum(t['forward']+t['reverse'] for t in stages)
    code=K.kmx_text(c,list(range(22)))
    cc=km.Circuit(code)
    return cc,dict(Q=cc.num_qubits,peak=c.peak,max_width=c.cap,products=c.toffolis_exp(),stages=stages,
                   static_products=cc.operation_statistics().num_toffoli_like,ops=len(cc),
                   kmx_sha256=digest(code.encode('ascii')),lib_sha256=sha(BASE/'research/wildanf.py'),extra=extra)
def run(m,index,quick=0):
    from wildcrfit import dot,subset_sum
    if index<0:
        config=[23,6,3,1,12]if m==6 else [20,9,4,3,12];mods=[0]*32
    else:
        tr=json.loads((BASE/f'receipts/wildcrfit{m}.json').read_text())['trials'][index]
        assert tr['check']['failures']==0
        config=tr['config'];mods=tr['lp']['mods']
    def expected(x):
        w=dot(x,m,None,config)
        return (w<<29)+subset_sum(w,mods).astype(U)
    cc,info=emit(m,config,mods)
    name=f'wildwall{m}_{index}'
    test(name,cc,info,expected,dict(m=m,config=config,mods=mods),quick)
if __name__=='__main__':run(*map(int,sys.argv[1:]))
