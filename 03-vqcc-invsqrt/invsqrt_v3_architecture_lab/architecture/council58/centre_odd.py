# SPDX-License-Identifier: Apache-2.0
"""Odd centering at 2^11: recover the missing six high quotient bits using
v and six bits of the remaining quotient. No saved sign of U in the decode.
Measure a signed-row header with external controls and test its body."""
from round_search import *
from centre_bound import rank
import core

def body():
    c=core.Tape(35);c.reclaim(range(22,31))
    r=list(range(21));d=[core.ONE]+list(range(21,28))+[core.ONE]
    c.tag('RADIX2')
    for t in range(10,-1,-1):core.row(c,r[t+10],d,r[t:t+10])
    c.tag('TAIL')
    for j in range(1,8):
        s=r[10-j]
        if j==2:ref=s
        low=int(j==7);win=r[low:10-j];src=d[j+low:]
        for f in win:c.xor(f,core.ONE,s)
        if j==3:
            a,b=d[j-2],d[j-1]
            c.xor(s,a,ref);core.plus(c,[a]+src,[b]+win,s)
            c.xor(s,a,ref);c.xor(b,s,ref)
        else:
            if j==2:c.x(s)
            core.plus(c,src,win,s if j<=2 else d[j+low-1])
            if j==2:c.x(s)
        for f in win:c.xor(f,core.ONE,s)
    return c

def head(leave=4):
    # Explicit H supplied (six wires). No charge taken for its synthesis.
    c=core.Tape(31+6+leave);c.reclaim(range(22,37))
    r=list(range(21));v=list(range(21,28));src=[core.ONE]+v+[core.ONE]
    c.tag('INIT')
    c.cx(19,20)
    core.plus(c,src,r[17:21])
    c.flip(r[19:21]);core.plus(c,src,r[19:21]);c.flip(r[19:21])
    c.tag('ROWS')
    for j in range(5,-1,-1):
        a=31+j;c.x(a);core.row(c,a,src,r[11+j:]);c.x(a)
    return c

def price(c):
    return dict(peak=c.peak,stages=c.summary(),products=c.toffolis_exp()+c.toffolis_exp(c.rev(c.ops)))

def degree_hi(hist):
    result=[]
    for offset in (0,-64):
        assert np.all(hist[:,np.arange(offset,offset+64)])
        u=np.arange(offset,offset+64,dtype=np.int64)
        d=257+2*np.arange(128,dtype=np.int64)[:,None]
        T=((32768+u)//d).ravel()&63
        for bit in range(13):
            m=T.reshape(-1,2,1<<bit)
            m[:,1]^=m[:,0]
        best=0;summary=[]
        wt=np.array([i.bit_count()for i in range(len(T))])
        for sig in range(13,1,-1):
            space=rank([int(x)for x in np.unique(T[wt>=sig])])
            best=max(best,space+sig-2 if space else 0)
            summary.append([sig,space])
        result.append(dict(start=offset,rank=summary,minimum=best))
    return result

def run(full=True):
    db=cache()
    b=body();hd=head();ar=price(hd);br=price(b)
    print(ar,br,flush=True)
    hist=np.zeros((128,256),np.uint8)
    cacheflags=[np.zeros(128<<k,np.uint8)for k in range(1,9)]
    failures=[0]*8
    cv=0;ch=0;count=0
    he_rev=hd.rev(hd.ops);b_rev=b.rev(b.ops)
    for sl in batches():
        data=db[sl];n=len(data)
        u=data['u'].astype(np.int64)^data['f']
        q=data['q'].astype(np.int64);v=q-128;d=2*q+1
        H=(32768+(u>>12))//d
        assert np.all((64<=H)&(H<128))
        hist[v,(u>>12)&255]=1
        y,rem=main(q,u)
        assert np.array_equal(H,y>>19)
        R=(1<<27)+u-((2*H+1)*d<<11)
        assert np.all((R>=-(d<<11))&(R<(d<<11)))
        assert np.array_equal(u,R+((2*H+1)*d<<11)-(1<<27))
        for k in range(1,9):
            ell=(y>>(19-k))&((1<<k)-1)
            rec=((1<<(16+k))-d*(2*ell+1)+(1<<k)*d)//(d<<(k+1))
            failures[k-1]+=int(np.sum(rec!=H))
            np.bitwise_or.at(cacheflags[k-1],(v<<k)|ell,(1<<(H&1)).astype(np.uint8))
        count+=n
        if not full and sl.start>0:continue
        kv=np.minimum(data['k'].astype(np.int64),7)
        # Header on the actual larger width with the six controls supplied.
        sim=core.K.Sim(n,hd.cap,seed=sl.start+29)
        sim.set_word(range(20),u);sim.set_word(range(21,28),v)
        sim.set_word(range(28,31),kv);sim.set_word(range(31,37),H&63)
        start=sim.q.copy();sim.run(hd.ops)
        assert np.array_equal(sim.get_word(range(21),True),R)
        assert not sim.q[37:].any()
        sim.run(he_rev);assert np.array_equal(sim.q,start) and not sim.sign.any() and not sim.ang.any()
        ch+=n
        s=core.K.Sim(n,35,seed=sl.start+73)
        s.set_word(range(21),R);s.set_word(range(21,28),v);s.set_word(range(28,31),kv)
        orig=s.q.copy();s.run(b.ops)
        code=s.get_word(range(2,21))^((1<<19)-1)
        ell=code>>13
        h=((1<<22)-d*(2*ell+1)+(1<<6)*d)//(d<<7)
        assert np.array_equal((h<<19)|code,y)
        assert np.array_equal(s.get_word([0,1]),rem&3)
        assert not s.q[31:].any()
        s.run(b_rev);assert np.array_equal(s.q,orig) and not s.sign.any() and not s.ang.any()
        cv+=n
    assert failures[5]==0
    total=898.8125+ar['products']+br['products']+131.5+238.884442596504
    doc=dict(head=ar,body=br,checked=count,header_gate_inputs=ch,body_gate_inputs=cv,
      nearest_mismatches=failures,ambiguous_Y19=[int(np.sum(f==3))for f in cacheflags],
      head_degree=degree_hi(hist),conditional_budget_for_all_omissions=58000/35-total,
      omissions=['H generation and restoration','stream controls in 35 wires','END reconstruction and phase debts','wiring for idle U0 in centered layout'],
      actual_kmb=False)
    print(doc,flush=True)
    if full:save('odd.json',doc)
if __name__=='__main__':run('--quick' not in sys.argv)
