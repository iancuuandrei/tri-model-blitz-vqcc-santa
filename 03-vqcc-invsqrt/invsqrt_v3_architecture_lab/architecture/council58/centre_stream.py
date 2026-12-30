# SPDX-License-Identifier: Apache-2.0
"""A single Gray digit on the 21-bit quotient projection. Test the
arithmetic and inverse within 35 wires. Explicit interface for the missing
XOR updates, never counted as free in a candidate score.
"""
from centre_odd import *
from centre_bound import grade

def collisions(a,u,v,h):
    # For equal v, progress via subset M changes U by -4096*d*(H&M)
    # modulo 2^21, plus a v-only translation. Demand equal k=0 and low
    # bits on actual x, not just on a superset of theoretical states.
    low=np.full(128,999);high=np.zeros(128,dtype=int)
    np.minimum.at(low,v,h);np.maximum.at(high,v,h)
    assert np.max(high-low)==1
    counts=np.zeros(64,int);wits={}
    for i in np.flatnonzero(high-low):
        ids=np.flatnonzero((v==i)&(a['k']==0))
        left=ids[h[ids]==low[i]];right=ids[h[ids]==high[i]]
        masks=np.arange(64)
        offsets=((high[i]&masks)-(low[i]&masks))*(257+2*i)%512
        for delta in np.unique(offsets):
            if not 0<delta<256:continue
            p,ix,iy=np.intersect1d(u[left]+4096*delta,u[right],return_indices=True)
            if not len(p):continue
            counts[offsets==delta]+=len(p)
            for m in np.flatnonzero(offsets==delta):
                x=int(left[ix[0]]);y=int(right[iy[0]])
                assert ((u[x]-4096*(257+2*i)*(h[x]&m))-(u[y]-4096*(257+2*i)*(h[y]&m)))%(1<<21)==0
                wits[int(m)]=[x+1,y+1]
    assert set(wits)==set(range(1,63))
    return dict(pairs=counts.tolist(),witness_x_xprime=wits,ambiguous_v=int(np.sum(high!=low)))

def table(v,u,h):
    d=257+2*v
    out=[]
    for j in range(5,-2,-1):
        m=64-(2<<j) if j>=0 else 63
        r=(u-192*d-((2*(h&m)-m)*d))&1023
        target=((h>>j)^(h>>(j+1)))&1 if j>=0 else h&1
        counts=[]
        for k in range(11):
            idx=v*(1<<k)+(r>>(10-k));mask=np.zeros((1<<k)*128,np.uint8)
            np.bitwise_or.at(mask,idx,1<<target.astype(np.uint8))
            counts.append(int(np.sum(mask==3)))
        k=counts.index(0)
        idx=v*(1<<k)+(r>>(10-k))
        keys,w=np.unique(idx,return_index=True)
        lut=np.zeros(128<<k,np.uint8)+255
        lut[keys]=target[w]
        assert np.array_equal(lut[idx],target)
        doc=dict(step=j,conflicting_keys=counts,k=k,legal_keys=len(keys))
        if j>=0:
            assert k==1
            g=grade(keys,target[w],1)
            doc['degree_at_least']=max(x['degree'] for x in g if x['independent'])
            doc['products_at_least']=max(x['minimum'] for x in g)
        out.append((doc,lut))
    return out

def blocks():
    # r occupies wires 0..20, v occupies 21..27, k occupies 28..30.
    # Wire 31 is the only streamed bit. The last three are scratch.
    c=core.Tape(35);c.reclaim(range(22,32))
    r=list(range(21));v=list(range(21,28));src=[core.ONE]+v+[core.ONE]
    c.tag('INIT')
    c.cx(19,20)
    core.plus(c,src,r[17:21])
    c.flip(r[19:21]);core.plus(c,src,r[19:21]);c.flip(r[19:21])
    c.x(31)
    for j in range(5,-1,-1):
        c.tag('ROW'+str(j))
        c.x(31);core.row(c,31,src,r[11+j:]);c.x(31)
    return c,[(c.ops[i:z],c.rev(c.ops[i:z]))for (i,_,_),(z,_,_) in zip(c.tags,c.tags[1:]+[(len(c.ops),'',0)])]

def stream():
    a=cache()
    u=a['u'].astype(np.int64)^a['f'];v=a['q'].astype(np.int64)-128
    d=257+2*v;h=(32768+(u>>12))//d
    collision=collisions(a,u,v,h)
    idx=np.unique((v<<9)+((u>>11)&511))
    vv=idx>>9;uu=((idx%512)^256)-256
    tabs=table(vv,uu,(32768+(uu>>1))//(257+2*vv))
    c,ops=blocks()
    assert c.peak==35
    for sl in batches():
        s=core.K.Sim(sl.stop-sl.start,c.cap,seed=sl.start+131)
        s.set_word(range(20),u[sl]);s.set_word(range(21,28),v[sl])
        s.set_word(range(28,31),np.minimum(a['k'][sl],7))
        start=s.q.copy()
        def oracle(i):
            # External reversible XOR, not emitted and not priced.
            row,lut=tabs[i];k=row['k']
            flag=lut[(v[sl]<<k)+s.get_word(range(21-k,21))]
            assert np.max(flag)<2
            s.q[31]^=flag.astype(bool)
        s.run(ops[0][0])
        for i in range(6):
            oracle(i)
            assert np.array_equal(s.q[31],(h[sl]>>(5-i))&1)
            s.run(ops[i+1][0]);assert not s.q[32:].any()
        oracle(6)
        num=(1<<27)+u[sl]-((2*h[sl]+1)*d[sl]<<11)
        assert np.array_equal(s.get_word(range(21),True),num)
        assert not s.q[31:].any()
        oracle(6)
        for i in reversed(range(6)):
            s.run(ops[i+1][1]);oracle(i)
        s.run(ops[0][1])
        assert np.array_equal(start,s.q) and not s.sign.any() and not s.ang.any()
    info=price(c);tot=info['products'];lower=sum(z['products_at_least'] for z,_ in tabs[:-1])
    budget=58000/35-(898.8125+266+131.5+238.884442596504+tot)
    doc=dict(checked=len(a),reachable_high_pairs=len(idx),collisions=collision,
        schedule=[z for z,_ in tabs],arithmetic_only=info,omitted_budget=budget,
        standalone_6_updates_forward_lb=lower,standalone_mirror_both_lb=2*lower,
        excess_if_separate_and_mirrored=2*lower-budget,actual_kmb=False,
        omissions=['six XOR updates and terminal erase are oracle calls in both directions',
        'synthesis of the new END and low idle bit taps, front end integration'],
        bound_scope='Each update computed separately on v and the most significant current residual bit, mirrored explicitly. No sharing, no other inputs.')
    save('stream.json',doc)
    print(info,budget,lower,[z['k']for z,_ in tabs],flush=True)

if __name__=='__main__':stream()
