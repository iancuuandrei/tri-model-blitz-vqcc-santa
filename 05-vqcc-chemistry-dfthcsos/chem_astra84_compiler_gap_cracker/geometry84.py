# SPDX-License-Identifier: Apache-2.0
"""Explicit nonuniform 3 by 4 and 2+2+7 charts. No address arithmetic."""
from banks84 import *
from compiler38_77 import _span,_add,_lookup,_solve,_measure_185,_terminal_185,_choose_phi_184,_steer_call,_intersect_spans
def twelve(x,y,k,low=(0,1,9,10),seed=84):
    # Rows 0..10 are full or partial. The impossible fourth value of (a9,a10)
    # removes monomials 12..15 without computing any new selection bits.
    assert low[2:]==(9,10);high=[i for i in range(11) if i not in low]
    def pack_addr(cols):return sum(((np.arange(1473)>>i)&1)<<j for j,i in enumerate(cols))
    h=pack_addr(high);l=pack_addr(low);assert l.max()==11 and len(set(12*h+l))==1473
    assert np.array_equal(gd(x),gd(y))
    d=dbits(x^y);D=np.zeros((128,12,30),'u1');D[h,l]=d
    known=np.zeros((128,12),bool);known[h,l]=True
    assert known[0].all() and known[:,0].all()
    # Additive completion of absent cells.
    X=D^D[:,:1]^D[:1]^D[0,0];X[~known]=0
    for bit in (1,2,4,8):
        ix=np.array([j for j in range(12) if j&bit]);X[:,ix]^=X[:,ix^bit]
    pairs=[];blocks=[]
    for i,cols in enumerate([[1,2,3,4,8],[5,6,7,9,10,11]]):
        Z=X[:,cols];idx,fan=colbasis(Z.reshape(-1,30));A=Z[:,:,idx];m=len(idx)
        try:
            if m*len(cols)<=127 or (k==14 and low[0]==7):raise ValueError('flattening')
            sol,info=solve84(A,list(range(18,1,-1)),seed+i,16,2)
        except ValueError:sol,info=simple(A)
        sol=[(xor(fan,s),a,b,f,g) for s,a,b,f,g in sol]
        matcheck(Z,sol)
        blocks.append(dict(info,cols=cols,W=len(sol)))
        for s,a,b,f,g in sol:pairs.append((s,sum(1<<cols[j] for j in bits(a)),sum(1<<cols[j] for j in bits(b)),f,g))
    # Emit the two low halves concurrently, and stream high products.
    rng=np.random.default_rng(seed)
    base={128:(1<<128)-1,**{u:pack((np.arange(128)>>i)&1) for i,u in enumerate(high)}}
    q=base.copy();H=list(base.values());events=[];anchors=[];scr=list(range(53,128))
    assert len(scr)==75
    def create(a,b,w):
        t=next(i for i in scr if i not in q)
        events.append(('A',a,b,t,len(H)));H.append(w);q[t]=w
    def evict(keep):
        phi=_choose_phi_184(list(q.values()),anchors+keep,list(base.values()),128)
        hits=[i for i,v in q.items() if (v&phi).bit_count()%2]
        t=hits[0];assert min(hits)>=53
        for u in hits[1:]:q[u]^=q[t];events.append(('C',t,u))
        events.append(_measure_185(q,t,128))
    # Permanent quadratic anchors allow a terminal phase proof with only seven high address bits.
    for i,j in [(0,1),(2,3),(4,5),(1,6),(0,3),(2,4),(1,4),(3,5)]:
        a,b=high[i],high[j];v=q[a]&q[b];create(1<<a,1<<b,v);anchors.append(v)
    hi=[pack(v) for v in D[:,0].T];lo=[pack(v) for v in D[0].T]
    T=[tt(i,12) for i in range(12)];rem=pairs[:]
    while rem:
        B=_lookup(q);nxt=[];need=[];hold=[];seen=B.copy()
        for p in rem:
            s,a,b,f,g=p;F=_solve(B,f);G=_solve(B,g)
            if F is not None and G is not None:
                events.append(('P',s,a,b,F,G))
                for j in bits(s):lo[j]^=xor(T,a)&xor(T,b);hi[j]^=f&g
            else:
                nxt.append(p)
                for v in (f,g):
                    if _solve(B,v) is not None:hold.append(v)
                    if _add(seen,v) is None:need.append(v)
        rem=nxt
        if not rem:break
        if len(q)==83:
            keep=_intersect_spans(list(q.values()),list(base.values())+[v for p in rem for v in p[3:]],128)
            evict(hold+keep)
        B=_lookup(q);new=[v for p in rem for v in p[3:] if _solve(B,v) is None]
        assert new
        got=None
        for slack in (6,2,-2,-6,-10):
            nw=max(1,128-2*len(q)+2-slack)
            got=_steer_call(128,q,new[:nw],rng,4000,1,1)
            if got:break
        if not got:got=_steer_call(128,q,new,rng,50000,1,1)
        assert got is not None,(len(q),len(rem),len(new))
        create(*got[:3]);assert len(H)<500
    Z={}
    for i,v in enumerate(H):_add(Z,v,1<<i)
    assert len(Z)==128
    end=_terminal_185(base,q,128);assert end is not None
    hfan=[0]*len(H);lfan=[0]*12;B={}
    for i,v in enumerate(T):_add(B,v,1<<i)
    for j in range(30):
        for i in bits(_solve(Z,hi[j])):hfan[i]|=1<<j
        for i in bits(_solve(B,lo[j])):lfan[i]|=1<<j
    bld=km.InvolutionBuilder();bld.emit_gauge_conjugation()
    def fan(w,s):
        for j in bits(s):
            if w==128:bld.add('X',wire(j))
            else:bld.add('CX',w,wire(j))
    for i,w in enumerate(base):fan(w,hfan[i])
    lw={1<<i:u for i,u in enumerate(low)};prod=[]
    for u in range(1,12):
        if u not in lw:
            a,b=factors(u,lw);w=46+len(prod);prod.append((lw[a],lw[b],w));lw[u]=w
            bld.add('CCX',lw[a],lw[b],w)
        fan(lw[u],lfan[u])
    assert len(prod)==7
    mask=(1<<128)-1
    for typ,*arg in events+end:
        if typ=='A':
            a,b,t,i=arg;bld.emit_product_to_target(list(bits(a&mask)),a>>128,list(bits(b&mask)),b>>128,t);fan(t,hfan[i])
        if typ=='P':
            s,a,b,F,G=arg
            U=list(bits(G&mask))+[lw[i] for i in bits(a)]
            V=list(bits(F&mask))+[lw[i] for i in bits(b)]
            bld.emit_product_fanout_inplace(U,G>>128,V,F>>128,[wire(j) for j in bits(s)])
        if typ=='C':bld.add('CX',*arg)
        if typ=='M':bld.emit_hmr_and_repair(*arg)
    for a,b,w in reversed(prod):bld.emit_hmr_and_repair(w,[(a,b)])
    bld.emit_gauge_conjugation()
    return km.encode_kmb(bld.ops),dict(k=k,mode='M12',lo=7,hi=len(H)-8,W=len(pairs),ccx=bld.ccx_count,hmr=bld.next_bit,
        seed=seed,low_bits=low,high_bits=high,stages=blocks,high_history_rank=len(Z),high_cap=83,anchors=len(anchors),
        fan_weights=[p[0].bit_count() for p in pairs],bank_hist={str(j):int((known.sum(1)==j).sum()) for j in np.unique(known.sum(1))})
G663=[[1,2,3,4,8,12],[5,6,7,13,14,15],[9,10,11]]
def run():
    y,r=table('77')
    for k in (1,14):
        x,z=ends(y,k)
        for label,g in [('2plus2',G663),('3plus1',G87)]:
            tag=f'{label}_{k}'
            if Path('runs/'+tag+'.json').exists():continue
            groups=search(x,z,g,seed=84,bw=12,tries=1)
            save('runs/'+tag+'_planes.json',groups)
            raw,st=assemble(x,z,groups,k,84,True,label=label)
            record(tag,raw,st,x,z)
        for i,low in enumerate([(0,1,9,10),(7,8,9,10)]):
            tag=f'nonuniform_{k}_{i}'
            if Path('runs/'+tag+'.json').exists():continue
            raw,st=twelve(x,z,k,low);record(tag,raw,st,x,z)
    print(rss())
if __name__=='__main__':run()


