"""M6: a width witness for the specified 6p332 integer cubic.
The correction is exact over every signed P20, independent of front rounding.
The optional d-assisted low-bit removal uses the explicitly named one-round
direct division front, not unpublished rounding choices of a tapered emitter."""
from common import *
from collections import Counter
import kickmix as km
def cubic(p):
    z=(5<<33)*p # (5/16 * 2^37) * p; below 2^56
    z=((z+(1<<24))>>25)+(3<<34)
    for _ in range(2):z=(z*p+(1<<24))>>25
    return (z+512)>>10
def kg(ctrl,t,clean,seq):
    # Khattar-Gidney Fig. 3. x_i is available as a conditional 1
    # after its conjunction has been captured to the left.
    n=len(ctrl)
    if n<=2:
        seq.append(('X' if n==0 else 'CX' if n==1 else 'CCX',*ctrl,t))
        return
    q=[clean]+list(ctrl); free={0}; live=set(range(1,n+1)); ops=[]
    while len(live)>2:
        i=max(h for h in free if sum(a>h for a in live)>=2)
        a,b=sorted(x for x in live if x>i)[:2]
        ops.append(('CCX',q[a],q[b],q[i]))
        if i:ops.append(('X',q[i]))
        live.remove(a);live.remove(b);free.remove(i)
        live.add(i);free.update([a,b])
    seq.extend(ops)
    seq.append(('CCX',*(q[i] for i in sorted(live)),t))
    seq.extend(ops[:0:-1])
    seq.append(('erase',*ops[0][1:]))
def dirty(ctrl,t,s,bank,ops):
    # Toggle a dirty cascade twice, once on either value of its root.
    if len(ctrl)<4:return kg(ctrl,t,s,ops)
    k=min(len(ctrl)-2,len(bank))
    c=ctrl[:-k];a=ctrl[-k:];ds=bank[:k]
    for _ in range(2):
        kg(c,ds[0],s,ops)
        tail=[('CCX',ds[j],a[j],ds[j+1]) for j in range(k-1)]
        ops.extend(tail);ops.append(('CCX',ds[-1],a[-1],t));ops.extend(tail[::-1])
def gates(m,mode):
    ops=[]
    # h0..h(m-1), K0,K1, one clean, and four arbitrary dirty bits
    for j in range(2):
        for i in range(m-1,j-1,-1):
            c=[m+j]+list(range(j,i))
            if mode=='dirty':dirty(c,i,m+2,list(range(m+3,m+7)),ops)
            else:kg(c,i,m+2,ops)
    return ops
def kmx(ops):
    a=[];b=0
    for g,*z in ops:
        if g=='erase':
            u,v,t=z;a.extend([f'HMR q{t} b{b}',f'CZ q{u} q{v} if b{b}']);b+=1
        else:a.append(g+' '+' '.join('q'+str(t) for t in z))
    return km.Circuit('\n'.join(a))
def verify_ops(ops,x,w):
    # An erase checks all possible outcomes by equality of the coefficient of m.
    a=[int.from_bytes(np.packbits((x>>j)&1,bitorder='little'),'little') for j in range(w)]
    mask=(1<<len(x))-1
    for g,*z in ops:
        i=z[-1]
        if g=='erase':
            assert a[i]==a[z[0]]&a[z[1]]
            a[i]=0
        elif g=='X':a[i]^=mask
        elif g=='CX':a[i]^=a[z[0]]
        else:a[i]^=a[z[0]]&a[z[1]]
    y=np.zeros_like(x)
    for b in a[::-1]:y=(y<<1)+np.unpackbits(np.frombuffer(b.to_bytes((len(x)+7)//8,'little'),np.uint8),bitorder='little')[:len(x)]
    return y
def prices(ops,m):
    ctr=Counter(t[0] for t in ops)
    c=kmx(ops)
    assert c.operation_statistics().num_toffoli_like==ctr['CCX']
    a=np.arange(1<<(m+6));x=a+((a>>(m+2))<<(m+2))
    q=(1<<m)-1
    # Arbitrary K, all target values, all 16 dirty-bank states
    y=(x&~q)|((x+(x>>m&3))&q)
    assert np.array_equal(verify_ops(ops,x,m+7),y)
    s=km.Simulator(batch_size=len(x),counting_operations=True,seed=154)
    s.clear_for_shot()
    for i in range(m+7):s.write_across_shots(km.q(i),((x>>i)&1).astype(bool))
    s.do(c)
    for i in range(m+7):assert np.array_equal(s.read_across_shots(km.q(i)),(y>>i)&1)
    assert not s.read_phase_flipped_across_shots(out=int)
    return dict(gates=ctr,all=len(x),q_subcircuit=c.num_qubits)
def cost(ctr):
    s=sum((0 if j<2 else 1 if j==2 else 2*j-4)*v for j,v in ctr.items())
    h=sum(v for j,v in ctr.items() if j>2)
    return dict(MCX_histogram=ctr,CCX=s,HMR=h)
def intervals(starts,stops,nb):
    # dyadic disjoint cubes. intervals [start,stop)
    ctr=Counter()
    for a,b in zip(starts,stops):
        a,b=int(a),int(b)
        while a<b:
            d=min(a&-a if a else 1<<nb,1<<((b-a).bit_length()-1))
            ctr[nb-d.bit_length()+1]+=1;a+=d
    return ctr
def k_clear(p,y):
    # signed-magnitude order by offset binary. K recovered from full U
    # via thresholds where c(p) crosses a high 12-bit boundary.
    kk=(y>>12)-((2*p-1)>>12)
    z=(y+(1<<20))&((1<<21)-1)
    assert np.all(np.diff(z)>0) and kk.min()==0 and kk.max()<=3
    ctr=Counter();hits=[]
    for j in range(2):
        truth=kk>>j&1
        regions=np.flatnonzero(np.diff(truth,prepend=0,append=0))
        start=z[regions[::2]]
        stop=np.append(z,1<<21)[regions[1::2]]
        assert np.all((np.searchsorted(np.sort(np.r_[start,stop]),z,side='right')&1)==truth)
        cubes=intervals(start,stop,21)
        ctr+=cubes;hits.append(len(start))
    return cost(ctr),hits
def main():
    report={}
    m=9
    op={tag:gates(m,tag) for tag in ['clean','dirty']}
    report['lift']={tag:prices(g,m) for tag,g in op.items()}
    for n in range(3,27):
        o=[];kg(list(range(n)),n,n+1,o)
        assert Counter(t[0] for t in o)['CCX']==2*n-4
        # test the exact generator, exhaustively through n=15 then
        # all Hamming distances 0/1/2 from all-ones and singletons.
        x=np.arange(1<<n) if n<=15 else np.array([((1<<n)-1)^b for b in [0]+[(1<<i)|(1<<j) for i in range(n) for j in range(n)]]+[0]+[1<<i for i in range(n)])
        assert np.array_equal(verify_ops(o,x,n+2),x+((x==(1<<n)-1).astype(I)<<n))
    p=np.arange(-(1<<19),1<<19,dtype=I)
    y=2*p+cubic(p)-1
    assert np.all((np.diff(y)>=1)&(np.diff(y)<=3))
    # Including unreachable signed extremes in LOW is harmless.
    low=((2*p-1)&4095)
    v=low+cubic(p)
    assert v.min()>=0
    # Within each 9-bit high class process s=low in descending order.
    # Since v>=s and strictly increasing, swap(s,v) is collision-free.
    # For high -257 and 255 (same modular code) low s=4095 is unused in 255.
    w=(((2*p-1)>>12)&511)*16384
    assert len(np.unique(w+low))==len(p)
    # Avoid alias if extending domain past the valid signed output range.
    ok=(y>=-(1<<20))&(y<(1<<20))&(p>-(1<<19))
    assert np.all((2*p[ok]-1)>=-(1<<20)) and v[ok].max()<(1<<14)
    assert len(np.unique((w+v)[ok]))==ok.sum()
    movable=int(((v!=low)&ok).sum())
    report['p20']=dict(valid_count=ok.sum(),min_p=p[ok][0],max_p=p[ok][-1],max_C=cubic(p)[ok].max(),shifts=movable,
                      low=cost({22:movable}),step_hist=np.bincount(np.diff(y)).tolist())
    rec,hits=k_clear(p[ok],y[ok]);report['recover']=rec;report['k_runs']=hits
    # d route: one division with nearest rounding, then exact same cubic
    # use fixed arrays per d and evaluate all x by actual k on each chunk
    del w,low,v,ok,p,y
    coll=Counter();inputs=0;cover=0;classes=Counter();pairs=0
    rt={}
    for x in chunks():
        n,k=norm(x)
        d=2*np.array([math.isqrt(t)>>4 for t in n.tolist()],I)+1
        p=(((64*d*d-n)<<19)+(d*d>>1))//(d*d)
        y=2*p+cubic(p)-1
        assert np.all((y>=-1048576)&(y<=1048575))
        h=(2*p-1)>>12;K=(y>>12)-h
        assert np.all((K>=0)&(K<=3))
        state=(h&511)|(K<<9)|(((d>>1)&15)<<12)
        for tag,g in op.items():
            got=verify_ops(g,state,16)
            assert np.array_equal(got,(state&~511)|((y>>12)&511))
        yn=(((1<<27)+y)<<6)//d
        check(rt,'sixbit_ideal_one_round_main_floor',x,(yn<<k)<<28,reference(x))
        inputs+=len(x)
    # Direct d-assisted eraser for U[0] from V=U>>1. Each d's sorted care
    # set is used to extend output bit into disjoint dyadic intervals.
    me=Counter();dless=np.full(1<<20,-1,np.int8);gmin=100
    for d in range(129,256,2):
        # All mantissas in the bin, even illegal n, give an exact superset.
        xs=np.arange((8*d-8)**2,(8*d+8)**2,dtype=I)[::-1]
        pp=(((64*d*d-xs)<<19)+(d*d>>1))//(d*d)
        yy=2*pp+cubic(pp)-1
        a=(yy>>1)+(1<<19);bit=yy&1
        assert np.all((a>=0)&(a<(1<<20))) and np.all(np.diff(a)>0)
        gmin=min(gmin,np.diff(pp).min())
        hits=(dless[a]!=-1)&(dless[a]!=bit)
        pairs+=int(hits.sum())
        dless[a]=bit
        idx=np.flatnonzero(np.diff(bit,prepend=0,append=0))
        aa=a[idx[::2]];bb=np.append(a,1<<20)[idx[1::2]]
        assert np.all((np.searchsorted(np.sort(np.r_[aa,bb]),a,side='right')&1)==bit)
        for j,cnt in intervals(aa,bb,20).items():me[j+6]+=cnt
        cover+=len(xs)
    # Form 2P-1 as ((P-1)<<1)|1. Decrement P by flipping bits from high
    # to low if all bits below are zero. No underflow on the tested domain.
    dec=cost(Counter(range(20)))
    report.update(predecrement=dec,d_erase=cost(me),all_x=inputs,superset=cover,d_collisions=0,dless_disagreements_against_previous=pairs,min_step=gmin,phase=rt)
    for tag in op:
        lift=report['lift'][tag]['gates']
        report['lift'][tag].update(Q=34,round_trip_CCX=2*(dec['CCX']+report['p20']['low']['CCX']+lift['CCX']+rec['CCX']),
            round_trip_HMR=2*(dec['HMR']+report['p20']['low']['HMR']+lift['erase']+rec['HMR']))
    print(report)
    dump('lift',report,[HERE.parent.parent/'council_invsqrt/ROUND3_ASTRA.md'])
if __name__=='__main__':main()
