from synth import *
from grid import csvsave
from functools import lru_cache
@lru_cache(None)
def b28_delta(J):
    n=1840;k=13 if J==5 else 11
    z=np.load('inputs/B28_ref.npz');q=z['angle_words'];e=z['tree_edges']
    out=[]
    # Price the sign propagation at the destination bank of every candidate.
    for row in high_label(115,J):
        w=q.astype('i8');s=np.zeros((n,76),dtype='i8')
        for i in range(74,J*(k-1)-1,-1):
            p,c=e[i];a=w[:,i]*(1-2*(s[:,p]^s[:,c]))%128
            flip=(a>>6)^((a>>5)&1)^row[i%J]
            w[:,i]=a^(flip<<6);s[:,p]^=flip
        out.append(payload(w[:,J*(k-1):J*k])^payload(w[:,J*k:J*(k+1)]))
    return np.array(out,dtype='u8')
def layout(n,J,m,count,size,seed=790,tries=18):
    assert count*size<=13 and size in (4,6,8)
    prev,cur,G,d=fixture(n,J,m,16)
    delta=np.ascontiguousarray(payload(prev)^payload(cur),dtype='u4')
    if n==1840:delta=np.ascontiguousarray(b28_delta(J) & ((1<<m)-1),dtype='u4')
    order=np.zeros(n,'i4')
    p=ct.CDLL(str(HERE/'pack.dll')).layout
    p.argtypes=[ct.c_int]*7+[ct.c_void_p]*2;p.restype=ct.c_int
    width=127 if n!=1840 else 63
    err=p(n,width,m,count,size,seed,tries,delta.ctypes.data,order.ctypes.data)
    if err:return None
    ids=np.arange(n);grp=lambda a:np.maximum(0,(a-76)//width+1)
    assert np.array_equal(np.sort(order),ids) and np.array_equal(grp(order),grp(ids))
    data=fixture(n,J,m,16,order=order)
    a,b,G,d=data
    placed=delta[order] if n!=1840 else delta[np.arange(n)//16,order]
    assert np.array_equal(placed,payload(a)^payload(b))
    for k in range(count):
        assert not np.bitwise_xor.reduce(placed[:n//16*16].reshape(-1,16)[:,3+k*size:3+(k+1)*size],axis=1).any()
    return data,order
def run():
    rows=[];t=time.perf_counter()
    for n in [1219,1346,1473,1840]:
        for J in [5,6]:
            for m in range(14,31,2):
                configs=[(3,4),(2,6),(1,8)] if m<=14 else ([(2,6),(1,8)] if m<=20 else [(1,8)])
                for count,size in configs:
                    res=layout(n,J,m,count,size,tries=7 if m<=20 else 2)
                    if res is None:
                        print('miss',n,J,m,count,size,flush=True);continue
                    data,order=res
                    f=f'circuits/packed_{n}_{J}_{m}_{count}'
                    np.save(f+'_order.npy',order)
                    o=compile_one(data,16,use_dead=False,path=f if m==14 or (n==1219 and m==16) else None)
                    o.update(peels=count,groupsize=size,L=15-count)
                    o.setdefault('gate_sha256','')
                    assert o['writes']<=math.ceil(m*(15-count)/2)
                    rows.append(o);csvsave('results/packed.csv',rows)
                    print(n,J,m,count,o['ccx'],o['writes'],o['nq'],round(time.perf_counter()-t,1),flush=True)
                    if n!=1219 or J!=5 or m>14:break
    save('results/pack.json',dict(peak_rss=check(),seconds=time.perf_counter()-t,count=len(rows)))
if __name__=='__main__':run()
