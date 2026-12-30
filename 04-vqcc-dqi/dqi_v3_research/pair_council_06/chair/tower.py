# SPDX-License-Identifier: Apache-2.0
"""Align numeric low six and low three bits with F64 and F8 without changing input moments."""
from fixtures import HOME,np,sys,psutil,mul,sha,load,save,vmul,C,cohort
from fixtures9 import examples
from labels8 import m8
from tail import power
def build():
    alpha=next(x for x in range(1,4096) if power(x,3)^x^1==0)
    beta=next(x for x in range(1,4096) if power(x,64)==x and power(x,8)!=x)
    gamma=12
    assert power(gamma,64)!=gamma
    basis=[mul(v,power(alpha,j)) for v in (1,beta,gamma,mul(beta,gamma)) for j in range(3)]
    elem=np.zeros(4096,np.uint16)
    for i,x in enumerate(basis):elem[1<<i:2<<i]=elem[:1<<i]^x
    assert len(set(elem))==4096 and np.array_equal(elem>>11,np.arange(4096)>>11)
    coord=np.argsort(elem).astype(np.uint16)
    assert all(power(int(x),64)==x for x in elem[:64])
    assert all(power(int(x),8)==x for x in elem[:8])
    for u in range(8):
        out=coord[vmul(elem,np.full_like(elem,elem[u]))]
        for x,y in enumerate(out):
            assert y==sum(m8(u,(x>>k)&7)<<k for k in (0,3,6,9))
    return basis,coord,elem
BASIS,COORD,ELEM=build()
def ordered(q):
    y=COORD[q[:,:35]]
    ix=np.argsort(y,axis=1)
    return np.hstack([np.take_along_axis(y,ix,axis=1),np.take_along_axis(COORD[q[:,35:]],ix,axis=1)])
def fixtures(fast):
    # The additional exhaustive windows are generated directly in tower coordinates.
    q=ELEM[examples()]
    ix=np.argsort(q[:,:35],axis=1)
    core=cohort(fast)
    edge=[]
    for n in range(36):
        m=35-n
        for seq in [list(range(1,m+1))+list(range(2048,2048+n)),[0]*m+list(range(4096-n,4096))]:
            edge.append(seq+[int(x!=0) for x in seq])
    cut=114 if fast else 102554
    return np.vstack([core[:cut],np.asarray(edge,np.uint16),core[cut:],np.hstack([np.take_along_axis(q[:,:35],ix,axis=1),np.take_along_axis(q[:,35:],ix,axis=1)])])
def source(q):
    lib=C.CDLL(str(HOME/'tmp'/'tower.dll'))
    I=C.c_int;P=C.c_void_p
    lib.startS.argtypes=lib.startD.argtypes=[I,P,P]
    lib.tower_nodes.argtypes=[I]+[P]*8
    packets=np.empty((len(q),107),np.uint8)
    a=np.empty_like(q);b=np.empty_like(q);pop=np.zeros((2,36),np.int64)
    for j in range(0,len(q),12800):
        arr=q[j:j+12800]
        s=np.empty_like(arr);d=np.empty((len(arr),35),np.uint16)
        assert not lib.startS(len(arr),arr.ctypes.data,s.ctypes.data)
        assert not lib.startD(len(arr),s.ctypes.data,d.ctypes.data)
        rc=lib.tower_nodes(len(arr),*(v.ctypes.data for v in (s,d,COORD,ELEM,a[j:],b[j:],pop,packets[j:])))
        assert rc==0,(j,rc)
        print("VERIFIED tower",min(j+12800,len(q)),flush=True)
    for row in pop:assert sum(i*int(z) for i,z in enumerate(row))==len(q)*35
    return a,b,pop,packets
def samples(fast,depth=9):
    q=fixtures(fast)
    if fast:a,b,_,_=source(q);front=a if depth==6 else b
    else:
        info=load(HOME/'receipts'/'tower.json')
        front=np.load(HOME/'tmp'/f'tower{depth}.npy',allow_pickle=False)
        assert sha(q)==info['sha_pairs'] and sha(front)==info[f'sha_h{depth}']
    result=ordered(q)
    return result,front
def run():
    fast="--fast" in sys.argv
    q=fixtures(fast)
    a,b,pop,packets=source(q)
    if fast:return
    assert sha(q[:102440])==load(HOME/'receipts'/'fixtures.json')['sha_common']
    np.save(HOME/'tmp'/'tower6.npy',a,allow_pickle=False)
    np.save(HOME/'tmp'/'tower9.npy',b,allow_pickle=False)
    save('tower.json',dict(scope="Value-only references at depths 6 and 9 from the original moments. Original DQI distribution.",
        weighted=102400,directed=len(q)-102400,sha_pairs=sha(q),sha_common=sha(q[:102440]),
        sha_root_inputs=sha(q[:102626]),sha_root_packets=sha(packets[:102626]),root_cases=102626,
        basis=BASIS,sha_h6=sha(a),sha_h9=sha(b),bins=pop.tolist(),coefficient_storage_bits=840,
        peak_RSS_bytes=psutil.Process().memory_info().peak_wset))
if __name__=="__main__":run()
