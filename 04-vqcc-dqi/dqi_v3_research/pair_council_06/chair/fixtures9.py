# SPDX-License-Identifier: Apache-2.0
"""All positive local subsets, isolated and embedded at all feasible offsets."""
from fixtures import HOME,cohort,sha,np,C,load,save,sys,psutil
def examples():
    rows=[]
    def add(seq):
        xs=sorted(seq)
        assert len(xs)<=35 and len(set(xs))==len(xs)
        vals=[1+(v*2747+t*499)%4095 for t,v in enumerate(xs)]
        rows.append([0]*(35-len(xs))+xs+[0]*(35-len(xs))+vals)
    for mask in range(1,256):
        roots=[2048+i for i in range(8) if mask>>i & 1]
        for j in range(36-len(roots)):
            add(list(range(101,101+j))+roots+list(range(3900,3900+35-j-len(roots))))
    for mask in range(128):
        roots=[i+1 for i in range(7) if mask>>i & 1]
        for j in range(36-len(roots)):add(roots+list(range(400,400+j)))
    return np.array(rows,dtype=np.uint16)
def source9(x):
    lib=C.CDLL(str(HOME/'tmp'/'frontier.dll'))
    I=C.c_int;P=C.c_void_p
    lib.startS.argtypes=lib.startD.argtypes=[I,P,P]
    lib.nodes9.argtypes=[I]+[P]*4
    a=np.empty_like(x);pop=np.zeros(36,np.int64)
    for j in range(0,len(x),12800):
        q=x[j:j+12800]
        s=np.empty_like(q);d=np.empty((len(q),35),np.uint16)
        assert not lib.startS(len(q),q.ctypes.data,s.ctypes.data)
        assert not lib.startD(len(q),s.ctypes.data,d.ctypes.data)
        assert not lib.nodes9(len(q),*(v.ctypes.data for v in (s,d,a[j:],pop)))
        print("VERIFIED R5 depth 9",min(j+12800,len(x)),flush=True)
    assert sum(i*int(z) for i,z in enumerate(pop))==len(x)*35
    return a
def inputs9(fast):
    return np.vstack([cohort(fast),examples()])
def read9(fast):
    x=inputs9(fast)
    if fast:return x,source9(x)
    f=load(HOME/'receipts'/'fixtures9.json')
    a=np.load(HOME/'tmp'/'h9.npy',allow_pickle=False)
    assert sha(x)==f['sha_pairs'] and sha(a)==f["sha_h9"]
    return x,a
def run():
    fast="--fast" in sys.argv
    x=inputs9(fast);a=source9(x)
    if fast:return
    assert sha(x[:102440])==load(HOME/'receipts'/'fixtures.json')['sha_common']
    np.save(HOME/'tmp'/'h9.npy',a,allow_pickle=False)
    save('fixtures9.json',dict(scope="Value-only reference from S using R5 polynomial nodes, translated and projected after reading depth 9.",
        weighted=102400,directed=len(x)-102400,sha_pairs=sha(x),sha_h9=sha(a),peak_RSS_bytes=psutil.Process().memory_info().peak_wset))
if __name__=="__main__":run()
