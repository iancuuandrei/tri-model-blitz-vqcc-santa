# SPDX-License-Identifier: Apache-2.0
"""Word-level independent extension of synthesis/algebra.py, on the full common population."""
from common import *
def main():
    fast="--fast" in sys.argv
    w=dll('stairs')
    if fast:
        x=inp(True)
        s=np.empty_like(x);call(w.startS,x,s)
        ref=np.empty_like(x)
        call(w.project7,s,ELEM,COORD,ref,np.empty_like(s),np.empty((len(x),139),np.uint16),np.zeros(84,np.int64))
    else:
        s=np.load(HOME/'tmp'/'moments.npy',mmap_mode='r')
        ref=get_tower_ref()
        q=load(HOME/'receipts'/'pencil.json')
        assert sha(s)==q['sha_input'] and sha(ref)==q['sha_h9']
    digest=hashlib.sha256()
    stats=np.zeros((2,350),np.int64)
    t=time.monotonic()
    for pos in range(0,len(s),2048):
        u=s[pos:pos+2048]
        out=np.empty_like(u,subok=False);back=np.empty_like(out)
        call(w.stairs7,u,ELEM,COORD,out,back,stats[int(pos>=102400)])
        assert np.array_equal(out,ref[pos:pos+len(u)]) and np.array_equal(mixed(back,True),u)
        digest.update(out.tobytes())
        if pos%16384==0:print("VERIFIED stairs",pos+len(u),round(time.monotonic()-t,1),flush=True)
    assert digest.hexdigest()==sha(ref)
    def freq(a):return {str(i):int(x) for i,x in enumerate(a) if x}
    hist=[]
    for i,a in enumerate(stats):
        assert a[:44].sum()==a[44:80].sum()==a[80:340].sum()
        if not fast:
            h=q['hist'][i]
            assert a[:44].sum()==h['shots'] and a[341:349].tolist()==h['groups_by_real_degree']
            assert a[349]==h['groups_with_zero_sum']
        hist.append(dict(samples=int(a[:44].sum()),tests=freq(a[:44]),missing_scalars=freq(a[44:80]),
             extended_moments=freq(a[80:340]),groups=a[341:349].tolist(),zero_sums=int(a[349])))
    print("VERIFIED stairs",len(s),[h['tests'] for h in hist],flush=True)
    if fast:return
    write('stairs',dict(VERIFIED=dict(scope="Classical S to h9 from square-root duals, first dependencies G and R, k scalar coordinates and inverse. CPU pivoting, extension, interpolation, label scan, no circuit claim.",
        weighted=102400,directed=len(s)-102400,hist=hist,sha_input=sha(s),sha_h9=digest.hexdigest(),max_tests=43,max_missing_scalars=26,
        value_errors=0,restoration_errors=0,peak_RSS_bytes=peak()),PROJECTED=dict(full_T=None,full_Q=None,build=False)))
if __name__=="__main__":main()
