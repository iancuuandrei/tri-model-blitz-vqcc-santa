# SPDX-License-Identifier: Apache-2.0
"""Independent deformed norm replay of both frontiers, packet bytes and root/mask commutation."""
from fixtures import HOME,R5,load,save,sys,C,sha,np,psutil
from tower import fixtures,source,COORD,ELEM
import time,hashlib,runpy
sys.path.insert(0,str(HOME/'synthesis'))
local=runpy.run_path(str(HOME/'synthesis'/'check.py'))
def main():
    fast='--fast' in sys.argv
    x=fixtures(fast)
    if fast:
        x=np.vstack([x[:114],x[2165:2237],x[-80:]])
        a,b,_,_=source(x)
    else:
        info=load(HOME/'receipts'/'tower.json')
        assert info['sha_pairs']==sha(x)
        a=np.load(HOME/'tmp'/'tower6.npy',mmap_mode='r')
        b=np.load(HOME/'tmp'/'tower9.npy',mmap_mode='r')
        assert sha(a)==info['sha_h6'] and sha(b)==info['sha_h9']
    ops=local['gates']()
    lib=C.CDLL(str(HOME/'tmp'/'norm.dll'))
    ref=C.CDLL(str(HOME/'tmp'/'chart.dll'))
    def use(fn,*v):
        fn.argtypes=[C.c_int]+[C.c_void_p]*len(v)
        assert all(z.flags.c_contiguous for z in v)
        rc=fn(len(v[0]),*(z.ctypes.data for z in v))
        assert not rc,(fn,rc)
    n=len(x);step=2048
    hist=np.zeros((2,2,18),np.int64)
    digest={k:hashlib.sha256() for k in ('compact','sample','parent','h6','h9','shift6','shift0')}
    start=time.monotonic()
    for pos in range(0,n,step):
        sl=slice(pos,pos+step);q=x[sl];m=len(q)
        parent=np.empty_like(q);shift=np.empty((m,35),np.uint16)
        use(ref.chart_trial,q,parent,shift,np.empty_like(shift),np.empty((m,17),np.uint16),np.zeros(5,np.int64))
        f=np.empty_like(q);g=np.empty_like(q);pkt=np.empty((m,105),np.uint8)
        use(lib.norm_apply,parent,ELEM,COORD,f,g,pkt,hist[int(pos>=102400)])
        assert np.array_equal(f,a[sl]) and np.array_equal(g,b[sl])
        # Include the 290 rows in the original independent graded.py packet digest.
        idx=np.arange(pos,pos+m)
        chosen=(idx<102400)&(idx%1600==0)|(idx>=102400)&(idx<102626)
        digest['sample'].update(pkt[chosen].tobytes())
        changed=local['trial'](f,ops)
        out=np.empty_like(q)
        use(lib.unmask6,changed,ELEM,out)
        assert np.array_equal(out[:,:35],shift) and np.array_equal(out[:,35:],parent[:,35:])
        for tag,z in [('compact',pkt),('parent',parent),('h6',f),('h9',g),('shift6',changed),('shift0',shift)]:
            digest[tag].update(z.tobytes())
        if pos%16384==0 or pos+m==n:print("VERIFIED direct",pos+m,round(time.monotonic()-start,2),flush=True)
    if fast:return
    tags={k:h.hexdigest() for k,h in digest.items()}
    ar=load(HOME/'synthesis'/'receipt.json')
    mask=load(HOME/'receipts'/'mask.json')
    assert tags['h6']==info['sha_h6'] and tags['h9']==info['sha_h9']
    assert tags['sample']==ar['compact_subset_sha256']
    assert tags['parent']==mask['sha_parent'] and tags['shift0']==mask['masked_sha256']
    assert tags['shift6']==ar['local_h6_mask']['output_sha256']
    assert hist[0,0].tolist()==ar['second_largest_h6_102400_cache_only']
    assert hist[0,0].sum()==102400 and hist[1,0].sum()==n-102400
    save('norm.json',dict(scope="Independent C++ word replay from (N,D) by two deformed norms using direct Hasse values, Newton interpolation and explicit 64/8 element base fields. Both round trips. Only the local h6 mask is a priced gate circuit.",
        weighted=102400,directed=n-102400,sha256=tags,packet_bytes=105,graded_common=290,second_largest_by_pass=hist.tolist(),
        groups_6=int(hist[:,1,:].sum()),groups_9=sum(info['bins'][1]),degree_errors=0,packet_errors=0,restoration_errors=0,local_mask_intertwining_errors=0,
        local_mask_gates_each=ar['local_h6_mask']['ops_each'],h6_mask_Q=876,h6_mask_HMR=0,peak_RSS_bytes=psutil.Process().memory_info().peak_wset))
if __name__=="__main__":main()
