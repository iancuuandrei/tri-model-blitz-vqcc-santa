# SPDX-License-Identifier: Apache-2.0
"""Double-ended evidence. R5 h1 packets from the full split, and h9 packets after phase return."""
from fixtures import HOME,R5,load,save,sys,sha,C,np,psutil
from tower import fixtures,source,COORD,ELEM,ordered
def run():
    fast='--fast' in sys.argv
    lib=C.CDLL(str(HOME/'tmp'/'restore.dll'))
    I=C.c_int;P=C.c_void_p
    lib.restore9.argtypes=[I]+[P]*7
    lib.startS.argtypes=[I,P,P]
    if fast:
        x=fixtures(True)[:320].copy()
        a,z,pop,packets=source(x)
    else:
        f=load(HOME/'receipts'/'tower.json')
        x=fixtures(False);a=np.load(HOME/'tmp'/'tower6.npy',allow_pickle=False)
        z=np.load(HOME/'tmp'/'tower9.npy',allow_pickle=False)
        assert f["sha_pairs"]==sha(x) and f['sha_h6']==sha(a) and f['sha_h9']==sha(z)
        tail=load(HOME/'receipts'/'roll.json')['rows'][1]
        assert tail["sha_frontier"]==sha(z) and tail["sha_leaves"]==sha(ordered(x))
        assert f["basis"]==ELEM[1<<np.arange(12)].tolist()
    n=len(z)
    restored=np.empty_like(z);parent=np.empty_like(z)
    out=np.empty((n,107),np.uint8)
    for i in range(0,n,4096):
        sl=slice(i,i+4096);v=np.empty_like(a[sl]);ref=np.empty_like(v)
        rc=lib.restore9(len(v),*(t.ctypes.data for t in (z[sl],COORD,ELEM,v,parent[sl],restored[sl],out[sl])))
        assert rc==0,(i,rc)
        assert np.array_equal(v,a[sl])
        assert not lib.startS(len(v),x[sl].ctypes.data,ref.ctypes.data)
        assert np.array_equal(restored[sl],ref)
        if i%32768==0:print("VERIFIED reconstruction",min(n,i+4096),flush=True)
    if fast:
        assert np.array_equal(out,packets)
        return
    r=load(HOME/'receipts'/'root_join.json')
    h=load(R5/'receipts'/'linked_H.json')
    co=load(HOME/'receipts'/'end_tower.json')
    assert co['tower_basis'] and co['ledger']['T']==65381 and co['sha_common']==h['pair_sha256']==sha(x[:102440])
    assert co['ledger']['down_sha256']==tail['forward']['ledger_sha256']
    assert co['ledger']['up_sha256']==tail['inverse']['ledger_sha256']
    assert r['sha_parent']==sha(parent[:102626]) and r['sha_pairs']==sha(x[:102626])
    assert r['sha_packet']==f['sha_root_packets']==sha(out[:102626])
    assert h['numerator_sha256']==sha(parent[:102440,:35])
    assert h['locator_sha256']==sha(parent[:102440,35:])
    assert h['initial_sha256']==sha(restored[:102440])
    info=dict(scope='Classical reconstruction only from the actual local h9 words. Hash joins to separate physical circuits at h1 and h9. No timing or qubit claim for h2..9.',
        weighted=102400,directed=n-102400,root_common=102626,phase_common=102440,word_errors=0,payload_errors=0,
        sha_common=sha(x[:102440]),sha_h1=r['sha_packet'],sha_h6=sha(a),sha_h9=sha(z),sha_moments=sha(restored),
        peak_RSS_bytes=psutil.Process().memory_info().peak_wset)
    save('restore.json',info)
    print("VERIFIED joined",n,info["sha_h1"],flush=True)
if __name__=="__main__":run()
