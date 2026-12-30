# SPDX-License-Identifier: Apache-2.0
"""Reuse one depth-9 packet for the 14 explicit AB prefix pairs without querying labels."""
from anchors import BASE,inputs,directed,sha,np,sys,C,json
import runpy,psutil
def main():
    fast="--fast" in sys.argv
    astra=runpy.run_path(str(BASE/'synthesis'/'check.py'))
    T=astra['build_table']()
    assert T.flags.c_contiguous
    dec=astra['test_decode'](T)
    assert dec['pairs']==131328 and dec['errors']==0
    a,b=np.triu_indices(512)
    # A verification table only. Circuit costs are not assigned to a data-dependent lookup.
    key=(a^b)*512+T[a,b]
    pairs=np.full(512*512,-1,dtype=np.int32)
    pairs[key]=a*512+b
    assert np.count_nonzero(pairs>=0)==131328
    data=directed() if fast else inputs()
    w=C.CDLL(str(BASE/'tmp'/'tree_witt.dll'))
    I=C.c_int;P=C.c_void_p
    w.startS.argtypes=w.startD.argtypes=[I,P,P]
    w.degree_witt.argtypes=[I]+[P]*5
    logs=[]
    samples=[('directed',data)] if fast else [('weighted',data[:102400]),('directed',data[102400:])]
    for name,q in samples:
        n=len(q)
        s=np.empty_like(q);d=np.empty((n,35),np.uint16)
        assert not w.startS(n,q.ctypes.data,s.ctypes.data)
        assert not w.startD(n,s.ctypes.data,d.ctypes.data)
        stats=np.zeros(14,np.int64);out=np.empty((n,28),np.uint16)
        assert not w.degree_witt(n,s.ctypes.data,d.ctypes.data,T.ctypes.data,out.ctypes.data,stats.ctypes.data)
        prefix=q[:,:28]>>3
        k=out[:,::2].astype(np.int32)*512+out[:,1::2]
        original=prefix[:,::2].astype(np.int32)*512+prefix[:,1::2]
        assert np.array_equal(pairs[k],original)
        assert np.array_equal(np.count_nonzero(prefix[:,::2]==prefix[:,1::2],axis=0),stats)
        print('VERIFIED tree and Witt',name,n,14*n,int(stats.sum()),flush=True)
        logs.append(dict(name=name,n=n,prefix_pairs=n*14,equal_prefixes_by_level=stats.tolist(),input_sha256=sha(q),gamma_sha256=sha(out)))
        del k,original,prefix,s,d,out
    if fast:return
    tree=json.loads((BASE/'receipts'/'tree.json').read_text())['VERIFIED']['samples']
    assert [r['input_sha256'] for r in logs]==[t['pair_sha256'] for t in tree]
    v=dict(scope='Classical values and inverse Witt additions only. One 851-bit depth-nine packet per lane. No extraction of labels from reference arrays by the transfer.',
        decoder_cases=dec['pairs'],samples=logs,errors=0,reverse_errors=0,peak_RSS_bytes=psutil.Process().memory_info().peak_wset)
    (BASE/'receipts'/'tree_witt.json').write_text(json.dumps(dict(VERIFIED=v,PROJECTED=dict(T=None,Q=None,build=False)),indent=2)+'\n',encoding='utf-8')
if __name__=="__main__":main()
