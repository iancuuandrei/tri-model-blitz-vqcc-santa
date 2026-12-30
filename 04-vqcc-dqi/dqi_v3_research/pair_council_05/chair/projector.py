# SPDX-License-Identifier: Apache-2.0
"""Single-window test of a masked numerator. Assertions do not implement a quantum selector."""
from anchors import BASE,inputs,directed,sha,np,sys,C,json
import psutil
def check():
    fast="--fast" in sys.argv
    data=directed() if fast else inputs()
    w=C.CDLL(str(BASE/'tmp'/'projector.dll'))
    I=C.c_int;P=C.c_void_p
    w.startS.argtypes=[I,P,P]
    w.toN.argtypes=[I,P,P,P]
    w.project_one.argtypes=[I]+[P]*5
    rows=[]
    common=[("directed",data)] if fast else [('weighted',data[:102400]),('directed',data[102400:])]
    for label,q in common:
        n=len(q)
        d=np.empty((n,35),np.uint16);num=np.empty_like(d);s=np.empty_like(q)
        assert not w.startS(n,q.ctypes.data,s.ctypes.data)
        assert not w.toN(n,s.ctypes.data,d.ctypes.data,num.ctypes.data)
        stat=np.zeros(12,np.int64);out=np.empty((n,8),np.uint16)
        status=w.project_one(n,*(t.ctypes.data for t in (q,d,num,stat,out)))
        assert status==0,status
        assert sum(stat[:4])==n and stat[5]+stat[6]==stat[3]
        assert stat[9]+stat[10]+stat[11]==n
        assert stat[9]==stat[4]
        assert np.array_equal(out[:,6],np.minimum(3,((q[:,:35]>0)&(q[:,:35]<256)).sum(1)))
        row=dict(sample=label,n=n,counts_0_1_2_above=stat[:4].tolist(),plain_mask_not_idempotent=int(stat[4]),
            weighted_mask_errors=0,cofactor_identity_errors=0,rank_classification_errors=0,
            above_two_with_nonzero_delta=int(stat[5]),above_two_with_zero_delta=int(stat[6]),
            both_nonzero_selected_at_k35=int(stat[7]),full_k35=int(stat[10]),one_nonzero_selected_at_k34=int(stat[8]),k34=int(stat[11]),
            two_padding=int(stat[9]),input_sha256=sha(q),output_sha256=sha(out))
        rows.append(row);print("VERIFIED projector",label,stat.tolist(),flush=True)
    if fast:return
    assert sha(data[:102440])==json.loads((BASE/'receipts'/'numerator_chain.json').read_text())['VERIFIED']['pair_sha256']
    info=dict(scope='Classical values only. Single 0..255 mask, real positions only, weight (x^35+2)(x^35+4). No quantum width or T claim.',
        rows=rows,peak_RSS_bytes=psutil.Process().memory_info().peak_wset)
    (BASE/'receipts'/'projector.json').write_text(json.dumps(dict(VERIFIED=info),indent=2)+'\n',encoding='utf-8')
if __name__=="__main__":check()
