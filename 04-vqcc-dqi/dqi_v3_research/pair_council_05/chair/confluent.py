# SPDX-License-Identifier: Apache-2.0
"""Algebraic checks. Never charge the classical rank solver as a circuit."""
import ctypes as C,json,sys,psutil
from anchors import BASE, inputs, directed, sha, np, exp, factors, vmul
def main():
    fast="--fast" in sys.argv
    x=directed() if fast else inputs()
    z=factors()
    w=vmul(z,z)^4
    assert np.all(w)
    weights=set(map(int,w[1:]))
    assert len(weights)==117
    dll=C.CDLL(str(BASE/'tmp'/'confluent.dll'))
    I=C.c_int;P=C.c_void_p
    dll.startS.argtypes=dll.startD.argtypes=[I,P,P]
    dll.one_inverse.argtypes=[I]+[P]*6
    logs=[]
    cosets=[]
    for i in range(117):
        roots=np.sort(exp[1+i+117*np.arange(35)])
        for g in [roots.copy(),np.ones(35,np.uint16)]:
            cosets.append(np.r_[roots,g])
    samples=[("directed",x)] if fast else [("weighted",x[:102400]),("common",x[102400:102440]),("directed",x[102440:])]
    samples.append(("constant_X35",np.asarray(cosets,np.uint16)))
    ref=json.loads((BASE/'receipts'/'anchors.json').read_text())['VERIFIED']['count_by_sample']
    for name,q in samples:
        n=len(q)
        s=np.empty_like(q);rev=np.empty_like(q)
        d=np.empty((n,35),np.uint16);num=np.empty_like(d);norm=np.empty(n,np.uint16)
        assert not dll.startS(n,q.ctypes.data,s.ctypes.data)
        assert not dll.startD(n,s.ctypes.data,d.ctypes.data)
        code=dll.one_inverse(n,*(a.ctypes.data for a in (q,s,d,num,rev,norm)))
        assert code==0,(name,code)
        assert (norm!=0).all() and np.array_equal(rev,s)
        row=next(row for row in ref if row['sample']==name)
        assert sha(s)==row["moments_sha256"] and sha(d)==row["locator_sha256"] and sha(q)==row["pair_sha256"]
        logs.append(dict(sample=name,n=n,numerator_sha256=sha(num),norm_sha256=sha(norm),input_sha256=sha(s),mismatches=0))
        print("VERIFIED",name,n,flush=True)
        del s,rev,d,num,norm
    if fast:return
    r=dict(scope="classical values only. One reciprocal in K4 for the two parity streams, w=(x^35+2)^2.",
        cohorts=logs,rank_or_denominator_errors=0,restoration_errors=0,weights_nonzero_on_all_4096_labels=True,
        peak_RSS_bytes=psutil.Process().memory_info().peak_wset)
    (BASE/"receipts"/"confluent.json").write_text(json.dumps(dict(VERIFIED=r),indent=2)+"\n",encoding="utf-8")
if __name__=="__main__":main()
