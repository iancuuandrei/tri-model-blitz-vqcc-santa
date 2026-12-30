# SPDX-License-Identifier: Apache-2.0
"""Two fixed extension fields, a rank identity and exact inverse on the public DQI cohort."""
from pathlib import Path
import sys,json,ctypes as C,hashlib
import numpy as np
BASE=Path(__file__).resolve().parents[1]
R4=BASE.parent/'pair_council_04'
R3=BASE.parent/'pair_council_03'
R2=BASE.parent/'pair_council_02'
sys.path.insert(0,str(R3/'chair'))
from dual import inputs,directed,sha
from check import exp,vmul
def lib():
    dll=C.CDLL(str(BASE/'tmp'/'anchors.dll'))
    I=C.c_int;P=C.c_void_p
    dll.startS.argtypes=[I,P,P]
    dll.startD.argtypes=[I,P,P]
    dll.anchor_trial.argtypes=[I]+[P]*8
    return dll
def factors():
    # Powers of the primitive element include an extra 0 in slot 0.
    z=np.zeros(4096,np.uint16)
    j=np.arange(4095,dtype=np.int32)
    z[exp[1:]]=exp[1+(35*j)%4095]
    assert len(set(z[1:]))==117
    assert (z!=2).all() and (z!=4).all()
    return z
def trials():
    dll=lib();quick="--fast" in sys.argv
    x=directed() if quick else inputs()
    laws=[("directed",x)] if quick else [("weighted",x[:102400]),("common",x[102400:102440]),("directed",x[102440:])]
    # All cosets of the multiplicative subgroup of size 35, with two amplitude choices.
    groups=[]
    for i in range(117):
        roots=np.sort(exp[1+i+117*np.arange(35)])
        g=roots.copy()
        groups.extend([np.r_[roots,g],np.r_[roots,np.ones(35,np.uint16)]])
    laws.append(("constant_X35",np.asarray(groups,dtype=np.uint16)))
    reports=[]
    for name,q in laws:
        n=len(q)
        d=np.empty((n,35),np.uint16)
        u=np.empty_like(d);v=np.empty_like(d);s=np.empty_like(q);rev=np.empty_like(s)
        norms=np.empty((n,2),np.uint16)
        stats=np.zeros(15,np.int64)
        assert not dll.startS(n,q.ctypes.data,s.ctypes.data)
        assert not dll.startD(n,s.ctypes.data,d.ctypes.data)
        rc=dll.anchor_trial(n,*(p.ctypes.data for p in (q,s,d,u,v,rev,norms,stats)))
        assert rc==0,(rc,name,int(stats[14]))
        assert not np.any(s!=rev) and np.all(norms)
        assert np.array_equal(u,vmul(np.full_like(u,4),s[:,:35])^s[:,35:])
        assert np.array_equal(v,vmul(np.full_like(v,2),s[:,:35])^s[:,35:])
        if name=="constant_X35":
            assert (d[:,1:]==0).all() and (d[:,0]!=0).all()
        row=dict(sample=name,n=n,k0=int(stats[1]),k_below_35=int(stats[2]),k35=int(stats[3]),
            zeros_u34_v34_nonempty=stats[4:6].tolist(),zeros_S0_S34_nonempty=stats[6:8].tolist(),
            rank_mismatch=0,forward_locator_mismatch=0,invalid_denominators=0,weighted_reprojection_errors=0,word_restoration_errors=0,
            pair_sha256=sha(q),moments_sha256=sha(s),locator_sha256=sha(d),U_sha256=sha(u),V_sha256=sha(v),norms_sha256=sha(norms))
        print("VERIFIED",name,n,stats[:8].tolist(),flush=True)
        reports.append(row)
        del s,d,u,v,rev,norms
    if not quick:
        ref=json.loads((R4/"receipts"/"q2chain.json").read_text())["VERIFIED"]
        assert sha(x[:102440])==ref['pair_sha256']
        reports_tag=dict(scope="classical values only. canonical H from descending columns compared against earlier reference, no reversible selector/solve price implied. q=4096, degrees=35.",
             count_by_sample=reports,common_pair_sha256=sha(x[:102440]),number_nonzero_35th_powers=117,
             extension_constants=[2,4],all_mismatches=0)
        (BASE/'receipts'/'anchors.json').write_text(json.dumps({"VERIFIED":reports_tag},indent=2)+"\n",encoding="utf-8")
if __name__=="__main__":
    factors();trials()
