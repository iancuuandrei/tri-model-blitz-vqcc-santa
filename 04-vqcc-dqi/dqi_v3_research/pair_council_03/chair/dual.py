# SPDX-License-Identifier: Apache-2.0
"""Paired Padé experiment. Input/output order and fixtures are explicit."""
import sys,ctypes as C,hashlib,json
from pathlib import Path
import numpy as np
from information import lag
base=Path(__file__).resolve().parents[1]
old=base.parent/'pair_council_02'
sys.path.insert(0,str(old/'chair'))
from check import weighted,vmul
def sha(x):return hashlib.sha256(x.tobytes()).hexdigest()
def directed():
    patterns=[]
    def add(rows):
        patterns.append([0]*(35-len(rows))+[p for p,v in rows]+[0]*(35-len(rows))+[v for p,v in rows])
    for k in range(36):
        for v in (list(range(1,k+1)),list(range(4096-k,4096))):
            add(lag(v))
    for k in (33,34,35):
        for shift in range(12):
            x=sorted(1+((i*73+shift*241)%4095) for i in range(k))
            add([(a,1<<shift) for a in x])
    for m in (68,69,70):
        p=lag(range(1,m+1));add(p[:35]);add(p[35:])
    return np.array(patterns,dtype=np.uint16)
def inputs():
    common=weighted(full=True)
    ref=json.loads((old/'RESULTS.json').read_text(encoding="utf-8-sig"))["VERIFIED"]
    assert sha(common)==ref["pair_sha256"] and common.shape==(102440,70)
    return np.vstack([common,directed()])
def run(data):
    dll=C.CDLL(str(base/"tmp"/"dual.dll"))
    f=dll.dual
    f.argtypes=[C.c_int]+[C.c_void_p]*6;f.restype=C.c_int
    n=len(data)
    top=np.empty((n,7),dtype=np.uint16)
    next4=np.empty((n,4),dtype=np.uint16)
    S=np.empty_like(data);Z=np.empty_like(data)
    stats=[]
    for part,l,h in (("weighted",0,102400),("common_directed",102400,102440),("new_directed",102440,n)):
        v=np.zeros(20,dtype=np.int64)
        rc=f(h-l,*(a[l:h].ctypes.data for a in [data,top,next4,S,Z]),v.ctypes.data)
        assert not rc,(rc,part,l+int(v[19]))
        row=dict(sample=part,n=h-l,pairs_0_1_2=v[:3].tolist(),root_checks_in_and_out=v[3:5].tolist(),
            multiple_jump_inputs=int(v[5]),max_jump_inputs=int(v[6]),multiple_jump_residual=int(v[7]),
            max_jump_residual=int(v[8]),cpu_scan_points=int(v[9]),cpu_peak_last_label=int(v[10]),
            euclid_steps_in_out=v[11:13].tolist(),errors=0)
        stats.append(row)
        print(part,row,flush=True)
    return top,next4,S,Z,stats
def cross(data,next4,S,Z):
    # Independent shift/reduce arithmetic instead of the log tables in the CPU reference.
    assert (Z[:,[68,69,66,67]]==data[:,[0,35,1,36]]).all()
    for part in (slice(102400),slice(102400,None)):
        x=data[part,:2].copy()
        p=data[part,35:37].copy()
        t=S[part].copy()
        for i in range(70):
            t[:,i]^=p[:,0]^p[:,1]
            p=vmul(p,x)
        assert np.array_equal(t[:,:66],Z[part,:66])
        assert np.array_equal(t[:,66:],next4[part])
    assert (Z[-2,:66]!=Z[-1,:66]).any()
    assert np.array_equal(S[-2,:69],S[-1,:69]) and (S[-1,69]^S[-2,69])==1
def check():
    data=inputs()
    top,next4,S,Z,stats=run(data)
    cross(data,next4,S,Z)
    digest={key:sha(a) for key,a in dict(pairs=data,s=S,joint=Z,residual_next4=next4,top7=top).items()}
    report=dict(VERIFIED=dict(scope="classical values only, no quantum price or HMR claim",parts=stats,
        common_shots_sha256=sha(data[:102440]),input_order="66 residual, b, v, a, u on the way back",
        all_words_sha256=digest,algebraic_errors=0))
    (base/"receipts"/"dual.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print("VERIFIED",digest,flush=True)
if __name__=="__main__":check()
