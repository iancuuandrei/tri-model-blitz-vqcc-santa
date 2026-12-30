# SPDX-License-Identifier: Apache-2.0
"""E2 gate-level check using the same weighted support cohort as the preceding council."""
import hashlib, json, os, sys, time
from pathlib import Path
import numpy as np
from boolean import mul,artin,trace,C
from two import E2
import psutil
root=Path(__file__).resolve().parents[1]
old=root.parent/'clean_sheet_290'/'receipts'
prior=json.loads((old/'scan_field.json').read_text(encoding="utf-8"))["VERIFIED"]
terms=json.loads((old/'shear.json').read_text(encoding='utf-8'))['VERIFIED']['terms']
def asbits(col):
    return [int.from_bytes(np.packbits((col>>i)&1,bitorder="little"),"little") for i in range(12)]
def pack(a):
    return [asbits(v) for v in a.T]
def weights():
    j=np.arange(36,dtype=np.float64)
    sub=np.sqrt(j[1:]*(4096-j[1:]))
    J=np.diag(j*(64/(2016*2080)**.5))+np.diag(sub,1)+np.diag(sub,-1)
    lam,U=np.linalg.eigh(J);w=U[:,-1]
    assert np.linalg.norm(J@w-w*lam[-1])<1e-10
    return w*w/(w@w)
pow2=[0,1]
for _ in range(4094):pow2.append(mul(2,pow2[-1]))
assert len(set(pow2))==4096
exp=np.asarray(pow2,dtype=np.uint16)
def vmul(a,b):
    v=np.zeros_like(a)
    for _ in range(12):
        v^=a*(b&1)
        b=b>>1
        a=(a<<1)^((a>>11)*np.uint16(0x1053))
    return v
def weighted(small=False,full=False):
    rng=np.random.default_rng(prior['seed'])
    p=weights()
    data=[]
    for record in prior['cohorts']:
        n=record['n']
        k=np.array(list(range(36))+[35]*4) if record['directed'] else rng.choice(36,size=n,p=p)
        x=np.stack([rng.choice(4095,size=35,replace=False)+1 for _ in range(n)]).astype(np.uint16)
        x[np.arange(35)>=np.asarray(k)[:,None]]=0
        x.sort(axis=1)
        e=rng.integers(1,4096,x.shape,dtype=np.uint16);e[x==0]=0
        if record['directed']:
            x[-4:]=np.array([np.arange(1,36),np.arange(4061,4096),np.arange(35)*117+1,np.arange(110,145)])
            e[-4:]=np.array([np.full(35,1),np.full(35,4095),1<<(np.arange(35)%12),np.arange(1,36)])
        assert record['support_and_values_sha256']==hashlib.sha256(x.tobytes()+e.tobytes()).hexdigest()
        X=exp[x]
        ix=np.argsort(X,axis=1)
        if not full:ix=ix[:,-2:]
        a=np.take_along_axis(X,ix,axis=1)
        g=vmul(a,np.take_along_axis(e,ix,axis=1))
        data.append(np.column_stack((a,g)))
        if small:return data[-1][:16]
        for _ in range(4095):rng.integers(0,4096,n,dtype=np.uint16)
    return np.vstack(data)
def directed():
    rows=[(0,0,0,0)]
    for v in range(1,4096):
        a,b=(1,v) if v!=1 else (2,3)
        rows.extend([(0,v,0,1+(v*53)%4095),(a,b,v,v),(a,b,b,a)])
    for msb in range(12):
        for v in range(1,257):
            a=4095^(1<<msb);b=4095
            rows.append((a,b,1+(v*43)%4095,1+(v*217)%4095))
    return np.asarray(rows,dtype=np.uint16)
def run(small):
    t0=time.monotonic()
    assert len({artin(i) for i in range(4096)})==4096 and trace(C)==1
    assert all(artin(i)==(mul(i,i)^i) for i in range(0,4096,2))
    assert len(terms)==42
    for i in range(12):
        for j in range(12):
            z=0
            for f,m in terms:
                if ((f>>i)&(f>>j)&1):z^=m
            assert z==mul(1<<i,1<<j)
    w=weighted(small)
    extra=directed()
    data=np.vstack((w,extra))
    n=len(data)
    x=data[:,:2]
    g=data[:,2:]
    assert (x[:,0]<=x[:,1]).all() and ((x==0)==(g==0)).all()
    assert ((x[:,0]==0)|(x[:,0]!=x[:,1])).all()
    syn=np.zeros((n,4),dtype=np.uint16)
    v=g.copy()
    for j in range(4):
        syn[:,j]=v[:,0]^v[:,1]
        v=vmul(v,x)
    expected=syn.copy()
    expected[:,2]=x[:,0];expected[:,3]=g[:,0]
    D=vmul(syn[:,0],syn[:,2])^vmul(syn[:,1],syn[:,1])
    assert np.array_equal(D==0,x[:,0]==0)
    inp=pack(syn)
    target=pack(expected)
    klass=E2
    retained="--retain" in sys.argv
    if retained:
        from retain import Retain,verify
        print("VERIFIED norm register forms",verify(),flush=True)
        klass=Retain
    out,fwd=klass(inp,n,terms).solve()
    assert out==target,"wrong prefix, selected node or amplitude"
    back,ret=klass(out,n,terms).solve(reverse=True)
    assert back==inp,"wrong restored moments"
    assert fwd["Q"]==ret["Q"]==877
    assert fwd["T"]==ret["T"]
    print("gate check",n, fwd["T"],ret["T"],fwd["Q"],ret["Q"],flush=True)
    if small:return
    assert len(w)==102440
    known=220377+fwd["T"]+ret["T"]
    R0=json.loads((old/"obstructions.json").read_text(encoding="utf-8"))["VERIFIED"]["R0"]
    notes={"VERIFIED":{"scope":"E2 and inverse only. Incoming support after E35 to E3 is a test fixture. No implementation charged for these unknown exchanges.",
        "same_field_scan_cohort":True,"sample_seed":prior['seed'],"random_n":102400,
        "previous_directed":40,"new_directed_rows":len(extra),"cases":n,"lane_sha256":hashlib.sha256(data.tobytes()).hexdigest(),
        "empty":int(np.sum(x[:,1]==0)),"one_point":int(np.sum((x[:,0]==0)&(x[:,1]!=0))),
        "two_points_S0_zero":int(np.sum((x[:,0]!=0)&(syn[:,0]==0))),
        "two_points_S1_zero":int(np.sum((x[:,0]!=0)&(syn[:,1]==0))),
        "field_constant":C,"forward":fwd,"inverse":ret,
        "all_values_and_restored_prefix_errors":0,"HMR_unpaid_coefficients":0,"zero_divisor_preconditions_failed":0,
        "HMR_coefficients_weighted":102400*(fwd['ops']['HMR']+ret['ops']['HMR']),
        "partial_T_if_previous_modules_retained":known,"peak_RSS_bytes":psutil.Process().memory_info().peak_wset,
        "time_s":round(time.monotonic()-t0,3)},
        "PROJECTED":{"missing":"E3..E35 and inverses","T_exclusive_remaining":{q:290e9/R0/q**2-known for q in (877,880,889)},"total_score":None,"total_Q":None,"build":False}}
    (root/'receipts'/('e2.json' if retained else 'e2_powers.json')).write_text(json.dumps(notes,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(notes,indent=2))
if __name__=='__main__':run('--quick' in sys.argv)


