# SPDX-License-Identifier: Apache-2.0
"""DQI architecture review. Run on Windows with python -I -B review.py.
Read-only for all earlier rounds. Checks the recorded JSON if already present.
No circuit generation. No official validation. All samples are archived.
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[v] = "1"
from pathlib import Path
import sys, runpy, hashlib, json
assert __debug__ and sys.flags.isolated and sys.dont_write_bytecode
here = Path(__file__).resolve().parent
os.environ["TEMP"] = os.environ["TMP"] = str(here)
base = here.parent
six, seven = (base / ("free_width_arch_0"+i) for i in ("6","7"))
job = runpy.run_path(str(seven / "limit.py"))["limit_this_process"]()
import psutil
ps = psutil.Process()
ps.cpu_affinity([ps.cpu_affinity()[-1]])
import numpy as np

def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def mult(x,y):
    z=0
    while y:
        if y&1:z^=x
        x<<=1
        if x&4096:x^=0x1053
        y>>=1
    return z

for generator in range(2,4096):
    cycle=[]; x=1
    while True:
        cycle.append(x);x=mult(x,generator)
        if x==1:break
    if len(cycle)==4095:break
assert len(cycle)==4095
lg=np.full(4096,8191,np.int32);lg[cycle]=np.arange(4095)
ex=np.zeros(16383,np.uint16);ex[:8190]=cycle*2
iv=np.zeros(4096,np.uint16);iv[cycle]=ex[4095-np.arange(4095)]
def mul(x,y):
    return ex[lg[x]+lg[y]]

def common_factor(left,right):
    # Columns are polynomials of equal allocated length. The second has full degree.
    assert len(left)==len(right) and right[-1].all()
    result=np.zeros(left.shape[1],bool)
    work=[(np.arange(len(result)),right,left)]
    while work:
        ix,u,v=work.pop()
        if len(u)==1:continue
        d=len(u)-1
        r=v[:d]^mul(u[:d],mul(v[d],iv[u[d]]))
        keep=r[-1]!=0
        if keep.any():
            i=ix[keep];z=r[:,keep]
            a=u[:,keep].copy()
            a[1:]^=mul(z,mul(a[-1],iv[z[-1]]))
            work.append((i,z,a[:-1]))
        if (~keep).any():
            w=r[:,~keep];ids=ix[~keep];uu=u[:,~keep]
            ds=np.max(np.where(w!=0,np.arange(d)[:,None],-1),axis=0)
            for e in np.unique(ds):
                f=ds==e
                if e<0:result[ids[f]]=True
                elif e:
                    t=w[:e+1,f];z=uu[:,f].copy()
                    for k in range(d,e,-1):
                        z[k-e:k+1]^=mul(t,mul(z[k],iv[t[-1]]))
                    work.append((ids[f],t,z[:e+1]))
    return result

def repeated(P):
    # P(X)=E(X^2)+X O(X^2) and P'=O(X^2) in characteristic 2.
    split=common_factor(P[::2],P[1::2])
    derivative=np.zeros_like(P[:-1])
    derivative[::2]=P[1::2]
    rem=P.copy()
    rem[1:]^=mul(derivative,mul(P[-1],iv[derivative[-1]]))
    assert np.array_equal(split,common_factor(rem[:-1],derivative))
    return split

def gcd(a,b):
    # Separate coefficient-by-coefficient Euclidean check for the observed exceptions.
    def trim(x):
        while x and not x[-1]:x.pop()
        return x
    a,b=trim(a),trim(b)
    while b:
        while len(a)>=len(b):
            q=mult(a[-1],int(iv[b[-1]]))
            k=len(a)-len(b)
            for j,h in enumerate(b):a[k+j]^=mult(q,h)
            trim(a)
        a,b=b,a
    return len(a)-1

def from_raw(S,m):
    # Reconstruct each exceptional pair independently of the stored f values.
    d,b=[1],[]
    for k in range(m):
        e=[0,0]
        for j in (0,1):
            for i,t in enumerate(d):e[j]^=mult(t,S[2*k+j-i])
        assert e[0] and d[0]
        p=int(iv[e[0]]);r=mult(e[1],mult(p,p));u=int(iv[d[0]])
        L=mult(p,u);M=mult(r^(mult(L,d[1]) if k else 0),u)
        nxt=[0,0]+b
        for i,z in enumerate(d):
            nxt[i]^=mult(L,z);nxt[i+1]^=mult(M,z)
        d,b=nxt,d
    return d[::-1],b[::-1]

def evaluate(pp,xx):
    vv=0
    for y in pp[::-1]:vv=mult(vv,xx)^y
    return vv

def diagnose(a):
    rows={m:dict(active=0,repeated=0,degree_loss_z=0,overlap=0) for m in range(9,34,2)}
    affected=set();seen=set();bad35=set();witness=None
    terminal=0;bad_terminal=0
    for start in range(0,102400,4096):
        src=a[start:start+4096].T
        r=np.ones((1,len(src[0])),np.uint16);q=r[:0]
        for m in range(1,36):
            f=src[69+2*m:71+2*m]
            d=np.zeros((m+1,len(src[0])),np.uint16)
            d[:-1]=mul(r,f[0]);d[1:]^=mul(r,f[1])
            if m>1:d[2:]^=q
            r,q=d,r
            if m not in rows and m!=35:continue
            active=np.flatnonzero(src[70]>=(m+2 if m<35 else 35))
            if not len(active):continue
            P=r[::-1,active]
            repeat=repeated(P)
            if m==35:
                terminal+=len(active);bad_terminal+=int(repeat.sum())
                continue
            loss=P[0]==0
            row=rows[m]
            row['active']+=len(active)
            row['repeated']+=int(repeat.sum())
            row['degree_loss_z']+=int(loss.sum())
            row['overlap']+=int((repeat&loss).sum())
            seen.update((start+active).tolist())
            for i in np.flatnonzero(repeat):
                idx=int(active[i]);key=start+idx
                affected.add(key)
                if src[70,idx]==35:bad35.add(key)
                v=P[:,i].tolist();u=q[::-1,idx].tolist()
                der=[v[j] if j%2 else 0 for j in range(1,len(v))]
                assert gcd(v.copy(),der.copy())>0 and gcd(v.copy(),u.copy())==0
                assert from_raw(src[:70,idx].tolist(),m)==(v,u)
                if witness is None and m==9:
                    roots=[k for k in range(4096) if evaluate(v,k)==0 and evaluate(der,k)==0]
                    assert roots and all(evaluate(u,k) for k in roots)
                    witness=dict(tape_index_zero_based=key,level=int(src[70,idx]),m=m,
                        coefficient_order="increasing X",A=v,B=u,roots=roots,
                        B_at_roots=[evaluate(u,k) for k in roots])
    totals={k:sum(r[k] for r in rows.values()) for k in rows[9]}
    assert sum(1 for _ in rows)==13
    assert (totals['active'],totals['repeated'],totals['overlap'],len(affected))==(1097290,270,0,269)
    assert (terminal,bad_terminal,len(bad35))==(2794,0,8)
    return dict(scope="First 102400 weighted inputs, odd m=9..33, consecutive unit steps through m+2. Diagnostic of A' invertibility only. Not a failure count for the decoder.",
        by_cut=rows,totals=totals,distinct_eligible=len(seen),distinct_affected=len(affected),
        full_regular_subset=dict(rows=terminal,affected_at_intermediate_cuts=len(bad35),repeated_at_35=bad_terminal),witness=witness)

def main():
    data=six/'tmp'/'tape.npy'
    a=np.load(data,mmap_mode='r',allow_pickle=False)
    assert a.shape==(103078,141) and a.dtype==np.uint16
    assert hashlib.sha256(a).hexdigest()==load(six/'receipts'/'tape.json')['VERIFIED']['hash']
    cert=load(seven/'RESULTS.json')['CERTIFIED']
    old=load(base/'s3_chien_s2_council_01'/'RESULTS.json')['VERIFIED']['reconstructed_means']
    assert abs(sum(old.values())-cert['charged_T'])<1e-8
    costs=load(six/'receipts'/'budget.json')['VERIFIED']['sites']
    current=load(seven/'receipts'/'budget.json')
    scenario=current['PROJECTED']['scenarios']['connected']
    def group(lo,hi):
        k=[costs[str(m)] for m in range(lo,hi+1,2)]
        sums={f:sum(v[f] for v in k) for f in ('middle','pivots','rank_charge_min_separate')}
        return dict(start=lo,end=hi+2,terms=sums,local_T=sums['middle']+sums['pivots'],
                    comparison_T=sum(sums.values()))
    groups=[group(lo,hi) for lo,hi in [(9,33),(25,33),(9,11),(17,19),(25,27)]]
    all13=groups[0]
    assert all13['local_T']+current['VERIFIED']['best_prefix']==scenario['regular_core_T']
    assert all13['terms']['rank_charge_min_separate']==scenario['rank_if_separate']
    legacy=old['converter']+old['converter_return']+6084+654
    prices={g:dict(left_for_extra_and_exit=t['missing_including_S3'],
         left_for_exit_after_chart_min=t['after_separate_chart_floor'],
         left_over_legacy_scenario=t['after_separate_chart_floor']-legacy)
         for g,t in scenario['limits'].items()}
    report=dict(CERTIFIED=cert,VERIFIED=dict(charged_reconstruction=old,diagnostic=diagnose(a)),
        PROJECTED=dict(scope="Arithmetic on regular branches at 889 Q. Isolated costs are not a connected implementation. The rank floor applies only to explicit clean B/R boundaries. The 654 T exit is a separate lower bound under the archived hypotheses.",
            groups=groups,regular_subtotal_T=scenario['regular_core_T'],legacy_exit_comparator_T=legacy,
            budgets=prices,complete_T=None,new_score=None),
        hashes={str(f.relative_to(base)):digest(f) for f in [data,six/'receipts'/'budget.json',seven/'receipts'/'budget.json',seven/'RESULTS.json',base/'s3_chien_s2_council_01'/'RESULTS.json']})
    path=here/'evidence.json'
    if path.exists():assert load(path)==json.loads(json.dumps(report))
    else:path.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(report['VERIFIED']['diagnostic']['totals'],prices['285'],digest(path),ps.memory_info().peak_wset)
    assert ps.memory_info().peak_wset<400000000
if __name__=='__main__':main()
