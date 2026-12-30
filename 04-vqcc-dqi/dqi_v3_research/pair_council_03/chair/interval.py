# SPDX-License-Identifier: Apache-2.0
"""All 16 two-slot interfaces with classical value-only P_r, all small gates and EF packing."""
import ctypes as C,sys,json,hashlib,time
from collections import Counter
import psutil
from dual import sha,base,old,inputs,directed,np
from bridge import Narrow,Retain,pack,terms
from linked import last,block
from narrow_cubic import SmallE3
from pack16 import Online16,markers16
from chain import norm,count
from tree import Update
from check import prior
def read(a):return json.loads(a.read_text(encoding="utf-8-sig"))["VERIFIED"]
def unpack(block,n):
    cols=np.empty((n,len(block)),dtype=np.uint16)
    for i,w in enumerate(block):
        assert len(w)==12
        z=cols[:,i];z.fill(0)
        for j in range(12):
            b=np.frombuffer(w[j].to_bytes((n+7)//8,"little"),dtype=np.uint8)
            z|=np.unpackbits(b,bitorder="little")[:n].astype(np.uint16)<<j
    return cols
def small(block,n,reverse,live):
    extra=36 if live==840 else 37
    assert live+extra<=876
    klass=Narrow if extra==36 else Retain
    parts=[]
    def after(t):
        m=klass(t,n,terms)
        x,y,a,u=m.words
        def add():
            m.add(u,x);m.product(a,0,u,0,target=y)
        if reverse:m.swap(x,y)
        else:add()
        m.scale(x,[y],not reverse)
        if reverse:add()
        else:m.swap(x,y)
        m.stage("restore pair" if reverse else "extract pair")
        parts.append(m.result())
        return [[m.v[i] for i in w] for w in m.words]
    if reverse:block=after(block)
    block,r=klass(block,n,terms).solve(reverse)
    parts.append(r)
    if not reverse:block=after(block)
    assert max(p['Q'] for p in parts)==840+extra
    ops=Counter(CX=48) # four words of CNOT between prefix and held suffix
    for p in parts: ops.update(p["ops"])
    assert count(ops)==(1307 if extra==36 else 1271)
    return block,ops,live+extra,[p["ledger_sha256"] for p in parts]
def call(f,*args):
    status=f(*(a.ctypes.data if isinstance(a,np.ndarray) else a for a in args))
    assert status==0,status
def main():
    fast="--fast" in sys.argv
    quadratic="--quad" in sys.argv
    if quadratic:from quad import step
    begin=time.monotonic()
    data=directed() if fast else inputs()[:102440].copy()
    lib=C.CDLL(str(base/"tmp"/("quad_interval.dll" if quadratic else "interval.dll")))
    peel=lib.symmetric_peel if quadratic else lib.peel
    insert=lib.symmetric_insert if quadratic else lib.insert
    I,P=C.c_int,C.c_void_p
    lib.startS.argtypes=[I,P,P]
    peel.argtypes=[I,I,P,P,P]
    insert.argtypes=[I,I,P,P]
    n=len(data)
    initial=np.empty_like(data)
    call(lib.startS,n,data,initial)
    if not fast:assert sha(data)==read(old/'RESULTS.json')['pair_sha256']
    X,G=pack(data[:,:35]),pack(data[:,35:])
    # Input oracle prepared. No reference X or G read by peel, insert or exchange.
    R=pack(initial)
    c=Online16(n)
    bills={};proof=[];cuts=[]
    def register(key,ops):
        assert key not in bills;bills[key]=norm(ops)
    def pairpos(i):return 68-2*i
    def push(i):c.push(R[pairpos(i)])
    def pop(i):c.pop(R[pairpos(i)])
    def absorb(i,reverse):
        m=70-2*i; r=m//2; j=m-4
        assert c.live==sum(map(len,R))+len(c.marker)
        assert c.live==(840 if i<6 else 855-3*i)
        stats=np.zeros(4,dtype=np.int64)
        if not reverse:
            a=unpack(R[:m],n)
            low=np.zeros(n,dtype=np.uint16)
            if i:
                # The last pair might be packed. Use the last real decoded value, never truth.
                low=previous[0]
            cut=sha(a)
            call(peel,n,m,a,low,stats)
            z=sha(a)
            R[:m]=pack(a)
            cuts.append((r,cut,z,stats.tolist()))
        def subtract():
            for t in range(2 if quadratic else 4):
                for b in range(12):R[j+(2 if quadratic else 0)+t][b]^=R[t][b]
        if not reverse:subtract()
        if quadratic:
            R[j:m],bill=step(R[j:m],n,reverse)
            ops=Counter(bill["ops"]);ops["CX"]+=24
            q=c.live+bill["Q"]-840;hashes=[bill["ledger_sha256"]]
        else:
            R[j:m],ops,q,hashes=small(R[j:m],n,reverse,c.live)
        register(("back" if reverse else "forward")+str(r),ops)
        proof.append(dict(r=r,reverse=reverse,live=c.live,Q=q,T=count(ops),HMR=ops['HMR'],digests=hashes))
        if reverse:
            subtract()
            a=unpack(R[:m],n)
            assert sha(a)==cuts[i//2][2]
            call(insert,n,m,a,stats)
            assert sha(a)==cuts[i//2][1] and stats[:3].tolist()==cuts[i//2][3][:3]
            R[:m]=pack(a)
        else:
            previous[0]=unpack([R[j]],n).ravel()
            assert R[j:m]==[X[i+1],G[i+1],X[i],G[i]]
        if i%6==0 or i==30:print("VERIFIED",r,"back" if reverse else "forward",stats.tolist(),q,round(time.monotonic()-begin,2),flush=True)
    previous=[None]
    for i in range(0,32,2):
        absorb(i,False)
        if i>=4:
            for t in range(0 if i==4 else i,i+2):push(t)
    assert c.live==759
    def endpoint(i,reverse):
        j=pairpos(i)
        if i==32:
            R[:6],r=SmallE3(R[:6],n,terms).solve(reverse)
            assert r["Q"]==873
        else:r=(block if i==33 else last)(R,n,reverse)
        register("E"+str(35-i)+("_return" if reverse else ""),r["ops"])
    for reverse in [False,True]:
        u=Update()
        for i in (range(32,35) if not reverse else reversed(range(32,35))):
            j=pairpos(i)
            if not reverse:endpoint(i,False)
            assert R[j:j+2]==[X[i],G[i]]
            if i<34:u.run(R,R[j],R[j+1],35-i)
            if reverse:endpoint(i,True)
        register("small_updates_return" if reverse else "small_updates",u.ops)
        if not reverse:
            for i in range(32,35):push(i)
            assert c.live==750 and c.marker==markers16(X,n)
            for i in range(35):
                j=pairpos(i)
                assert R[j:j+2]==[X[i][:8],G[i]]
            register("pack",c.ops)
            phase=read(old/"receipts"/"phase16.json")
            assert phase["cohorts"]==prior["cohorts"]
            assert phase['phase_errors']==phase["restoration_errors"]==phase["unpaid_HMR"]==0
            assert phase['ledger']['boundary_Q']==750 and phase['ledger']['peak_Q']==876
            register("phase_from_previous_identical_fixture",phase['ledger']['ops'])
            c.ops.clear()
            for i in [34,33,32]:pop(i)
    for i in reversed(range(0,32,2)):
        if i>=4:
            for t in reversed(range(0 if i==4 else i,i+2)):pop(t)
        absorb(i,True)
    register("unpack",c.ops)
    assert c.live==840 and not c.marker and c.peak==867 and R==pack(initial)
    assert bills['pack']==bills['unpack']
    ops=sum(bills.values(),Counter());tt=count(ops)
    budget={q:290e9/1.1912604648115832/q**2-tt for q in (876,877,889)}
    print("VERIFIED",n,tt,ops["HMR"],"PROJECTED",budget,flush=True)
    if fast:return
    receipt=dict(VERIFIED=dict(scope="16 classical P_r from current moments, no quantum charge or width assigned. Gate test of 16 terminal conversions each way, E3..E1, packing. Field phase inherited from identical archived fixture, not rerun here.",
            weighted=102400,directed=40,pair_sha256=sha(data),initial_sha256=sha(initial),
            current_partial_T=tt,partial_peak_Q=876,peak_pack_Q=c.peak,phase_boundary_Q=750,
            known_ops=dict(ops),known_stage_T={k:count(v) for k,v in bills.items()},stages=proof,
            cpu_forward_boundaries=cuts,restoration_errors=0,unpaid_known_HMR=0,
            inherited_phase_HMR_per_row=bills['phase_from_previous_identical_fixture']['HMR'],
            new_run_HMR_coefficients_weighted=(ops["HMR"]-bills['phase_from_previous_identical_fixture']['HMR'])*102400,
            peak_RSS=psutil.Process().memory_info().peak_wset),
            PROJECTED=dict(missing="P_35,P_33,...,P_5 with inverses",total_remaining_T_exclusive=budget,
             mean_per_missing_call={q:v/32 for q,v in budget.items()},total_t=None,total_q=None,build=False))
    if quadratic:
        ref=read(base/"receipts"/"interval.json")
        assert ref["initial_sha256"]==sha(initial)
        assert [x[1] for x in ref["cpu_forward_boundaries"]]==[x[1] for x in cuts]
        assert tt==ref["current_partial_T"]-40888+16*(288+289)==41645
        receipt["VERIFIED"]["scope"]="J_r returns residual moments and s,p,S0,S1 in a CPU reference. Only the two-word XOR, conversion and all pre-existing small modules are charged. Previous phase receipt reused."
        receipt["VERIFIED"]["match_all_original_input_boundaries"]=True
        receipt["PROJECTED"]["missing"]="J_35,J_33,...,J_5 with inverses"
    (base/"receipts"/("quad_interval.json" if quadratic else "interval.json")).write_text(json.dumps(receipt,indent=2)+"\n",encoding="utf-8")
if __name__=="__main__":main()
