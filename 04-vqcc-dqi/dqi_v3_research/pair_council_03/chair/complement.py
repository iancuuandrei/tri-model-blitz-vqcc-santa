# SPDX-License-Identifier: Apache-2.0
"""Combine a shared monic cofactor and the sorted quadratic circuit in 840+36 wires."""
import ctypes as C,json,sys,runpy
from collections import Counter
from dual import sha,base,inputs,directed,np
from interval import unpack,pack,small,call
from quad import step
module=runpy.run_path(str(base/"neon_residues"/"check.py"))
Circuit=module["FullCircuit"]
def tel(P,n,plan,bills,back):
    t=Circuit(P,n,max_spare=36)
    t.run_tellegen_lagrange(plan,reverse=back);t.stage("contract")
    bills.append(t.summary())
    return t.export_planes()
def suffix(P,n,bills,back):
    t=Circuit(P,n,max_spare=36)
    b,v,a,u=t.words[33:37]
    if back:
        t.run_moment_update_33(b,v);t.run_moment_update_33(a,u)
        t.stage("add two moment strings")
    t.run_dual_ruffini_unscale(b,v,a,u,divide=not back)
    t.stage("two monic evaluations and scale")
    if not back:
        t.run_moment_update_33(a,u);t.run_moment_update_33(b,v)
        t.stage("remove two moment strings")
    bills.append(t.summary())
    return t.export_planes()
def transform(P,n,back,quad,plan):
    bills=[]
    if not back:P=tel(P,n,plan,bills,False)
    else:P=suffix(P,n,bills,True)
    packet=P[33:37]
    if quad:
        # stored as M0,M1,s,p. Fixed permutation, then the actual measured circuit.
        block,bill=step(packet if back else packet[2:]+packet[:2],n,back)
        if back:block=block[2:]+block[:2]
    else:
        # The four contractions already give the four moments. Remove the unused XOR charge.
        block,ops,q,h=small(packet,n,back,840)
        ops["CX"]-=48
        bill=dict(T=ops["CCX"]+ops["CSWAP"],Q=q,ops=dict(ops),digests=h)
    bills.append(bill)
    P=P[:33]+block+P[37:]
    if not back:P=suffix(P,n,bills,False)
    else:P=tel(P,n,plan,bills,True)
    ops=sum([Counter(v["ops"]) for v in bills],Counter())
    pay=sum(t["T"] for t in bills)
    assert pay==ops["CCX"]+ops["CSWAP"] and max(v['Q'] for v in bills)==876
    assert pay==(9654+int(back) if quad else 10841)
    return P,dict(T=pay,Q=876,ops=dict(ops),pieces=bills)
def main():
    fast="--fast" in sys.argv
    x=directed() if fast else inputs();n=len(x)
    lib=C.CDLL(str(base/"tmp"/"complement.dll"))
    I,P=C.c_int,C.c_void_p
    lib.startS.argtypes=[I,P,P];lib.cofactor.argtypes=[I,P,P,P]
    lib.compose.argtypes=[I,P,P];lib.high33.argtypes=[I,P,P]
    _,_,plan4,plan2=module['build_tellegen_lagrange']()
    S=np.empty_like(x);state=np.empty_like(x);D=np.empty((n,35),np.uint16)
    call(lib.startS,n,x,S)
    call(lib.cofactor,n,S,state,D)
    target_hash=None
    if not fast:
        known=json.loads((base/"receipts"/"dual.json").read_text())["VERIFIED"]["all_words_sha256"]
        assert sha(S)==known["s"]
        target_hash=known["joint"]
    print("VERIFIED classical input",n,sha(S),flush=True)
    records={};same=None
    for quad,plan in [(True,plan2),(False,plan4)]:
        src=state.copy()
        if not quad:src[:,35:37]=S[:,35:37]
        initial=pack(src)
        out,f=transform(initial,n,False,quad,plan)
        after=unpack(out,n);del initial
        assert np.array_equal(after[:,33:37],x[:,[1,36,0,35]])
        assert np.array_equal(after[:,37:],src[:,37:])
        full=np.empty_like(x);call(lib.high33,n,after,full)
        if not fast:assert sha(full)==target_hash
        if same is None:same=sha(after)
        else:assert sha(after)==same
        print("VERIFIED forward",quad,f['T'],sha(full),flush=True)
        recovered,r=transform(out,n,True,quad,plan);del out
        before=unpack(recovered,n);del recovered
        assert np.array_equal(before,src)
        if quad:
            call(lib.compose,n,before,full)
            assert np.array_equal(full,S)
        records['symmetric' if quad else 'cofactor_only']=dict(forward=f,reverse=r,
             HMR_coefficients_weighted=102400*(f['ops']['HMR']+r['ops']['HMR']),
             both_T=f["T"]+r["T"],Q=876,value_reset_errors=0,unpaid_HMR=0)
        print("VERIFIED back",quad,r["T"],r["ops"]["HMR"],flush=True)
    if fast:return
    saved=dict(scope="Classical S -> low 35 moments and D -> low 35 moments and s,p,R only for the symmetric interface. Other interface takes low 37 and R. Priced circuits end at low 33 residual moments, both pairs and monic R. Further conversion unpriced.",
       same_weighted=102400,common_directed=40,additional_directed=114,s_sha256=sha(S),D_sha256=sha(D),
       mixed_inputs_sha256=sha(state),common_outputs_sha256=same,expanded_sha256=target_hash,protocols=records)
    (base/"receipts"/"complement.json").write_text(json.dumps({"VERIFIED":saved},indent=2)+"\n",encoding="utf-8")
if __name__=="__main__":main()
