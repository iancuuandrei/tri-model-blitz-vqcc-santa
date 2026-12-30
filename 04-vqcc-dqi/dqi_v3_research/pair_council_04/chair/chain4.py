# SPDX-License-Identifier: Apache-2.0
"""R3 cofactor replay adapted to replace only the classical F3 by a physical circuit."""
import json,sys,time,ctypes as C,psutil
from collections import Counter
from three_factor import F3,BASE,OLD
sys.path.insert(0,str(OLD/"chair"))
from locator import sha,old,inputs,directed,np,unpack,pack,call,Online16,markers16,read,norm,count,prior,gates
def main():
    fast="--fast" in sys.argv
    wide="--wide" in sys.argv
    common="--remainder" in sys.argv or wide
    partial="--selector" in sys.argv or common
    transpose="--transposed" in sys.argv or partial
    if partial:from split4 import split,frontier
    if wide:from wide4 import splitwide as split,wide_gates,ledger
    factor_bills=[]
    if transpose:
        from paired4 import paired_gates,sums
        assert sums()==dict(dual=85332,updates=39864)
        if common:from shared4 import shared_gates as paired_gates
    begin=time.monotonic()
    prec=read(OLD/'receipts'/'locator.json')
    isolated=read(BASE/'receipts'/'three_factor.json')
    direct={}
    lib=C.CDLL(str(BASE/"tmp"/("selector.dll" if partial else "locator.dll")));I,P=C.c_int,C.c_void_p
    lib.startS.argtypes=[I,P,P];lib.startD.argtypes=[I,P,P]
    lib.finishS.argtypes=[I,P,P,P];lib.splitD.argtypes=[I,I,P,P,P];lib.mergeD.argtypes=[I,I,P,P]
    if partial:lib.choice_xor.argtypes=[I,I,P,P,P]
    x=directed() if fast else inputs()[:102440].copy()
    n=len(x);init=np.empty_like(x);D=np.empty((n,35),np.uint16)
    call(lib.startS,n,x,init);call(lib.startD,n,init,D)
    X,G=pack(x[:,:35]),pack(x[:,35:])
    if not fast:assert sha(x)==read(old/'RESULTS.json')['pair_sha256']
    active=pack(init[:,:35])+pack(D)
    pos=lambda i:68-2*i
    c=Online16(n);low=np.zeros(n,dtype=np.uint16)
    levels=[];cuts={};ops=Counter()
    for back in (False,True):
        if back:
            c.pop(active[0]);active[0],active[1]=active[1],active[0]
        for i in (reversed(range(0,34,2)) if back else range(0,34,2)):
            r=35-i;m=r-2
            group=range(0 if i==4 else i,i+2) if i>=4 else range(0)
            if back:
                for t in reversed(group):c.pop(active[pos(t)])
            assert c.live==sum(map(len,active))+len(c.marker)==(840 if i<6 else 855-3*i)
            if partial and r>3:
                real_low=frontier(active,c.marker,i,n)
                if not back:assert np.array_equal(real_low,low)
            if not back:
                oldD=unpack(active[r:2*r],n);q=np.empty_like(oldD)
                if r==3:
                    active[r:2*r],bill=F3(active[r:2*r],n).solve(False)
                    assert bill==isolated["forward"]
                    direct["forward"]=bill;ops.update(bill["ops"])
                    q=unpack(active[r:2*r],n)
                elif partial:
                    active[r:2*r],bill=split(active[r:2*r],n,r,False,real_low,lib,c.live)
                    ops.update(bill["ops"]);factor_bills.append(dict(r=r,back=False,**bill))
                    q=unpack(active[r:2*r],n)
                else:
                    call(lib.splitD,n,r,oldD,low,q)
                    active[r:2*r]=pack(q)
                cuts[r]=(sha(oldD),sha(q))
                if not fast:assert list(cuts[r])==prec["cut_hashes"][str(r)]
            else:
                chunk=active[:m]+active[2*m:2*m+4]+active[m:2*m]
                active[:2*r]=chunk
            if wide:a,o,peak=wide_gates(active[:2*r],n,m,back)
            else:
                a,o=(paired_gates if transpose else gates)(active[:2*r],n,m,back)
                peak=c.live+36
            ops.update(o)
            levels.append(dict(r=r,reverse=back,T=count(o),HMR=o["HMR"],Q=peak,ops=dict(o)))
            if back:
                q=unpack(a[r:],n);oldD=np.empty_like(q)
                assert sha(q)==cuts[r][1]
                if r==3:
                    val,bill=F3(a[r:],n).solve(True)
                    assert bill==isolated["reverse"]
                    direct["reverse"]=bill;ops.update(bill["ops"])
                    active[:2*r]=a[:r]+val;oldD=unpack(val,n)
                elif partial:
                    val,bill=split(a[r:],n,r,True,real_low,lib,c.live)
                    ops.update(bill["ops"]);factor_bills.append(dict(r=r,back=True,**bill))
                    active[:2*r]=a[:r]+val;oldD=unpack(val,n)
                else:
                    call(lib.mergeD,n,r,q,oldD);active[:2*r]=a[:r]+pack(oldD)
                assert sha(oldD)==cuts[r][0]
            else:
                assert a[m:m+4]==[X[i+1],G[i+1],X[i],G[i]]
                low=unpack([a[m]],n).ravel()
                active[:2*r]=a[:m]+a[m+4:]+a[m:m+4]
                for t in group:c.push(active[pos(t)])
            print("VERIFIED",r,"back" if back else "forward",count(o),o["HMR"],c.live,round(time.monotonic()-begin,1),flush=True)
        if not back:
            assert active[0]==G[34] and active[1]==X[34]
            active[0],active[1]=active[1],active[0]
            c.push(active[0])
            assert c.live==750 and c.marker==markers16(X,n)
            for i in range(35):assert active[pos(i):pos(i)+2]==[X[i][:8],G[i]]
            phase=read(old/"receipts"/"phase16.json")
            assert phase["cohorts"]==prior["cohorts"]
            assert phase["phase_errors"]==phase["restoration_errors"]==phase["unpaid_HMR"]==0
            assert phase["ledger"]["boundary_Q"]==750 and phase["ledger"]["peak_Q"]==876
            packops=norm(c.ops);c.ops.clear()
    assert c.live==840 and c.peak==867 and packops==norm(c.ops)
    assert active==pack(init[:,:35])+pack(D)
    end=np.empty_like(x);call(lib.finishS,n,unpack(active[35:],n),unpack(active[:35],n),end)
    assert np.array_equal(end,init)
    ops.update(packops);ops.update(packops)
    oldphase=norm(phase["ledger"]["ops"])
    assert count(oldphase)==19215 and count(packops)==861
    f=sum(l["T"] for l in levels if not l["reverse"]);b=sum(l["T"] for l in levels if l["reverse"])
    total=count(ops)+count(oldphase)
    if wide:
        costs=[sum(v["T"] for v in factor_bills if v["back"]==b0) for b0 in (False,True)]
        assert ledger()==([37074,36444],15792)
        assert costs==[17136,15792] and (f,b)==(74754,74141) and total==204510
    elif transpose:
        assert (f,b)==((77274,77291) if common else (80346,80363))
        assert prec["known_T"]+isolated["T_both"]-14016-5112==183396
        if partial:
            costs=[sum(v["T"] for v in factor_bills if v["back"]==b0) for b0 in (False,True)]
            assert costs==[17136,19152] and total==(213540 if common else 219684) and ops["HMR"]==(13328 if common else 12944)
        else:assert total==183396
    else:
        assert (f,b)==(89910,89927)
        assert total==prec["known_T"]+isolated["T_both"]==202524
        assert ops["HMR"]==12560+246+234
    assert c.peak==867 and max(item['Q'] for item in direct.values())==876
    if not fast:assert sha(init)==prec["initial_sha256"] and sha(D)==prec["locator_sha256"]
    print("VERIFIED",n,f,b,total,"HMR per replay",ops["HMR"],flush=True)
    if fast:return
    q=876
    rec=dict(VERIFIED=dict(scope="H and F35 through F5 use CPU value references. F3 and all 17 cofactor blocks are gate replays. R2 mask test reused on identical boundary.",
           shared_weighted=102400,directed=40,pair_sha256=sha(x),initial_sha256=sha(init),locator_sha256=sha(D),
           direct_F3=direct,prices_per_half_including_F3=[f+direct["forward"]["T"],b+direct["reverse"]["T"]],known_T=total,partial_peak_Q=876,peak_pack_Q=c.peak,phase_boundary_Q=750,
           cost_per_stage=levels,pack_T_each=861,previous_phase_T=count(oldphase),ops_replayed=dict(ops),
           weighted_HMR_coefficients_replayed=ops["HMR"]*102400,old_phase_HMR_per_input=oldphase['HMR'],
           HMR_errors=0,restoration_errors=0,cut_hashes=cuts,peak_RSS_bytes=psutil.Process().memory_info().peak_wset),
           PROJECTED=dict(missing="H and F35,F33,...,F5 for the locator only and their inverses",
           remaining_T_exclusive={q:290e9/1.1912604648115832/q**2-total for q in (876,877,889)},
           global_Q=None,global_T=None,score=None,build=False))
    if transpose:
        rec["VERIFIED"].update(dual_and_scalings_T=85332,updates_T=39864,old_same_interfaces_T=202524,
            same_interface_savings=19128)
    if partial:
        v=rec["VERIFIED"]
        v["scope"]="H and the clean XOR of the two symmetric coefficients for F35 through F5 use CPU value references. All divisions, recompositions, F3 and 17 cofactor blocks replayed. R2 field phase reused."
        v["divide_merge"]=factor_bills;v["divide_merge_T"]=costs
        v["prices_per_half_including_F3"]=[v["prices_per_half_including_F3"][k]+costs[k] for k in range(2)]
        v["same_interface_savings_vs_passes"]=v.pop("same_interface_savings")
        v["prior_with_same_known_division_T"]=v.pop("old_same_interfaces_T")+sum(costs)
        rec["PROJECTED"]["missing"]="H and 16 calls to XOR(s,p | D) plus all inverses. 12 extra clean bits at the first 3 selector calls."
    if common:
        v=rec["VERIFIED"]
        v["scope"]+=" One shared polynomial remainder per extracted quadratic."
        v["dual_and_scalings_T"]=79188
        v["same_interface_savings_vs_passes"]=25272
        v["same_interface_savings_vs_transposed"]=6144
    if wide:
        v["scope"]+=" Variable block remultiplication for the locator and cofactor."
        v["dual_and_scalings_T"]=73518
        v["same_interface_savings_vs_passes"]=30942
        v["same_interface_savings_vs_transposed"]=11814
        v["same_interface_savings_including_split"]=34302
        v["baseline_same_split_T"]=235452
        v["prior_with_same_known_division_T"]=235452
    (BASE/"receipts"/("chain_wide.json" if wide else "chain_remainder.json" if common else "chain_selector.json" if partial else "chain_transposed.json" if transpose else "chain4.json")).write_text(json.dumps(rec,indent=2)+"\n",encoding="utf-8")
if __name__=="__main__":main()
