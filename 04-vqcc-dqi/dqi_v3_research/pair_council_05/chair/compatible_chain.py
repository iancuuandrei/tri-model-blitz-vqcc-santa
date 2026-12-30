# SPDX-License-Identifier: Apache-2.0
"""R5 numerator plus two adapters on the identical R4 H and F contracts. Based on R4 chair/q2chain.py.
Rational splitting pays every implemented gate between these two boundaries. CPU selectors are not priced.
"""
from pathlib import Path
import sys,time,psutil,json,ctypes as C
from collections import Counter
home=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(home.parent/'pair_council_04'/'chair'))
from q2chain import (OLD,read,directed,inputs,np,call,pack,sha,Online16,live,frontier,
    count,unpack,vmul,markers16,prior,norm)
from anchors import factors
from numerator import rational
from triangular import adapter
def main():
    fast="--fast" in sys.argv
    # Compare both choices of selector on exactly the same ordered supports.
    begin=time.monotonic()
    prec=read(OLD/'receipts'/'locator.json')
    lib=C.CDLL(str(home/"tmp"/"ordered.dll"));I,P0=C.c_int,C.c_void_p
    lib.startS.argtypes=[I,P0,P0];lib.startD.argtypes=[I,P0,P0]
    fields=C.CDLL(str(home/'tmp'/'numerator.dll'))
    fields.checkND.argtypes=[I,I,P0,P0]
    lib.finishS.argtypes=[I,P0,P0,P0]
    lib.choice_ab.argtypes=lib.choice_xor.argtypes=[I,I,P0,P0,P0]
    x=directed() if fast else inputs()[:102440].copy()
    n=len(x);init=np.empty_like(x);D=np.empty((n,35),np.uint16)
    call(lib.startS,n,x,init);call(lib.startD,n,init,D)
    X,G=pack(x[:,:35]),pack(x[:,35:])
    verify=x
    bnd=sha(verify)
    if not fast:assert sha(x)==prec['pair_sha256'] and sha(init)==prec['initial_sha256'] and sha(D)==prec['locator_sha256']
    incoming=pack(init[:,:35])+pack(D)
    active,entry=adapter(incoming,n,False)
    numer=unpack(active[:35],n)
    pos=lambda i:68-2*i
    c=Online16(n);low=np.zeros(n,dtype=np.uint16)
    levels=[];cuts={};ops={k:Counter() for k in ('sp','ab')}
    for back in (False,True):
        if back:
            c.pop(active[0]);active[0],active[1]=active[1],active[0]
        for i in (reversed(range(0,34,2)) if back else range(0,34,2)):
            r=35-i;m=r-2
            group=range(0 if i==4 else i,i+2) if i>=4 else range(0)
            if back:
                for t in reversed(group):c.pop(active[pos(t)])
            assert c.live==sum(map(len,active))+len(c.marker)==live(r)
            lo=frontier(active,c.marker,i,n)
            if not back:
                assert np.array_equal(lo,low)
                before=active[:2*r]
            else:before=active[:m]+active[2*m:2*m+4]+active[m:2*m]
            row=dict(r=r,reverse=back,live=c.live)
            value=None
            if not back:call(fields.checkND,n,r,verify,unpack(before,n))
            for key in ("sp","ab"):
                use=key=="ab" and r>=9
                target,bill,peak=rational(before,n,r,back,lo,lib,use)
                if value is not None:assert value==target
                value=target
                assert peak<=876
                row[key]=dict(T=count(bill),Q=peak,ops=dict(bill),algorithm=("numerator_ab" if use else "numerator_F3" if r==3 else "numerator_sp"))
                ops[key].update(bill)
            levels.append(row)
            # Build the old factor boundary ONLY for hashing after a complete forward step.
            if not back:
                assert value[m:m+4]==[X[i+1],G[i+1],X[i],G[i]]
                raw=unpack(value[m:m+4],n)
                a,b=raw[:,2],raw[:,0]
                z=np.column_stack([a^b,vmul(a,b),unpack(value[m+4:],n)])
                cuts[r]=(sha(unpack(before[r:],n)),sha(z))
                if not fast:assert list(cuts[r])==prec["cut_hashes"][str(r)]
                low=b.copy()
                active[:2*r]=value[:m]+value[m+4:]+value[m:m+4]
                for t in group:c.push(active[pos(t)])
            else:
                call(fields.checkND,n,r,verify,unpack(value,n))
                assert sha(unpack(value[r:],n))==cuts[r][0]
                active[:2*r]=value
            print("VERIFIED",r,"back" if back else "forward",row["sp"]["T"],row["ab"]["T"],round(time.monotonic()-begin,1),flush=True)
        if not back:
            assert active[0]==G[34] and active[1]==X[34]
            active[0],active[1]=active[1],active[0]
            c.push(active[0])
            assert c.live==750 and c.marker==markers16(X,n)
            for i in range(35):assert active[pos(i):pos(i)+2]==[X[i][:8],G[i]]
            call(fields.checkND,n,1,verify,unpack([active[1],X[34]],n))
            if fast:
                packops=norm(c.ops);c.ops.clear();continue
            phase=read(home.parent/"pair_council_02"/"receipts"/"phase16.json")
            assert bnd==prec["pair_sha256"]
            assert phase["cohorts"]==prior["cohorts"] and phase["phase_errors"]==phase["restoration_errors"]==phase["unpaid_HMR"]==0
            assert phase["ledger"]["boundary_Q"]==750 and phase["ledger"]["peak_Q"]==876
            packops=norm(c.ops);c.ops.clear()
    assert c.live==840 and c.peak==867 and packops==norm(c.ops) and count(packops)==861
    assert active==pack(numer)+pack(D)
    active,leave=adapter(active,n,True)
    assert active==incoming
    end=np.empty_like(x);call(lib.finishS,n,unpack(active[35:],n),unpack(active[:35],n),end)
    assert np.array_equal(end,init)
    result={};projected={}
    for key in ops:
        o=ops[key]+packops+packops+Counter(entry["ops"])+Counter(leave["ops"])
        total=count(o)+19215
        assert total==sum(v[key]["T"] for v in levels)+1722+19215+2*147*42
        assert max(v[key]["Q"] for v in levels)==876
        print("VERIFIED",key,n,total,o["HMR"],flush=True)
        result[key]=dict(known_T=total,ops_excluding_phase=dict(o),phase_T_imported_R2=19215,adapters_both_T=12348,packing_T_both=1722,
             weighted_HMR_coefficients_replayed=o["HMR"]*102400,restoration_errors=0,unpaid_HMR=0,partial_peak_Q=876)
        projected[key]=dict(missing="H(L,D) plus 16 selectors and inverses, selectors from D on each side",
            remaining_exclusive={q:290e9/1.1912604648115832/q**2-total for q in (876,877,889)},
            score=None,global_T=None,global_Q=None,build_allowed=False)
    if fast:return
    rec=dict(VERIFIED=dict(scope="End-to-end partial gate simulation. CPU reference H and XOR selectors only at r>=5, original R4 H(L,D), two triangular conversions included. Rational numerator checked at each cut in both directions, R2 phase reused on identical labels, values, permutation and masks. At r=3 use Astra DomainF3. No official run.",
            shared_weighted=102400,directed=40,pair_sha256=sha(x),initial_sha256=sha(init),locator_sha256=sha(D),
            bridge_forward=entry,bridge_reverse=leave,numerator_sha256=sha(numer),scaled_boundary_sha256=bnd,levels=levels,cuts=cuts,phase_boundary_Q=750,layouts=result,peak_RSS_bytes=psutil.Process().memory_info().peak_wset),
            PROJECTED=projected)
    (home/"receipts"/"compatible_chain.json").write_text(json.dumps(rec,indent=2)+"\n",encoding="utf-8")
if __name__=="__main__":main()
