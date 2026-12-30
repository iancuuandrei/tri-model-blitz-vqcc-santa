# SPDX-License-Identifier: Apache-2.0
"""Physical connection of the Astra parity contraction to the D-only CPU selector, updates and packing.
The two inputs to the pop operation are never supplied from the reference pairs.
"""
import ctypes as C,time,sys,json,runpy,psutil
from collections import Counter
from three_factor import BASE,OLD
sys.path.insert(0,str(OLD/"chair"))
from locator import sha,old,inputs,directed,np,unpack,pack,call,Online16,markers16,read,norm,count,prior
from wide4 import Paired,wide_gates,splitwide,frontier,P
from check import vmul
ad=runpy.run_path(str(BASE/"astra_division"/"check.py"))
DomainF3=runpy.run_path(str(BASE/"astra_domain"/"check.py"))["DomainF3"]
Fused=ad["Fused"]
live=ad["live"]
max_block=ad["max_block"]
def oracle(w,lib,d,pair,lo,r,n,ab,back):
    assert len(w.spare)==876-live(r)-24 and w.pending is None
    dval=unpack(w.vals(d),n)
    q=unpack(w.vals(pair),n)
    if not back:assert not q.any()
    call(lib.choice_ab if ab else lib.choice_xor,n,r,dval,lo,q)
    if back:assert not q.any()
    for word,new in zip(pair,pack(q),strict=True):
        for i,v in zip(word,new,strict=True):
            w.v[i]=v
            if back:w.release(i)
    assert w.vals(d)==pack(dval)
def update(t,n,m,back):
    c=Paired(t,n,m);b,v,a,u=c.words[m:m+4]
    if back:c.update(b,v);c.update(a,u)
    else:c.update(a,u);c.update(b,v)
    c.stage("short powers")
    assert count(c.o)==2*P[m]["T"] and c.peak<=876
    return c.output(),c.o,c.peak-840+live(m+2)
def square_chunk(t,n,r,back,lo,lib,ab):
    # S,D -> S',b,v,a,u,C. The state between factoring and conversion contains E and linear remainder.
    m=r-2;ell=m-2;h=(ell-1)//2
    assert r>=9 and len(t)==2*r
    B=max_block(r,36 if ab else 24)
    keep=ab and 876-live(r)>=48
    if back:t,uops,uq=update(t,n,m,True)
    w=Fused(t,n,r)
    w.boundary=live(r)
    if not back:
        S=w.words[:r];d=w.words[r:]
        first,second=w.alloc(12),w.alloc(12)
        oracle(w,lib,d,[first,second],lo,r,n,ab,False)
        if ab:
            a,b=first,second
            p=w.product(a,0,b,0);w.add(a,b);s=b
        else:s,p=first,second
        w.odd_even(d,s,p,False,B)
        ext=d[2:]
        w.contractions(S,s,p,ext[:2],ext[2:],False)
        if ab:
            w.add(a,b)
            if not keep:w.erase_p(p,a,b)
        packet=[first,second,S[m],S[m+1]]
        w.convert(packet,False,"ab" if ab else "sp",n)
        if ab:a,b,u,v=packet
        else:b,v,a,u=packet
        w.two_values(ext,a,b,u,v,False)
        if not keep:p=w.product(a,0,b,0)
        w.add(a,b);w.merge(ext,b,p,max_block(r,12));w.add(a,b)
        w.erase_p(p,a,b)
        mid,bill=w.finish(S[:m]+[b,v,a,u]+ext)
        out,uops,uq=update(mid,n,m,False)
    else:
        loS=w.words[:m];b,v,a,u=w.words[m:m+4]
        ext=w.words[m+4:]
        p=w.product(a,0,b,0);w.add(a,b)
        w.divide(ext,b,p,False)
        w.add(a,b)
        if not keep:w.erase_p(p,a,b)
        w.two_values(ext,a,b,u,v,True)
        packet=[a,b,u,v] if ab else [b,v,a,u]
        w.convert(packet,True,"ab" if ab else "sp",n)
        S=loS+packet[2:]
        if ab:
            if not keep:p=w.product(a,0,b,0)
            w.add(a,b);s=b
        else:s,p=packet[:2]
        w.contractions(S,s,p,ext[:2],ext[2:],True)
        d=[w.alloc(12),w.alloc(12)]+ext
        w.odd_even(d,s,p,True,B)
        if ab:w.add(a,b);w.erase_p(p,a,b)
        oracle(w,lib,d,packet[:2],lo,r,n,ab,True)
        out,bill=w.finish(S+d)
    # Independent formula for each part, inclusive of product formation and temporary width.
    ceil=lambda x,y:(x+y-1)//y
    if back:
        div=3+ell+ceil(h,B)+ceil(h+1,B)
        contraction=ell+13
        interior=3*h+2+3+1+int(ab and not keep)
    else:
        div=3*h+2+int(ab)
        contraction=ell+11
        interior=ell+ceil(ell,max_block(r,12))+3+int(not keep)
    expected=42*(div+contraction+interior)+234+(159 if ab else 288+int(back))
    assert expected==bill["T"],(r,back,ab,bill,expected)
    result=Counter(bill["ops"])+uops
    return out,result,max(uq,bill["Q"])
def normal(t,n,r,back,lo,lib):
    m=r-2
    def factor(data):
        if r==3:
            out,bill=DomainF3(data,n).solve(back)
            assert bill==read(BASE/'astra_domain'/'receipt.json')["F3"]["reverse" if back else "forward"]
            return out,bill
        return splitwide(data,n,r,back,lo,lib,live(r))
    if back:
        mid,o,q=wide_gates(t,n,m,True)
        d,bill=factor(mid[r:])
        out=mid[:r]+d
    else:
        z,bill=factor(t[r:])
        out,o,q=wide_gates(t[:r]+z,n,m,False)
    return out,Counter(bill["ops"])+o,max(bill["Q"],q)
def main():
    fast="--fast" in sys.argv
    # Compare both choices of selector on exactly the same ordered supports.
    begin=time.monotonic()
    prec=read(OLD/'receipts'/'locator.json')
    lib=C.CDLL(str(BASE/"tmp"/"ordered.dll"));I,P0=C.c_int,C.c_void_p
    lib.startS.argtypes=[I,P0,P0];lib.startD.argtypes=[I,P0,P0]
    lib.finishS.argtypes=[I,P0,P0,P0]
    lib.choice_ab.argtypes=lib.choice_xor.argtypes=[I,I,P0,P0,P0]
    x=directed() if fast else inputs()[:102440].copy()
    n=len(x);init=np.empty_like(x);D=np.empty((n,35),np.uint16)
    call(lib.startS,n,x,init);call(lib.startD,n,init,D)
    X,G=pack(x[:,:35]),pack(x[:,35:])
    if not fast:assert sha(x)==prec['pair_sha256'] and sha(init)==prec['initial_sha256'] and sha(D)==prec['locator_sha256']
    active=pack(init[:,:35])+pack(D)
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
            for key in ("sp","ab"):
                use=(r>=11 if key=="sp" else r>=9)
                if use:
                    target,bill,peak=square_chunk(before,n,r,back,lo,lib,key=="ab")
                elif key=="sp":
                    target,bill,peak=normal(before,n,r,back,lo,lib)
                if value is not None:assert value==target
                value=target
                assert peak<=876
                row[key]=dict(T=count(bill),Q=peak,ops=dict(bill),algorithm=("square_"+key if use else "F3_domain" if r==3 else "ordinary_sp"))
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
                assert sha(unpack(value[r:],n))==cuts[r][0]
                active[:2*r]=value
            print("VERIFIED",r,"back" if back else "forward",row["sp"]["T"],row["ab"]["T"],round(time.monotonic()-begin,1),flush=True)
        if not back:
            assert active[0]==G[34] and active[1]==X[34]
            active[0],active[1]=active[1],active[0]
            c.push(active[0])
            assert c.live==750 and c.marker==markers16(X,n)
            for i in range(35):assert active[pos(i):pos(i)+2]==[X[i][:8],G[i]]
            phase=read(old/"receipts"/"phase16.json")
            assert phase["cohorts"]==prior["cohorts"] and phase["phase_errors"]==phase["restoration_errors"]==phase["unpaid_HMR"]==0
            assert phase["ledger"]["boundary_Q"]==750 and phase["ledger"]["peak_Q"]==876
            packops=norm(c.ops);c.ops.clear()
    assert c.live==840 and c.peak==867 and packops==norm(c.ops) and count(packops)==861
    assert active==pack(init[:,:35])+pack(D)
    end=np.empty_like(x);call(lib.finishS,n,unpack(active[35:],n),unpack(active[:35],n),end)
    assert np.array_equal(end,init)
    result={};projected={}
    for key in ops:
        o=ops[key]+packops+packops
        total=count(o)+19215
        assert total==sum(v[key]["T"] for v in levels)+1722+19215
        assert max(v[key]["Q"] for v in levels)==876
        print("VERIFIED",key,n,total,o["HMR"],flush=True)
        result[key]=dict(known_T=total,ops_excluding_phase=dict(o),phase_T_imported=19215,packing_T_both=1722,
             weighted_HMR_coefficients_replayed=o["HMR"]*102400,restoration_errors=0,unpaid_HMR=0,partial_peak_Q=876)
        projected[key]=dict(missing="H plus 16 selectors and inverses, selectors from D on each side",
            remaining_exclusive={q:290e9/1.1912604648115832/q**2-total for q in (876,877,889)},
            score=None,global_T=None,global_Q=None,build_allowed=False)
    if fast:return
    rec=dict(VERIFIED=dict(scope="End-to-end partial gate simulation. CPU reference H and XOR selectors only at r>=5, archived diagonal phase reused directly. At r=3 use Astra DomainF3. No official run.",
            shared_weighted=102400,directed=40,pair_sha256=sha(x),initial_sha256=sha(init),locator_sha256=sha(D),
            levels=levels,cuts=cuts,phase_boundary_Q=750,layouts=result,peak_RSS_bytes=psutil.Process().memory_info().peak_wset),
            PROJECTED=projected)
    (BASE/"receipts"/"q2chain.json").write_text(json.dumps(rec,indent=2)+"\n",encoding="utf-8")
if __name__=="__main__":main()
