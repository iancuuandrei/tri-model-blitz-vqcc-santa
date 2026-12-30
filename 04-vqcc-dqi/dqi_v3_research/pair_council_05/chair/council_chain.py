# SPDX-License-Identifier: Apache-2.0
"""Single-process integration stress test, no CPU root oracle. H is the word-level fixed program.
Use on directed fixtures. The 102400-lane comparisons in join.py are separate fingerprint joins.
"""
from numerator import home,live,count
import numerator,quintic,linked_H
from q2chain import read,inputs,directed,pack,unpack,vmul,sha,np,Online16,markers16,norm,call
from phase16 import neon,phase,scale,exp
import ctypes as C,time,json,psutil,runpy,sys
from collections import Counter

def full_phase(x,g,seed):
    # Input words are tied to the packed markers and low bits before this routine is called.
    n=len(x)
    order=np.argsort(exp)
    raw=order[x].astype(np.uint16)
    inv=np.zeros(4096,np.uint16)
    inv[exp[1:]]=exp[1+(-np.arange(4095))%4095]
    e=vmul(inv[x],g)
    assert np.array_equal(scale['boundary'](raw,e,False),g)
    M,target=neon["make_mask_bank_and_ref_phase"](np.random.default_rng(seed),raw,e)
    digest=neon["table_digest"](M,n)
    aux=Counter()
    scale["masks"](M,aux)
    for col in M:col[:]=[col[j] for j in order]
    neon["anf_transform_bank"](M)
    z=phase(x,g,M,target)
    neon["anf_transform_bank"](M,True)
    for col in M:col[:]=[col[j] for j in exp]
    scale["masks"](M,aux,True)
    assert neon["table_digest"](M,n)==digest
    return dict(seed=seed,mask_sha256=digest,negative_signs=target.bit_count(),T=z['T'],Q=z['peak_Q'],HMR=z['ops']['HMR'])

def main():
    begin=time.monotonic()
    bridge=runpy.run_path(str(home/'astra_selector'/'bridge.py'))
    numerator.oracle=bridge['oracle']
    fields=C.CDLL(str(home/'tmp'/'numerator.dll'))
    I=C.c_int;P=C.c_void_p
    fields.startS.argtypes=[I,P,P]
    fields.checkND.argtypes=[I,I,P,P]
    # Include the 114 Lagrange and high-label cases and the first 128 weighted cases.
    if '--fast' in sys.argv:x=directed()
    else:x=np.vstack([inputs()[:128].copy(),directed()])
    n=len(x)
    S=np.empty_like(x)
    call(fields.startS,n,x,S)
    state=linked_H.forward(S)
    active=pack(state)
    X,G=pack(x[:,:35]),pack(x[:,35:])
    print("VERIFIED coupled H",n,flush=True)
    pos=lambda i:68-2*i
    c=Online16(n);ops=Counter();levels=[];qplus=0
    for back in (False,True):
        if back:
            c.pop(active[0]);active[0],active[1]=active[1],active[0]
        for i in (reversed(range(0,34,2)) if back else range(0,34,2)):
            r=35-i;m=r-2
            group=range(0 if i==4 else i,i+2) if i>=4 else range(0)
            if back:
                for t in reversed(group):c.pop(active[pos(t)])
            assert c.live==sum(map(len,active))+len(c.marker)==live(r)
            if not back:
                before=active[:2*r]
                call(fields.checkND,n,r,x,unpack(before,n))
            else:before=active[:m]+active[2*m:2*m+4]+active[m:2*m]
            u=len(bridge["calls"])
            if r==5:
                value,b=quintic.stage(before,n,back)
                bill=Counter(b["ops"]);peak=b["Q"]
            else:
                value,bill,peak=numerator.rational(before,n,r,back,None,None,r>=9)
            assert len(bridge["calls"])==u+(r>=7)
            sel=bridge["calls"][-1] if r>=7 else dict(T=0,HMR=0,peak_Q=0)
            if r>=7:assert sel["r"]==r and sel["back"]==back
            peak=max(peak,sel["peak_Q"])
            assert peak<=876
            ops.update(bill);qplus+=sel["T"]
            levels.append(dict(r=r,back=back,full_arithmetic_T=count(bill),additional_selector_T=sel["T"],peak_Q=peak))
            if not back:
                assert value[m:m+4]==[X[i+1],G[i+1],X[i],G[i]]
                active[:2*r]=value[:m]+value[m+4:]+value[m:m+4]
                for t in group:c.push(active[pos(t)])
            else:
                call(fields.checkND,n,r,x,unpack(value,n))
                active[:2*r]=value
            if r in (35,25,15,7,5,3):print("VERIFIED coupled",r,back,round(time.monotonic()-begin,1),flush=True)
        if not back:
            assert active[0]==G[34] and active[1]==X[34]
            active[0],active[1]=active[1],active[0]
            c.push(active[0])
            assert c.live==750 and c.marker==markers16(X,n)
            for i in range(35):assert active[pos(i):pos(i)+2]==[X[i][:8],G[i]]
            diag=full_phase(x[:,:35],x[:,35:],5053507)
            packops=norm(c.ops);c.ops.clear()
    assert c.live==840 and packops==norm(c.ops) and count(packops)==861 and c.peak==867
    end=unpack(active,n)
    assert np.array_equal(end,state) and np.array_equal(linked_H.backward(end),S)
    assert len(bridge['calls'])==30
    bill=count(ops)+1722+diag['T']
    assert bill==166618+19792 and qplus==2*(1349664-114832)
    noH=bill+qplus
    print("VERIFIED joint excluding H",noH,flush=True)
    if '--fast' in sys.argv:return
    report=dict(VERIFIED=dict(scope="Joined test with both selector families in the same execution. H uses word macros. One independent phase bank. No certification.",
        weighted=128,directed=114,cohort_sha256=sha(x),initial_sha256=sha(S),diag=diag,levels=levels,
        T_excluding_H=noH,arithmetic_including_F5_phase_pack=bill,remaining_selectors_both=qplus,
        known_Q=876,errors=0,unpaid_HMR=0,peak_RSS_bytes=psutil.Process().memory_info().peak_wset),
        PROJECTED=dict(H_T_both=2*3215440,T_all=noH+2*3215440,
        basis="constructive word cost only, H has no full binary implementation tested",official_score=None,build=False))
    (home/'receipts/council_chain.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
if __name__=="__main__":main()
