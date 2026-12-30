# SPDX-License-Identifier: Apache-2.0
"""A complete r=5 step. Imports Neon's in-place five-word map, replaces the r5 XOR and q^2 split.
Both comparisons use actual rational numerators, with the original and the reweighted boundaries.
"""
from numerator import Fused, correct, count, live, max_block, home, ad
from collections import Counter
import json,sys,psutil,time
from pathlib import Path
from q2chain import pack,unpack,vmul,inputs,directed,sha,read,np
from anchors import factors
neon=home.parent/'pair_council_04'/'neon_quintic'
sys.path.insert(0,str(neon))
from f5_gate import F5Circuit
record=read(neon/'receipt.json')
def five(t,n,back):
    assert live(5)==765
    c=F5Circuit(t,n,max_spare=111,base_live=live(5),hash_events=True)
    c.run_F5(reverse=back)
    z,b=c.export()
    ref=record['inverse' if back else 'forward']
    for k in ('T','Q','ops','ledger_sha256'):assert b[k]==ref[k]
    return z,b

def stage(t,n,back):
    # N,D -> N',b,v,a,u,C. The only data besides these ten words are spectators.
    if not back:
        qp,part=five(t[5:],n,False)
        t=t[:5]+qp
    w=Fused(t,n,5);w.boundary=765
    if not back:
        N=w.words[:5];s,p=w.words[5:7];ext=w.words[7:]
        w.divide(ext,s,p,False)
        w.add(s,N[-1]);w.add(p,N[-2]);w.divide(N,s,p,False)
        F=N[2:]
        packet=[s,p,N[1],N[0]]
        w.convert(packet,False,"sp",n)
        b,u,a,v=packet
        w.two_values(ext,a,b,u,v,False)
        correct(w,F,ext,a,b,u,v)
        p=w.product(a,0,b,0)
        w.add(a,b);w.merge(ext,b,p,max_block(5,12));w.add(a,b)
        w.erase_p(p,a,b)
        out,bill=w.finish(F+[b,v,a,u]+ext)
    else:
        F=w.words[:3];b,v,a,u=w.words[3:7];ext=w.words[7:]
        p=w.product(a,0,b,0);w.add(a,b)
        w.divide(ext,b,p,False)
        w.add(a,b);w.erase_p(p,a,b)
        correct(w,F,ext,a,b,u,v)
        w.two_values(ext,a,b,u,v,True)
        packet=[b,u,a,v]
        w.convert(packet,True,"sp",n)
        s,p=packet[:2]
        N=[packet[3],packet[2]]+F
        w.merge(N,s,p,max_block(5,0))
        w.add(s,N[-1]);w.add(p,N[-2])
        w.merge(ext,s,p,max_block(5,0))
        mid,bill=w.finish(N+[s,p]+ext)
        d,part=five(mid[5:],n,True)
        out=mid[:5]+d
    ops=Counter(part['ops'])+Counter(bill['ops'])
    assert count(ops)==(11210 if back else 11223)
    assert bill["T"]==(1363-126 if back else 1278)
    return out,dict(T=count(ops),Q=max(part['Q'],bill['Q']),ops=dict(ops),
           F5_T=part['T'],arithmetic_T=bill["T"],F5_trace=part["ledger_sha256"])

def basis(x,g):
    # Successive insertion, with implicit leading D coefficient and explicit zero padding.
    num=[];d=[np.ones(len(x),np.uint16)]
    for a,b in zip(x.T,g.T,strict=True):
        z=np.zeros_like(a)
        num=[vmul(c,a)^u^vmul(v,b) for c,u,v in zip(num+[z],[z]+num,d,strict=True)]
        d=[vmul(c,a)^u for c,u in zip(d,[z]+d[:-1],strict=True)]+[d[-1]]
    return pack(np.column_stack(num+d[:-1]))
def main():
    fast="--fast" in sys.argv
    data=directed() if fast else inputs()
    n=len(data);z=factors()
    logs={}
    for name,w in [('one',np.ones(4096,np.uint16)),('AB',vmul(z^2,z^4))]:
        x=data[:,30:35].copy();g=vmul(data[:,65:70],w[x])
        t=basis(x,g);rest=basis(x[:,2:],g[:,2:])
        dst=rest[:3]+pack(np.column_stack((x[:,1],g[:,1],x[:,0],g[:,0])))+rest[3:]
        if not fast:
            c=read(home/'receipts'/'numerator_chain.json')
            assert sha(unpack(t[5:],n)[:102440])==c['cuts']['5'][0]
            assert sha(unpack(rest[3:],n)[:102440])==c['cuts']['3'][0]
        out,fwd=stage(t,n,False)
        assert out==dst
        rev,back=stage(out,n,True)
        assert rev==t
        logs[name]=dict(forward=fwd,inverse=back,total_T=fwd["T"]+back["T"],net_added_T=19792,
            HMR_coefficients_weighted=102400*(fwd['ops']['HMR']+back['ops']['HMR']),D5_sha256=sha(unpack(t[5:],n)),
            input_sha256=sha(unpack(t,n)),output_sha256=sha(unpack(out,n)))
        print("VERIFIED r5",name,n,fwd["T"],back["T"],flush=True)
    if fast:return
    assert sha(data[:102440])==c['pair_sha256']
    info=dict(scope='Full reversible arithmetic and F5 on the two r=5 numerator boundaries. No CPU selectors in this step.',
        weighted=102400,common_directed=40,additional_directed=n-102440,cohort_sha256=sha(data[:102440]),
        layouts=logs,errors=0,unpaid_HMR=0,peak_RSS_bytes=psutil.Process().memory_info().peak_wset)
    (home/'receipts/quintic.json').write_text(json.dumps(dict(VERIFIED=info),indent=2)+'\n',encoding='utf-8')
if __name__=="__main__":main()
