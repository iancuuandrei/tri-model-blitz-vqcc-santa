# SPDX-License-Identifier: Apache-2.0
"""Decode all requested thresholds over a shared binary tree.
Only the ancestors of a requested output are materialized. Each
nontrivial node costs one CCX. Its phase is settled while its two
parent thresholds still exist. Uses the R20 24-wire crossing.
"""
from crossing import *

def forest(s,d,limits):
    assert len(d)==4
    keep={}
    closers=[]
    def compute(k):
        assert 0<k<16
        if k in keep:return keep[k]
        j=(k&-k).bit_length()-1
        left,right=k-(1<<j),k+(1<<j)
        lo=compute(left) if left else None
        hi=compute(right) if right<16 else None
        z=s.alloc(1);keep[k]=z
        bit=d[j]
        if k==8:
            s.cx(bit,z);s.x(z)
            def clear():
                s.x(z);s.cx(bit,z);s.release(z)
        else:
            def controls():
                if hi is None:s.x(lo)
                elif lo is not None:s.cx(lo,hi)
                s.x(bit)
            sel=lo if hi is None else hi
            controls();s.ccx(sel,bit,z);controls()
            if lo is not None:s.cx(lo,z)
            def clear():
                if lo is not None:s.cx(lo,z)
                controls()
                ms=s.hmr(z);s.pay_cz(ms[0],sel,bit);s.settle(ms)
                controls()
        closers.append(clear)
        return z
    out=[compute(k) for k in limits]
    def finish():
        for close in reversed(closers):close()
    return out,finish

def thresholds(s,m,d):
    return forest(s,d,[m-1-i for i in range(nr.r_cap(m))])

def check_thresholds():
    planes=[sum(1<<j for j in range(16) if j>>i&1) for i in range(4)]
    rows=[]
    for m in range(2,18):
        sim=g.ExactGateSim(planes+[0]*861,16,24,865)
        before=sim.v.copy()
        out,end=thresholds(sim,m,list(range(4)))
        assert [sim.v[z] for z in out]==[(1<<(m-1-i))-1 for i in range(nr.r_cap(m))]
        ref=0
        for i,z in enumerate(out):
            mask=((0x55ad + 347*i)*m)&65535
            sim.cz(z,(i%4),mask);ref^=mask&sim.v[z]&planes[i%4]
        end()
        assert sim.v==before and sim.phase==ref
        sim.check_clean()
        assert sim.hmr_checked_lanes==16*sim.next_mid and sim.t_count()==sim.next_mid
        rows.append(dict(m=m,n=len(out),T=sim.t_count(),scratch=sim.peak-865,signs=sim.hmr_checked_lanes))
    assert max(r['scratch'] for r in rows)<=10
    print('VERIFIED thresholds on all clocks and all d',rows,flush=True)
    return rows

def optimized(s,w,reverse):
    return sweep(s,w,reverse,tail_op=partial(crossing,decoder=thresholds))

if __name__=='__main__':
    rows=check_thresholds()
    ans=study(optimized,'--fast' in sys.argv)
    if ans is not None:finish20('thresholds',dict(**ans,decoder=rows))
