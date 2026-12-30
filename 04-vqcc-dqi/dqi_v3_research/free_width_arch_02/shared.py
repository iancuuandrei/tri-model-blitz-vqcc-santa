# SPDX-License-Identifier: Apache-2.0
"""Shared inputs for the right child, all arrays in increasing z order.
Reference transforms in this file are for comparison only."""
from pathlib import Path
import sys
ROUND=Path(__file__).resolve().parent
OLD=ROUND.parent/'free_width_arch_01'
sys.path.insert(0,str(OLD/'chair'))
from core import (np, M, mul, I, S, sq, p, prod, plus, degree, lift, pop, sha, digest,
                  read, batches, limits, score, COST, S3, R0, cert, poly, stress)
from lifting import convergents, rational, resize, series
from direct import special,divide_one
from cross import front
from council import dp as optimistic_dp
def source():
    s=np.load(OLD/'tmp'/'S.npy',allow_pickle=False,mmap_mode='r')
    assert s.shape==(102414,70) and sha(s)=='70d5835bf7d6fb007428f18b599f5f2e9524ee8e3843b6589165b11ee27d40ac'
    return s
def directed():
    return np.column_stack([s for _,_,s in special()]+[np.zeros((70,1),np.int32)]).T.astype(np.uint16)
def packets(s):
    """From a (70, batch) array, yield (ids,N1,D1,P1,Q1,E) by normal cut. Only D1,Q1,E are live inputs to the right child."""
    for ids,n,d,p1,q in convergents(s[:36],18):
        t=s[:,ids];m=len(n)
        if m:
            e=prod(d,t)[2*m:70]
            assert np.array_equal(e,front.residual(n[::-1],d[::-1],t[2*m:],False))
            assert np.array_equal(q,front.flip(d[::-1],n[::-1])[::-1])
        else:e=t
        assert e.shape[0]==70-2*m and not e[:18-m].any()
        yield ids,n,d,p1,q,e
def oracle(d,q,e):
    """Full series for *testing only*. No candidate may receive this array."""
    den=np.zeros_like(e);den[0]=1
    if len(q):den[2:]=prod(q,e)[:len(e)-2]
    return series(prod(d,e)[:len(e)],den,len(e))
def right_reference(d,q,e):
    return rational(oracle(d,q,e),len(e)//2)
def whole_reference(s):
    return rational(s,35)
def entry_budget(q=889,goal=300):
    b,res=divmod(q-840,12)
    req=(43-res+11)//12
    child=lambda t:84*optimistic_dp(t,b,req)[0]+176*t
    left,right=child(18),child(17)
    assert left+right==118552 if q==889 else True
    # Refresh model only. Fixed left price and fixed root price are explicit hypotheses.
    front_cap=goal*1e9/R0/q**2-COST-S3
    return dict(Q=q,goal_B=goal,left_T=left,right_T=right,root_except_EF_T=44016,DN_exclusive_T=front_cap,
                replace_tail_and_right_exclusive_T=front_cap-left-44016,replace_tail_only_T=front_cap-left-right-44016)
