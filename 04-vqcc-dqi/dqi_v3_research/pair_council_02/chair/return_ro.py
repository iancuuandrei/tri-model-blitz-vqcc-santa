# SPDX-License-Identifier: Apache-2.0
"""Independent retained-norm audit of the proposed rational representation.
The y word is explicitly NOT erased. Both directions have external y at the interface.
"""
import json,sys,time,hashlib
import numpy as np
from collections import Counter
import psutil
from boolean import bits,frob
from retain import Retain,verify
from tree import Update,check_physical
from check import root, old, weighted, pack, terms, exp
log=np.zeros(4096,dtype=np.int32)
log[exp[1:]]=np.arange(4095)
def mult(a,b):
    v=exp[1+(log[a]+log[b])%4095]
    v[(a==0)|(b==0)]=0
    return v
def extra():
    x=np.zeros((36,35),dtype=np.uint16)
    g=np.zeros_like(x)
    for k in range(1,36):
        pts=np.arange(1,k+1,dtype=np.uint16)
        x[k,35-k:]=pts
        for i,v in enumerate(pts):
            q=sum(int(log[v^w]) for w in pts if w!=v)
            g[k,35-k+i]=exp[1+(-q)%4095]
    return np.column_stack((x,g))
class Rational(Update):
    def __init__(self,n):
        super().__init__()
        self.n=n
        self.exchanges=[]
    def add(self,a,b):
        for j in range(12):a[j]^=b[j]
        self.ops['CX']+=12
    def add_square(self,a,b):
        for j in range(12):
            for k in bits(frob(1<<j)):
                a[k]^=b[j]
                self.ops["CX"]+=1
    def times(self,a,y,b,t=0):
        self.add_product(y,t,b,a,("ordinary" if not t else "Frobenius"))
    def transfer(self,sigma,h,y,om,divide):
        # Both extra input words are spectators. The denominator is live at this step.
        C=Retain([sigma,h,y,om],self.n,terms)
        C.scale(C.words[0],[C.words[1]],divide)
        C.stage("in_place_transfer")
        info=C.result()
        assert info["Q"]==876 and info["T"]==117
        self.ops.update(info["ops"])
        self.exchanges.append(info["ledger_sha256"])
        assert [C.v[i] for i in C.words[0]]==sigma
        assert [C.v[i] for i in C.words[2]]==y
        assert [C.v[i] for i in C.words[3]]==om
        self.peak=max(self.peak,info['Q'])
        return [C.v[i] for i in C.words[1]]
    def tail(self,s,y,out):
        self.times(out,y,s[-1])
        if len(s)==1:self.add_square(out,y)
        else:self.times(out,y,s[-2],1)
    def absorb(self,s,o,y,h):
        # X and g are unmodified inputs to this Python simulator. All live-word
        # operations below implement logical overwrites via static assignment.
        k=len(s)
        self.add(s[0],y)
        for j in range(1,k):self.times(s[j],y,s[j-1])
        self.add(o[0],h)
        for j in range(1,k):self.times(o[j],h,s[j-1])
        o.append(self.transfer(s[-1],h,y,o[0],False))
        for j in reversed(range(1,k+1)):self.times(o[j],y,o[j-1])
        v=[0]*12
        self.tail(s,y,v)
        for j in reversed(range(2,k)):self.times(s[j],y,s[j-2],1)
        if k>=2:self.add_square(s[1],y)
        s.append(v)
        # Now y is still present. The caller must implement selection/erasure
        # before reusing its 12 wires. This remains a separate unresolved boundary.
    def split(self,s,o,y):
        v=s.pop()
        k=len(s)
        if k>=2:self.add_square(s[1],y)
        for j in range(2,k):self.times(s[j],y,s[j-2],1)
        self.tail(s,y,v)
        assert not any(v)
        for j in range(1,k+1):self.times(o[j],y,o[j-1])
        h=self.transfer(s[-1],o.pop(),y,o[0],True)
        for j in reversed(range(1,k)):self.times(o[j],h,s[j-1])
        self.add(o[0],h)
        for j in reversed(range(1,k)):self.times(s[j],y,s[j-1])
        self.add(s[0],y)
        return h
def run(fast=False):
    begin=time.monotonic()
    verify();check_physical()
    data=weighted(small=fast,full=True)
    ref=json.loads((root/'receipts'/'chain_space.json').read_text(encoding="utf-8"))["VERIFIED"]
    if not fast:assert hashlib.sha256(data.tobytes()).hexdigest()==ref['pair_sha256']
    data=np.vstack((data,extra()))
    X=data[:,34::-1];G=data[:,69:34:-1];n=len(data)
    Y=pack(X);H=pack(G)
    # Independent reference, direct recurrence on polynomial coefficients, constant term included.
    sg=np.zeros((36,n),dtype=np.uint16);sg[0]=1
    om=np.zeros((35,n),dtype=np.uint16)
    s=[Y[0][:]];o=[H[0][:]]
    f=Rational(n);b=Rational(n)
    zero_zero=0
    for i in range(35):
        y,h=X[:,i],G[:,i]
        for j in range(i,-1,-1):
            if j:om[j]^=mult(y,om[j-1])
            om[j]^=mult(h,sg[j])
            sg[j+1]^=mult(y,sg[j])
        if i:
            f.absorb(s,o,Y[i],H[i])
            zero_zero+=int(np.sum((y==0)&(X[:,i-1]==0)))
        assert s==pack(sg[1:i+2].T) and o==pack(om[:i+1].T)
    print("VERIFIED RO all prefixes",n,"one-way",f.ops["CCX"],flush=True)
    for i in reversed(range(1,35)):
        h=b.split(s,o,Y[i])
        assert h==H[i]
    assert s==[Y[0]] and o==[H[0]]
    assert b.ops==f.ops and b.st==f.st and f.peak==b.peak==876
    assert f.ops["CCX"]==101082 and f.st["ordinary"]==1751 and f.st["Frobenius"]==561
    assert f.st["ordinary"]+f.st["Frobenius"]==2312
    assert len(set(f.exchanges))==len(set(b.exchanges))==1
    phase=ref["cost_by_stage"]["diagonal_from_verified_field_scan"]
    packing=ref["cost_by_stage"]["pack"]+ref["cost_by_stage"]["unpack"]
    partial=2*f.ops["CCX"]+phase+packing
    R0=json.loads((old/'obstructions.json').read_text(encoding='utf-8'))['VERIFIED']['R0']
    v={"scope":"Rational prefix block with the position supplied to split or left live after absorption. No selector or phase correction for erasing y. The HMR checks below concern only actual inner transfers.",
       "n":n,"weighted":0 if fast else 102400,"shared_directed":0 if fast else 40,"additional_all_weights":36,
       "regular_products":f.st['ordinary'],"square_products":f.st['Frobenius'],"transfers_per_direction":34,
       "zero_over_zero_calls_per_direction":zero_zero,"local_Q_if_position_supplied_or_left_live":f.peak,
       "ops_each_direction":dict(f.ops),"T_per_direction":f.ops["CCX"],"delta_against_member_T_per_direction":f.ops['CCX']-109956,
       "pending_position_bits_per_level":12,"position_levels":34,"value_mismatches":0,"inner_HMR_errors":0,
       "weighted_inner_HMR_coefficients_both_directions":0 if fast else 2*f.ops['HMR']*102400,
       "transfer_hashes":[f.exchanges[0],b.exchanges[0]],"peak_RSS_bytes":psutil.Process().memory_info().peak_wset,
       "seconds":round(time.monotonic()-begin,3)}
    report={"VERIFIED":v,"PROJECTED":{"combined_alternative_subtotal_without_position_and_representation_conversions":partial,
       "remaining_exclusive":{q:290e9/R0/q**2-partial for q in (876,877,889)},
       "global_Q":None,"total_score":None,"eligible":False}}
    if not fast:(root/'receipts'/'return_ro.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,indent=2))
if __name__=="__main__":run('--quick' in sys.argv)
