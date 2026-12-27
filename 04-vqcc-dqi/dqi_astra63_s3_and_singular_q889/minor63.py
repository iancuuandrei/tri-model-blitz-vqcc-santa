# SPDX-License-Identifier: Apache-2.0
"""Order-free rational-approximation certificates for the failed prefix."""
from pathlib import Path
import sys,json
home=Path(__file__).resolve().parent
sys.path.insert(0,str(home/'src'))
import diagnose63 as d
from diagnose63 import M,v
read=lambda p: json.loads((home/p).read_text())
def kernel(G,F,t):
    # N < t, D <= t, N = G D mod F. The high coefficients must vanish.
    cols=[]
    H=M.pmod(G,F)
    for _ in range(t+1):
        cols.append((H+[0]*len(F))[t:len(F)-1])
        H=M.pmod([0]+H,F)
    assert len(cols)==t+1 and all(len(c)==t+2 for c in cols)
    piv={};null=[]
    for i,c in enumerate(cols):
        w=[int(i==j) for j in range(len(cols))]
        for k in sorted(piv):
            a,b=piv[k];r=c[k]
            if r:
                c=[u^M.mul(r,v) for u,v in zip(c,a)]
                w=[u^M.mul(r,v) for u,v in zip(w,b)]
        if any(c):
            j=next(j for j in range(len(c))if c[j])
            fac=M.inv(c[j])
            piv[j]=[M.mul(fac,x) for x in c],[M.mul(fac,x) for x in w]
        else:
            assert any(w)
            N=M.trim(M.pmod(M.pmul(G,w),F));assert len(N)<=t
            null.append(dict(denominator=M.trim(w),numerator=N))
    return dict(shape=[t+2,t+1],rank=len(piv),null=null)
def certify(r,seq,t):
    d.order=seq
    G=v.data8([None]+r["shifted"])[0]
    F=[1]
    for j in range(t+1):F=M.pmul(F,v.C.q(v.SLOT_NODE[j]))
    return dict(factor=F,**kernel(G,F,t))
def main():
    ctrl=read('src/receipts/isolation63.json')
    b=read('sparse/receipts/isolation63.json')
    hd=read('hoist/receipts/isolation63.json')
    cs=read('src/tmp/controls.json')
    ex=read('sparse/receipts/extra63.json')
    rows=[]
    for r,t,seq in [(cs[1],28,ctrl['control_order']),(cs[2],6,ctrl['control_order']),(cs[4],18,ctrl['control_order']),
                   (ex[1]['case'],19,ctrl['proposed_order']),(ex[2]['case'],5,b['proposed_order'])]:
        rec=dict(batch=r['batch'],lane=r['lane'],w=r['weight'],s=t,order=seq)
        for tag,order in [('origin',seq),('hoist',hd['proposed_order'])]:
            rec[tag]=certify(r,order,t)
            print(r['batch'],tag,t,rec[tag]['shape'],rec[tag]['rank'],len(rec[tag]['null']))
        rows.append(rec)
    (home/'minor63.json').write_text(json.dumps(rows,indent=2))
if __name__=="__main__":main()
