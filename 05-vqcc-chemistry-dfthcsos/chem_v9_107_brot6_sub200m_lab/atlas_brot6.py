# SPDX-License-Identifier: Apache-2.0
from lab import *
import csv,functools
from costs_prepare import SpinFreeData_V1
# Exact verifier resource terms with 128 qubits allowed per loader.
def row(R,B,C,J,lam=47):
    D=R*B; A=D+N;RC=R*C; s=(A-1).bit_length()
    f=SpinFreeData_V1(R,B,C,N,10,6)
    o=f.outer_state_prep_qubit_cost();i=f.inner_state_prep_qubit_cost()
    b2=(B-1).bit_length()+11
    k=f.find_qroam_size_to_minimize_global_temp_ancilla(b2)
    per=o['persistent']+i['persistent']+6*J
    tmp=max(o['temporary'],i['temporary']);assert tmp>=128-s-6*J
    q=per+tmp
    ot,it,gt=f.outer_state_prep(),f.inner_state_prep(),f.givens_rotations()
    t=ot+it+gt
    # Conditional projection, paired mixed terms in a 3+8 split.
    # The last XOR also unloads the full previous batch when padded.
    h=(A+7)//8; L=(75+J-1)//J
    def proxy(r):return h-9+4+(7*r+1)//2+3
    r=5*J
    c=proxy(r)*L; c25=proxy(25)*L
    out=dict(R=R,B=B,C=C,J=J,D=D,RC=RC,A=A,k2_T=min(k,B.bit_length()-1),k2_Q=k,
             T_outer=ot,T_inner=it,T_givens=gt,T_nl=t,Q_persistent=per,Q_tmp=tmp,Q=q,
             TnlQ=t*q,loaders=L,active=r,pass_projected=c,pass_r25=c25,
             score_projected=lam*q*(t+2*c),score_r25=lam*q*(t+2*c25),
             score_plus10=lam*q*(t+2*(c+10*L)))
    for budget in (200,190,180,175):
        for l in (lam,48):
            # exact strict inequality, integer CCX/pass
            v=((budget*10**6-1)//(q*l)-t)//2
            assert l*q*(t+2*v)<budget*10**6<=l*q*(t+2*v+2)
            out['max'+str(budget)+('_lam48' if l==48 else '')]=v
    return out
def main():
    bs=(15,23,31,47,63,79,95,111,127)
    rows=[row(r,b,c,j) for b in bs for r in range((999+b)//b,2000//b+1)
          for c in range((299+r)//r,900//r+1) for j in (4,5,6)]
    rows.sort(key=lambda t:(t['score_projected'],-t['RC'],-t['D']))
    def output(name,table):
        with open(name,'w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(table)
    output('atlas.csv',rows)
    # Pareto set under larger D, larger RC and smaller projected score.
    best=np.zeros(2002,dtype=int);pf=[]
    for a in rows:
        if best[a['D']]>=a['RC']:continue
        best[:a['D']+1]=np.maximum(best[:a['D']+1],a['RC']);pf.append(a)
    output('pareto.csv',pf)
    def top(mind=0,minrc=0,j=5):
        t=[];seen=set()
        for a in rows:
            if a['D']<mind or a['RC']<minrc or (j and a['J']!=j) or a['B'] in seen:continue
            t.append(a);seen.add(a['B'])
            if len(t)==5:return t
        return t
    examples=[row(r,b,c,5) for r,b,c in [(36,31,18),(28,47,18),(24,63,24),(15,95,29),(11,127,42),(9,127,48),(28,63,24),(15,127,32)]]
    data=dict(assumed_lambda_eff=47,model_sha256=sha(VER/'scoreinfra'/'costs_prepare.py'),count=len(rows),pareto=len(pf),
              strict_top5_J5=[a for a in rows if a['J']==5][:5],top5_by_B_J5=top(),top5_all_J=top(j=None),
              top5_ge1425_ge430=top(1425,430),examples=examples,
              by_J={j:{b:sum(a['J']==j and a['score_projected']<b*1e6 for a in rows) for b in (175,180,190,200)} for j in (4,5,6)},peak_bytes=peak())
    save('atlas.json',data)
    for k in ('strict_top5_J5','top5_by_B_J5','top5_all_J','top5_ge1425_ge430','examples'):
        log(k,[(a['R'],a['B'],a['C'],a['J'],a['T_nl'],a['Q'],a['max200'],a['max180'],a['pass_projected'],a['score_projected']) for a in data[k]])
    log(len(rows),len(pf),data['by_J'])
if __name__=='__main__':main()

