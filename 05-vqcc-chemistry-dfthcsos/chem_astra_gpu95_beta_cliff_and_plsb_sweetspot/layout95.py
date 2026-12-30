# SPDX-License-Identifier: Apache-2.0
"""Group disjoint rotations into packets of five. Price the least stiff lanes first."""
from working_set import limit_rss
limit_rss(1040)
import numpy as np
from pathlib import Path
import states,json
from locks94 import order,rank_profile
from codes95 import chosen
HERE=Path(__file__).parent
SOURCE=HERE.parent/'chem_astra_v7apex_rtx5050_allgreen/runs/D/probe/refined'
PIN='9ca77d979d41050450ddfac165c171f584a37fb060d24f16ae5afcc7e5dc9ad4'
SPECS={
'S1_r8_12_fb2':([0]*3+[8]*12,False),
'S2_r8_14_planted':([0]+[8]*14,True),
'S3_r6_14_planted':([0]+[6]*14,True),
'S4_graded_14_planted':([0]+[6]*4+[8]*6+[10]*4,True),
'S6_r8_10':([0]*5+[8]*10,False),
'S7_r8_9':([0]*6+[8]*9,False),
'S8_r7_11':([0]*4+[7]*11,False),
'S9_split':([0,8,8,0,8,8,0,8,8,0,8,8,0,8,8],False),
'SA_r7_13':([0]*2+[7]*13,False),
'SB_r8_8':([0]*7+[8]*8,False),
'SC_graded_11':([0]*4+[6]*3+[8]*5+[10]*3,False)}
def grouping(u,w,e,widths,seed=95,budget=9500):
    m=np.eye(76);sub=np.empty((75,76))
    for k in reversed(range(75)):
        a,b=e[k];m[a]+=m[b];sub[k]=m[a]
    v=u.reshape(*w.shape[:2],76)
    z=w.transpose(0,2,1)@((v@v.transpose(0,2,1))**2)@w
    H=np.maximum(0,(w@z*w).sum(-1)).reshape(-1,1)*(u*u@sub.T)
    A=(H/(1+(H/6.5e-9)**.385)).T.copy()
    # Map degrees of freedom to sorted lane penalties. Approximate
    # fluid transitions at the third lane with 0,1,2 or 3 independent bits.
    node=[max(widths[i:i+2]) for i in range(15)]
    def cost(i,group):
        r=node[i]
        if not r:return 0.
        weight={6:[1.,.51,.045,.009,.002],7:[1.,.59,.099,.011,.002],8:[1.,.67,.184,.015,.003],
                9:[1.,.76,.29,.023,.005],10:[1.,.80,.36,.069,.009]}[r]
        return sum(x*y for x,y in zip(weight,np.sort(A[group],axis=0).sum(axis=1)))
    perm=list(order(u,w,e,sum(x>0 for x in widths)))
    # An edge may only pass earlier/later rotations on disjoint wires.
    related=(e[:,None,:,None]==e[None,:,None,:]).any(axis=(2,3))
    rng=np.random.default_rng(seed)
    scores=[cost(i,perm[5*i:5*i+5]) for i in range(15)]
    init=best=sum(scores); record=perm.copy()
    for t in range(budget):
        i,j=sorted(map(int,rng.integers(0,75,2)));l,r=i//5,j//5
        if l==r or related[perm[i],perm[i+1:j+1]].any() or related[perm[j],perm[i:j]].any():continue
        perm[i],perm[j]=perm[j],perm[i]
        u1,u2=cost(l,perm[l*5:l*5+5]),cost(r,perm[r*5:r*5+5])
        d=u1+u2-scores[l]-scores[r]
        if d<=0 or (t<.82*budget and rng.random()<np.exp(-d/(init*.002*.005**(t/budget)))):
            scores[l],scores[r]=u1,u2
            if sum(scores)<best:best=sum(scores);record=perm.copy()
        else:perm[i],perm[j]=perm[j],perm[i]
    return np.array(record),float(init),float(best)
def prepare():
    assert states.digest(SOURCE/'state.json')==PIN
    z=states.read(SOURCE);u,w,e,tie=(z[k] for k in ('u','w','edges','tie'))
    out={}
    for name,(widths,p) in SPECS.items():
        perm,start,end=grouping(u,w,e,widths)
        print(name,round(end/start,5),perm[:15],flush=True)
        out[name]=dict(widths=widths,plant=p,perm=perm.tolist(),initial_proxy=start,final_proxy=end)
    (HERE/'layouts95.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':prepare()
