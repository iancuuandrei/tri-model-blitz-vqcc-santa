# SPDX-License-Identifier: Apache-2.0
"""Compact atlas extraction, nominal scenarios and J break-even checks."""
from sub200_atlas import *
def catalogue():
    scan={}
    count=0
    narrow=[10**9,0]
    for z in records():
        b,r,c,t,p,h=z.astype(np.int64).T
        a=76+r*b
        q5,_=expand(z,5)
        q4,_=expand(z,4)
        mask=(a>=1501)&(a<=1840)&(r*np.minimum(b,c)>=290)
        if not mask.any():continue
        assert np.all(q5[mask]-q4[mask]==7)
        delta=((q5-q4)*(t+6434)-1)//(2*q4)
        assert np.all((q4*(t+6434+2*delta)<q5*(t+6434))&(q4*(t+6434+2*(delta+1))>=q5*(t+6434)))
        count+=int(mask.sum())
        narrow=[min(narrow[0],int(delta[mask].min())),max(narrow[1],int(delta[mask].max()))]
    cases=[(24,32,17),(24,33,17),(24,47,16),(24,47,17),(27,47,18),(28,47,19),(30,47,16),(30,47,19),(32,47,18),(28,47,22),(30,47,20),(32,47,19),(34,47,18),(18,63,23),(21,63,22),(24,63,20),(22,63,24),(26,63,20),(18,63,26),(15,95,26),(16,95,26),(15,95,29),(24,63,24)]
    for s in cases:
        key='%d_%d_%d'%s
        e=row(*s)
        alt=row(*s,lam=46.86)
        t,q=e['T_nl'],e['Q']
        other=[]
        for j in [1,2,3,4,5,6]:
            v=row(*s,j)
            v['extraCCX_vs_J5_3217']=((q-v['Q'])*(t+6434)-1)//(2*v['Q'])
            other.append(v)
        scan[key]=dict(main=e,at_4686=alt,J=other)
    # Full specified B=47 rectangle at both nominal and illustrative lambda.
    with open('B47.csv','w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['lambda_eff',*row(24,47,16).keys()])
        writer.writeheader()
        for lam in (47,46.86):
            for r in range(24,39):
                for c in range(16,27):
                    for j in range(1,7):
                        writer.writerow(dict(lambda_eff=lam,**row(r,47,c,j,lam)))
    frontier=[]
    for j in range(1,7):
        grid=[row(r,47,c,j) for r in range(24,39) for c in range(16,27)]
        for p in (3205,3217,3603):
            for g in TARGET:
                valid=[z for z in grid if z[f'ccx{g}']>=p]
                best=max([z['RC'] for z in valid],default=0)
                frontier.append(dict(j=j,p=p,goal=g,count=len(valid),max_rank=best,best=[z for z in valid if z['RC']==best]))
    save('catalogue.json',dict(selected=scan,window_count=count,extra_p4_range=narrow,frontier=frontier,peak_RSS=peak()))
    print('J4',count,narrow,'peak',peak())
if __name__=='__main__': catalogue()
