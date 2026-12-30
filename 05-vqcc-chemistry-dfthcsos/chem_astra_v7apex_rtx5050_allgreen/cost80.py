# SPDX-License-Identifier: Apache-2.0
from common import *
from dfthcsos.scoreinfra.costs_prepare import SpinFreeData_V1
import csv
MAIN=[(11,128,37),(10,128,43),(9,128,45),(10,127,43),(11,127,37),(28,64,24),(24,64,24),(22,64,24),(14,96,31),(16,96,27),(11,127,42),(28,63,24),(9,127,45),(14,95,31),(16,95,27)]
TARGET=[277.67778449685113,270,243.73,243,220,195]
def csvwrite(p,rows):
    with open(p,'w',encoding='utf8',newline='') as f:
        csvout=csv.DictWriter(f,fieldnames=list(rows[0]))
        csvout.writeheader();csvout.writerows(rows)
def budget(q,nl,lam,target):
    n=math.ceil((target*1.e6/(q*lam)-nl)/2)-1
    while lam*(2*n+nl)*q>=target*1e6:n-=1
    while lam*(2*n+2+nl)*q<target*1e6:n+=1
    return n
def costs(shape,j=5,lam=46.94):
    r,b,c=shape;A=76+r*b
    p=SpinFreeData_V1(R=r,B=b,C=c,N=76,chi=10,beta=7)
    a=p.outer_state_prep_qubit_cost();z=p.inner_state_prep_qubit_cost()
    sel=(A-1).bit_length();q=int(a['persistent']+z['persistent']+7*j+max(a['temporary'],z['temporary'],128-sel-j*7))
    o,i,g=map(int,[p.outer_state_prep(),p.inner_state_prep(),p.givens_rotations()]);nl=o+i+g
    out=dict(R=r,B=b,C=c,A=A,J=j,angle_bits=7,chi=10,Q=q,T_outer=o,T_inner=i,T_givens=g,T_nl=nl,lambda_eff=lam,
        aligned_pairs=b%2==0,aligned_quads=b%4==0,aligned_octets=b%8==0 and 76%8==0)
    for t in TARGET:out['CCX_max_'+str(t)]=budget(q,nl,lam,t)
    for t in [243,220,195]:out['CCX_max_'+str(t)+'_at_46.93']=budget(q,nl,46.93,t)
    return out
if __name__=='__main__':
    data=[costs((r,b,c),j) for b in [63,64,95,96,127,128] for r in range(1,1+(2048-76)//b) for c in range(1,b+1) for j in [5,6]]
    csvwrite('cost_shapes_exact.csv',data)
    for t in MAIN:
        d=costs(t);print(t,*[d[k] for k in ('A','Q','T_nl','CCX_max_243','CCX_max_220','CCX_max_195')])
    save('results/shapes.json',dict(peak=check(),n=len(data),primary=[costs(t) for t in MAIN]))
