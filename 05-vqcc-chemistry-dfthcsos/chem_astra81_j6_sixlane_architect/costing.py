from common import *
from dfthcsos.scoreinfra.costs_prepare import SpinFreeData_V1
def pricing(shape,J,ccx=0,lam=46.93):
    r,b,c=shape;A=76+r*b
    t=SpinFreeData_V1(R=r,B=b,C=c,N=76,chi=10,beta=7)
    o=t.outer_state_prep_qubit_cost();i=t.inner_state_prep_qubit_cost()
    q=o['persistent']+i['persistent']+7*J+max(o['temporary'],i['temporary'],128-math.ceil(math.log2(A))-7*J)
    nl=t.outer_state_prep()+t.inner_state_prep()+t.givens_rotations()
    z=dict(shape='/'.join(map(str,shape)),Q=int(q),Tnl=int(nl),normalization=lam,model_M=(nl+2*ccx)*q*lam/1.e6)
    for target in [195,220]:z[f'budget_{target}']=math.ceil((target*1.e6/(q*lam)-nl)/2)-1
    return z
