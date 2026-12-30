# SPDX-License-Identifier: Apache-2.0
"""Bank congruences use the full address space including the 76 one-body addresses."""
import numpy as np
from car5_quad_143 import make_car5_random_rows
from shared_residue import chart,validate
from orientation import frame
STEP=np.pi/64
arms={
 'P7_m16_35':('11_127_35',[30]*8+[16]*7),
 'P9_mix_35':('11_127_35',[30]*6+[20]*3+[16]*6),
 'P11_sota_35':('11_127_35',[30]*4+[20]*4+[16]*4+[14]*3),
 'P9_mix_37':('11_127_37',[30]*6+[20]*3+[16]*6),
 'P7_m16_12':('12_111_35',[30]*8+[16]*7),
 'dense15':('15_95_29',[30]*15),
 'shared7_37':('11_127_37',[30]*7+[16]*8),
 'suffix_first_35':('11_127_35',[30]*8+[16]*7),
 'P7_m16_37':('11_127_37',[30]*8+[16]*7),
}
def spec(tag):
    name,m=arms[tag]
    r,b,c=map(int,name.split('_'))
    power=np.array([max(0,(30-v+4-j)//5) for v in m for j in range(5)],int)
    car=make_car5_random_rows(76+r*b,seed=157)
    return name,1<<power,np.tile(car.astype(int)*64,(1,15))
def check(q,tag):
    name,stride,mid=spec(tag)
    assert q.shape==mid.shape and np.all((((q>>6)^(q>>5))&1)==mid//64)
    assert not np.any((q^q[np.arange(len(q))//16*16])&(stride-1))
    if tag.startswith('shared'):
        assert np.all(((q[:,35:70]^q[:,40:])&(stride[35:70]-1))==0)
    return int(np.count_nonzero(stride>1)*len(q))
def endpoint(theta,ed,tag):
    _,stride,mid=spec(tag)
    a=np.rint(theta/STEP).astype(int)
    assert abs(a-theta/STEP).max()<2e-8
    q=frame((a%128).astype('u1'),ed,mid[76:])[0]
    assert not np.any(((a-q)%128)[:,stride>1])
    return q

