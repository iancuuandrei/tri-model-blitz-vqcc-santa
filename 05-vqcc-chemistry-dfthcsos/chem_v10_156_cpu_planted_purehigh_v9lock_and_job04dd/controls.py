# SPDX-License-Identifier: Apache-2.0
from emit import *
from car5_quad_143 import convert_words_to_car5
from t_hyperplane import detect_invariant_controls
def reproduce():
    z=np.load(b/'release/submission.npz')
    q=z['angle_words'].astype('u1')
    zero,err=convert_words_to_car5(q,z['tree_edges'],np.zeros((len(q),5),'u1'))
    assert err<1e-12
    car=((q[:,70:]>>6)^(q[:,70:]>>5))&1
    x,y=zero[:,65:70].copy(),zero[:,70:].copy()
    for i in range(16):
        j=i%5;bit=1<<(i//5)
        for t in range(0,len(q),16):
            sl=slice(t,t+16)
            H=bit*int(2*np.count_nonzero(y[sl,j]&bit)>=len(y[sl]))
            for a0 in (x,y):a0[sl,j]=(a0[sl,j]&(255-bit))|H
    emit('N4_1473_15_14',x^(car<<6),y^(car<<6),dict(A=1473,L=15,m=14,source='N4 B13/14'))
if __name__=='__main__':
    reproduce()
    for m in (20,16,14):
        x,y=fixture(1473,15,m,True)
        det=detect_invariant_controls(x,y)
        print('independent',m,len(det['planted_high_masks']),flush=True)
        assert len(det['planted_high_masks'])==5
        emit('independent_'+str(m),x,y,dict(A=1473,L=15,m=m,shared=False))

