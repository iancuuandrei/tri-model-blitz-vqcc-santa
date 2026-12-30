# SPDX-License-Identifier: Apache-2.0
import continuous as m
from continuous import *
if __name__=='__main__':
    for shape in sys.argv[1:]:
        m.start=time.monotonic()
        K,r,b,c=map(int,shape.split('_'))
        ix,H,meta=design(K,r,b)
        z=np.load('chem/A_'+shape+'.npz')
        d,W=z['D'],z['W'];history=[]
        for i in range(3):
            d,W,hist=solve(d,ix,W,150)
            W=als(d,ix,c,4,W)
            history.extend(hist)
            report('cont_'+shape+'_'+str(i),d,ix,H,W,meta,history)

