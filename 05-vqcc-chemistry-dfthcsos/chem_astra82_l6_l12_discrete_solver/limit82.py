# SPDX-License-Identifier: Apache-2.0
from structured82 import *
if __name__=='__main__':
    x=inputs();src='end16'
    z=np.load('tables/'+src+'.npz');w=z['W'];o=z['H2_I']-w.sum(1)
    q,w,o,fit=stable(x,z['angle_words'],w,o,65,its=150,alpha=.075,frac=.003,eta=1.1e-6,rounds=10)
    save('results/limit_fit.json',fit)
    polish(x,q,w,o,16,12,1,src,'limit16',20,.03)

