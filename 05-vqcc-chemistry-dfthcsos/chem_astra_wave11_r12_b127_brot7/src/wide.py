# SPDX-License-Identifier: Apache-2.0
from fresh import *
from common import init,clear,hub,sensitivity
if __name__=='__main__':
    init()
    M=np.load('reference.npz')['v']
    u,w=loadvw('wide')
    u,w=cone_step(M,u,w,12500,'wide2')
    print('wide2','IPR',(1/(u**4).sum(2)).mean(),flush=True)
    clear()
