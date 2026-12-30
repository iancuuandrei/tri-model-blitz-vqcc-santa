# SPDX-License-Identifier: Apache-2.0
from dual import minimum,np
if __name__=='__main__':
    f=np.load('reference.npz')
    den,g=minimum(f['a'],float(f['g0']),v=f['v'],steps=500)
    print('density gap estimate',g,flush=True)
    np.save('density.npy',den)
