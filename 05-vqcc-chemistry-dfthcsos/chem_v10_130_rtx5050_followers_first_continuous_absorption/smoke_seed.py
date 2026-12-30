# SPDX-License-Identifier: Apache-2.0
"""Local shape-only test input. This is not a job_02 checkpoint."""
from common import *
from chemistry import Chemistry
with np.load('inputs/push24_4.npz') as z:
    u,w=z['U'],z['W']
c=Chemistry()
g=(u@u.swapaxes(1,2))**2
d,v=np.linalg.eigh(w.swapaxes(1,2)@g@w)
w,o,m=c.correct(u,w@v[:,:,2:],iterations=80,spin=8)
folder=ROOT/'smoke_inputs'
folder.mkdir(exist_ok=True)
np.savez(folder/'24_63_22.npz',U=u,W=w,H2_I=o,H1_I=c.fixed['H1_I'],Hsym_lower=c.fixed['Hsym_lower'])
print(m,peak())
