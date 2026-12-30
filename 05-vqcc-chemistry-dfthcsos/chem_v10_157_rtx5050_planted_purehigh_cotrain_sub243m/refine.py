# SPDX-License-Identifier: Apache-2.0
"""Retain every word on the dense15 H1 screen and refit the physical factors."""
from finish import *
p=Path('checks/H1-dense15.npz')
z=np.load(p)
q,e,w=z['angle_words'],z['tree_edges'],z['W']
o=z['H2_I']-w.sum(1)
raw=rawmodel(e)
best=1e6
for n,alpha,eta,cut in [(180,2.,4.e-7,.0205),(240,6.,2.e-7,.01985),(250,15.,6.e-8,.01992)]:
    w,o,_=co.fit(raw,q,w,o,n,alpha,eta,cut)
    m=screen(raw,q,e,w,o)
    log('H1_fit',**m)
    loss=max(m['e1_mHa'],m['e2_mHa'])
    if loss<best:
        export('H1-refit',q,e,w,o)
        best=loss
