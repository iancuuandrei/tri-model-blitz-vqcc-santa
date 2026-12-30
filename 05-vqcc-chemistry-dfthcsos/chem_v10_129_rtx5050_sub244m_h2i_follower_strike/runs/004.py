# SPDX-License-Identifier: Apache-2.0
from waves import *
for name,beta,base in [('fixed2',5e-6,'fixed'),('micro',1.8e-6,'mild')]:
    q,e,w,o=source('fixed')
    if base=='mild':q[N:]=source('mild')[0][N:]
    x=p.chem
    x.e=e
    log('before_fit',name=name,**metrics(p,q,e,w,o))
    w,o,st=co.fit(x,q,w,o,280,18.,beta,.01991)
    log('fit',name=name,**st)
    endpoint(p,name,q,e,w,o,spec100,{10,12,14},6,.00055)
