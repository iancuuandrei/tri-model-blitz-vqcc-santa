# SPDX-License-Identifier: Apache-2.0
from retire36 import *
ws=witnesses()
for j in [3,39,155,304,329,1661]:
    g,o,b0,idx=shortened(ws[j])
    p=graph(g,o)[0]
    print(j,p[:2],p[2])
    if j in [155,1661]:print(g)
