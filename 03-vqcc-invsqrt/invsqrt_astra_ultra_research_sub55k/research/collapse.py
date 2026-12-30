# SPDX-License-Identifier: Apache-2.0
"""Search for transient nonlinear aliases of the high MAIN accumulator."""
from high import *
from collections import Counter
def survey():
    v,u,pos=source()
    table=[]
    for t in (16,15,14,13):
        for label,word in [('pre',pos[t][0]),('post',pos[t][1])]:
            for i in range(19,24):
                if i==23 and t<16:continue
                idx=[j for j in range(16,24) if j!=i]
                a=basis(v,[(word>>j)&1 for j in idx],(word>>i)&1,['r'+str(j) for j in idx])
                if a['degree']<4:print(t,label,i,a['degree'],len(a.get('terms',[])))
                table.append([t,label,i,a])
    write('collapse',dict(fit=table,rows=len(v)))
if __name__=='__main__':survey()
