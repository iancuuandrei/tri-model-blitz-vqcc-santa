# SPDX-License-Identifier: Apache-2.0
"""Search low-width XOR/product controls on the complete quotient-prefix care set."""
from decisions import synth
from prefix import anf
from core import *
import json,itertools
def table():
    v=np.repeat(np.arange(128,dtype=np.int64),1024)
    d=257+2*v
    u=np.tile(np.arange(-512,512,dtype=np.int64)<<10,128)
    sel=(u<=(1<<27)//(d-1)+16)&(u+1023>=-(1<<27)//(d+1)-16)
    v,d,u=v[sel],d[sel],u[sel]
    acc=(1<<27)+u
    signals={'v'+str(j):v>>j&1 for j in range(7)}
    for t in range(18,9,-1):
        s=(acc<0).astype(np.int64)
        signals['s'+str(t)]=s
        signals['w'+str(t+9)]=1-s
        for i in range(19,24): signals['r%d_%d'%(t,i)]=acc>>i&1
        acc-=(1-2*s)*(d<<t)
    return signals
def search():
    s=table()
    bits=['v'+str(i) for i in range(6,-1,-1)]
    found={}
    for name,y,us,zs,budgets in [
       ('frame14',s['s14'],bits,['r13_23','r13_22','r13_21','r13_20'],[(3,2),(4,2),(5,2)]),
       ('w23',s['w23'],bits,['w22','w21','w20','w19'],[(3,2),(4,2),(5,2)]),
       ('w22',s['w22'],bits,['w21','w20','w19'],[(5,2),(6,2),(7,2)]),
       ('q18',s['v3'],['v2','v1','v0'],['w25','w24','w23','w22','w21','w20','w19'],[(5,2),(6,2),(7,2)])
    ]:
        candidates=[]
        for i in range(1,len(zs)+1):
            for j in range(0,len(us)+1):
                keys=us[:j]+zs[:i]
                vals=[s[k] for k in keys]
                xs=sum(v<<r for r,v in enumerate(vals))
                ids,index,inv=np.unique(xs,return_index=True,return_inverse=True)
                if np.any(y[index][inv]!=y):continue
                cols=[v[index] for v in vals]
                candidates.append((keys,cols,y[index]))
                print('support',name,keys,len(ids),anf(cols,y[index],3),flush=True)
                break
        for gates,hidden in budgets:
            p=None
            for keys,cols,t in sorted(candidates,key=lambda u:len(u[0])):
                if len(keys)>8:continue
                p=synth(cols,t,gates,limit=900,internal=hidden)
                if p:break
            if p:
                p['inputs']=keys
                found[name]=p
                print('match',name,p,flush=True)
                (ROOT/'tmp'/f'alternative_{name}.json').write_text(json.dumps(p,indent=2))
                break
if __name__=='__main__':search()
