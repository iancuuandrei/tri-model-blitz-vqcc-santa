# SPDX-License-Identifier: Apache-2.0
"""Search low-width sign decoders for compressed inverse prefix arithmetic."""
from high import *
from collections import Counter
def restricted(v,m,f):
    ids,idx,inv=np.unique((v<<1)|m,return_index=True,return_inverse=True)
    if not np.all(f[idx][inv]==f):return None
    good=[]
    for w in range(7,0,-1):
        p=(v>>(7-w))<<1|m
        k,sel,ix=np.unique(p,return_index=True,return_inverse=True)
        if not np.all(f[sel][ix]==f):break
        q=basis((v[sel]>>(7-w)),[m[sel]],f[sel],['r'])
        good.append((w,len(k),q))
    return good
def inspect():
    v,u,pos=source()
    table={}
    for t in (16,15,14):
        a,b,f,acc=pos[t];c=pos[t-1][0]
        g=(acc>=0).astype(I)
        tab=[]
        for mask in range(1,1<<(24-t)):
            w=mask<<t
            sig=np.zeros_like(f)
            for i in range(t,24):
                if (w>>i)&1:sig^=(c>>i)&1
            r=restricted(v,sig,g)
            if r:
                best=min(r,key=lambda z:(z[2]['degree'],z[0],z[1]))
                tab.append((best[2]['degree'],best[0],best[1],mask,best[2].get('terms',[])))
        print(t,'candidates',len(tab),'best',sorted([n[:4] for n in tab])[:6],'top',next((n[:4] for n in tab if n[3]==1<<(23-t)),None),flush=True)
        table[t]=sorted(tab)
    write('frame_inverse',dict(sign=table,cases=len(v)))
if __name__=='__main__':inspect()
