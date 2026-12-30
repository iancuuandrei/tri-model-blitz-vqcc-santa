# SPDX-License-Identifier: Apache-2.0
"""Free or coupled changes of the two dormant numerator digits. Score the
terminal words after both changes and track the exact value of each tap."""
from mux4lp import *
from time_span import Lin,pack
def duo(t,x,z,mods):
    a=t[x-1];q=a['q'].astype(I);u=a['U'].astype(I)
    k=a['k'].astype(I);y,r=main4(q,u^z)
    W=route(y,k).astype(U)
    err=((W<<28)+(a['oct'].astype(U)<<61)-refs()[x-1,0]).view(I)+subset_sum(W,mods)
    good=(y>>25)==1
    return np.where(good,refs()[x-1,1].view(I)-np.abs(err),-(1<<61)),W
def trunc():
    keys=[tuple(k) for k in read("bus_start")["columns"]]
    return [k for k in keys if k[1]!=23 or k[0]=='post14']
def decide(matrix,index,goals):
    piv={};hi=1<<matrix.shape[1];m=hi-1
    problems=[]
    for i,b in zip(index,goals):
        x=int.from_bytes(matrix[int(i)].tobytes(),'little')|(int(b)<<matrix.shape[1])
        v=x&m
        while v:
            a=v&-v
            if a not in piv:piv[a]=x;break
            x^=piv[a];v=x&m
        if not v and x:problems.append(int(i))
    return len(piv),len(problems)
def ml(table,forced,des):
    p={};bad=[]
    for i in forced:
        x=int.from_bytes(table[i].tobytes(),'little');b=int(des[i])
        while x:
            t=x&-x
            if t not in p:p[t]=(x,b);break
            c,r=p[t];x^=c;b^=r
        if not x and b:bad.append(i)
    return len(p),len(bad)
def inspect():
    t=table()
    mods=read('key11_basis')['model']['fit']['mods']
    S=np.empty((N,4),I)
    for x in chunks(65536):
        for j in range(4):S[x-1,j]=duo(t,x,j,mods)[0]
    idx=np.flatnonzero(S.min(axis=1)<=145000000)
    print('sensitive',len(idx),'ideal',int(S.max(axis=1).min()),flush=True)
    data={};a=S[idx]
    for g in (2,1,3):
        ks=[k for k in trunc() if k not in [('post1',i)for i in range(24)] and k!=('seed',1)]
        if g!=2:ks=trunc()
        if g!=2:ks=[k for k in ks if k[0]!='post1' and k!=('seed',1)]
        M=boolmat(t,idx+1,ks)
        u=t['U'][idx].astype(I)
        uv=np.column_stack([u&1,(u>>1)&1,((u>>1)^u)&1]).astype(np.uint8)
        q=np.array([(int(i)&g).bit_count()&1 for i in range(4)])
        w=np.column_stack([np.max(a[:,q==j],axis=1) for j in (0,1)])
        c=np.argsort(w.min(axis=1))
        data[g]=[]
        for basis in range(3):
            offset=uv[:,g-1]^uv[:,basis]
            tab=np.packbits(M,axis=1,bitorder='little')
            rec=[]
            for margin in (0,20,40,47,50,53,60,65,75,90,110,130):
                f=c[w.min(axis=1)[c]<margin*1000000]
                b=(w[:,0]<w[:,1]).astype(np.uint8)^offset
                rank,bad=ml(tab,f,b)
                rec.append(dict(margin=margin,count=len(f),rank=rank,miss=bad,need=int(b[f].sum()),impossible=int(np.sum(w.max(axis=1)<margin*1.e6))))
            print(g,basis+1,'size',M.shape[1],[(r['margin'],r['count'],r['rank'],r['miss'],r['need']) for r in rec if r['margin']in (0,40,47,50,60)],flush=True)
            data[g].append(rec)
    write('wildduo',dict(count=N,keys=ks,ideal=int(S.max(axis=1).min()),at=int(S.max(axis=1).argmin()+1),constraints=data))
if __name__=='__main__':inspect()
