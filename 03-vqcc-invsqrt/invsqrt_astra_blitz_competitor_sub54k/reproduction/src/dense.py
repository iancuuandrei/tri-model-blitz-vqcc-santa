# SPDX-License-Identifier: Apache-2.0
"""Arithmetic-only recheck of the lab's S=(16,15) delta/d proposal.
This intentionally does not claim that a collision-free function has an affordable reversible emitter.
"""
import json
from model import *
from opt import fit

def dense():
    p=np.arange(-262144,262144,dtype=np.int32)
    a=p*0
    q=(p&524287)^262143
    for j in range(2,16):
        for i in range(1,min(j,17-j)):
            match=1-(((q>>(19-i))^(q>>(19-j)))&1)
            a+=match<<(16-i-j)
            if i+j<16:a+=match<<(15-i-j)
    h=((p>>14)+.5)/(1<<11)
    a+=np.floor((1<<30)*(5/16*h**3+35/128*h**4)+.5).astype(np.int32)
    return (a+4)>>3

def screen(f,steer=True):
    work=ROOT.parent/'work'
    C=dense()
    with np.load(work/f'front{f}.npz') as art:
        k,q,p=[art[i] for i in ('k','q','p')]
    if steer:
        x=np.arange(1,256,dtype=np.int32)
        kk,v,_,b,*_=front(x,f)
        p[:255]=divide(b^((kk==8)|(kk==9)).astype(np.int32),2*v+1,8,1)[0]
    with np.load(work/'ref.npz') as art:tar,tol=art['target'],art['tol']
    h=p/float(1<<25)
    base=round(float(np.mean((1<<27)*(3/8*h**2+5/16*h**3+35/128*h**4)-C[p+262144])))
    del h
    reachable=np.unique(p)
    full=2*reachable+C[reachable+262144]
    print('reachable',len(reachable),'collisions',len(reachable)-len(np.unique(full)),flush=True)
    records=[]
    for off in (-1,0):
        u=2*p+C[p+262144]+base+off
        if steer:u[:255]^=(k[:255]>=9).astype(np.int32)
        y,_=main(q,u)
        rec=dict(f=f,steer=steer,base=base,offset=off,u=[int(u.min()),int(u.max())],y=[int(y.min()),int(y.max())],
                 collisions=len(reachable)-len(np.unique(full)))
        if np.all((u>=-524288)&(u<524288)&(y>=1<<25)&(y<1<<26)):
            for nr in (32,33):
                rec[str(nr)]=fit(y,k,tar,tol,nr)
                print(rec['f'],off,nr,rec[str(nr)]['margin'],rec[str(nr)]['charge'],flush=True)
        else:print('outside',rec,flush=True)
        records.append(rec)
        (work/f'dense{f}_{int(steer)}.json').write_text(json.dumps(records,indent=2))
if __name__=='__main__':
    import sys
    screen(int(sys.argv[1]),'--plain' not in sys.argv)

