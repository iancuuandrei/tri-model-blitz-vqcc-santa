# SPDX-License-Identifier: Apache-2.0
"""All-input calibration on the four-bit cyclic low lanes, including every small x."""
from dense import *
import sys

def trailing(y,k):
    lo=np.zeros(len(y),dtype=np.int64)
    for j in range(10):
        b=(y>>(4*(j//4)+(j-k)%4))&1 if j<8 else 1
        lo|=(b*(k>j)).astype(np.int64)<<j
    return lo

def compare(f,steer=True):
    work=ROOT.parent/'work'
    C=dense()
    with np.load(work/f'front{f}.npz') as art:k,q,p=[art[i] for i in ('k','q','p')]
    if steer:
        x=np.arange(1,256,dtype=np.int32)
        kk,v,_,b,*_=front(x,f)
        p[:255]=divide(b^((kk==8)|(kk==9)).astype(np.int32),2*v+1,8,1)[0]
    with np.load(work/'ref.npz') as art:tar,tol=art['target'],art['tol']
    h=p/float(1<<25)
    base=round(float(np.mean((1<<27)*(3/8*h**2+5/16*h**3+35/128*h**4)-C[p+262144])))
    del h
    records=[]
    for off in (0,-1):
        u=2*p+C[p+262144]+base+off
        if steer:u[:255]^=(k[:255]>=9).astype(np.int32)
        y,_=main(q,u)
        assert np.all((u>=-524288)&(u<524288)&(y>=1<<25)&(y<1<<26))
        junk=trailing(y,k)
        rec=dict(f=f,steer=steer,base=base,offset=off,u=[int(u.min()),int(u.max())],y=[int(y.min()),int(y.max())])
        for nr in (32,33):
            r=fit(y,k,tar,tol,nr,junk=junk)
            rec[str(nr)]=r
            print(f,steer,off,nr,r['margin'],r['charge'],r['worst'],flush=True)
        records.append(rec)
        (work/f'rotated{f}_{int(steer)}.json').write_text(json.dumps(records,indent=2))
if __name__=='__main__':compare(int(sys.argv[1]),'--plain' not in sys.argv)

