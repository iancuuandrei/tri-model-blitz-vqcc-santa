# SPDX-License-Identifier: Apache-2.0
from opt import *
import sys
def accurate(t,cb=5):
    m=(t*128+64)/(1<<25)
    return (1<<27)*(3/8*m**2+5/16*m**3+35/128*m**4)
def curve(t,mode=0,cb=5,off=0,split=8):
    z=(t*(1<<(split-1))+(1<<(split-2)))/float(1<<25)
    h=((t>>(20-cb-split))+0.5)/(1<<(6+cb))
    if cb==0:h=z
    a=(1<<27)*(3/8*z*z+5/16*h**3+35/128*h**4)
    if mode==1:
        a=(1<<27)*(3/8*z*z)+np.rint((1<<27)*(5/16*h**3+35/128*h**4))
    if mode==2:
        a=pair(t,cube=cb,off=0,parity=False)-6.5
    return (np.rint((a+off-(t&1))/2).astype(np.int32)*2+(t&1))
def tries(f=4):
    pth=ROOT.parent/'work'
    a=np.load(pth/f'front{f}.npz');k,q,p=(a[i] for i in ('k','q','p'))
    b=np.load(pth/'ref.npz');tar,tol=b['target'],b['tol']
    t=np.arange(-2048,2048)
    for mode,cb,off in [(0,0,2.5),(0,5,2.5),(0,0,2),(0,0,1.5),(0,6,2.5),(0,5,2)]:
        C=curve(t,mode,cb,off)
        u=2*p+C[(p>>7)+2048]; y,v=main(q,u)
        err=((y.astype(np.uint64)<<(k.astype(np.uint64)+28))-tar).view(np.int64)
        print(f,mode,cb,off,u.min(),u.max(),y.min(),y.max(),(abs(err)>tol).sum(),np.argmax(abs(err)-tol)+1,flush=True)
        for nr in (33,32):
            z=fit(y,k,tar,tol,nr,fast=True);print(nr,z.get('margin'),z.get('upper'),flush=True)
if __name__=='__main__':tries(int(sys.argv[1]))

