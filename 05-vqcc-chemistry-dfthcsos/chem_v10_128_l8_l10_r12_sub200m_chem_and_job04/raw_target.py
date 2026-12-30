# SPDX-License-Identifier: Apache-2.0
"""Independent streamed FCIDUMP check. No full N^4 allocation."""
from campaign import *
from dfthcsos.scoreinfra import reference as ref
def pair(i,j):return max(i,j)*(max(i,j)+1)//2+min(i,j)
def run():
    path=ref.check_fcidump()
    f=ref.load_fixed_shifts()
    s=full(f['Hsym_lower'].astype(np.float32).astype(float)*S)
    beta=float(f['H1_I'])-.5*np.trace(s)
    h=np.zeros((76,76))
    z=np.zeros((D,D),'f4')
    count=0
    with path.open() as fp:
        for line in fp:
            if '&END' in line:break
        for line in fp:
            tok=line.split()
            if not tok:continue
            val=float(tok[0])
            a,b,c,d=[int(t)-1 for t in tok[1:]]
            if d>=0:
                x,y=pair(a,b),pair(c,d)
                z[x,y]=z[y,x]=val
                count+=1
            elif b>=0:h[a,b]=h[b,a]=val
            else:ecore=val
    for i in range(76):
        for j in range(76):
            h[i,j]-=.5*sum(float(z[pair(i,k),pair(k,j)]) for k in range(76))
    bdelta=float(abs(h-56.5*s+beta*np.eye(76)-base).max())
    gdelta=float(abs(ref.UPPER_ENERGY-ecore+113*beta-g0))
    m=np.load(MP,mmap_mode='r')
    mx=0.
    for i in range(0,D,96):
        sl=slice(i,i+96)
        a=z[sl].astype(float)
        a+=.5*((I[sl]==J[sl])[:,None]*s[I,J]+s[I[sl],J[sl],None]*(I==J))
        a*=S[sl,None]*S
        mx=max(mx,float(abs(a-m[sl]).max()))
    emit('raw_target',dict(M_max=mx,base_max=bdelta,g0_abs=gdelta,entries=count,fcidump=sha(path),shifts=sha(ref.PACKAGED_FIXED_SHIFTS)))
    assert mx<1e-13 and bdelta<1e-12 and gdelta<1e-10
if __name__=='__main__':run()
