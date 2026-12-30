# SPDX-License-Identifier: Apache-2.0
"""A complete alias-cascade check for a natural x=4 target and shifted terminal class codes.
Both fixed calibrated low-bit labels and their local LP relaxation are reported."""
from wildpivot import *
from soft65 import slacks
def assess(name='key12',source=1):
 t=alltable(source);model=read(name+'_basis')['model'];base=terms(source)
 idx=set([j-1 for j in range(255+1) if j]+[j-1 for j,s in model['fit']['support']])
 d=model['fit']['mods'];tab=base['x'].astype(I)-1;idx.update(tab.tolist())
 h=np.fromfile('scratch/wild_key11.bin','<i4',4096,offset=264)
 tcopy=t[:255].copy()
 vectors=[]
 for b0 in (0,1,2,3):
    q=128;k=9;D=131071^b0
    p=int(M.quotient(M.div2(np.array([q],I),np.array([D],I))[0])[1][0])
    u=2*p+h[(p>>7)+2048];r=tcopy[3:4].copy();r['U']=u;r['oct']=0;r['q']=128
    for b in (0,1):
        a,bits=main4(r['q'].astype(I),r['U'].astype(I)^b)
        r['W'+str(b)]=route(a,r['k'].astype(I))
    z=sorted(idx);a=t[z].copy();a[3]=r[0]
    c=express(a,model['taps']).astype(bool);W=np.where(c,a['W1'],a['W0'])
    ref=refs()[z]
    E=((W<<28)+(a['oct'].astype(U)<<61)-ref[:,0]).view(I)
    T=ref[:,1].view(I)
    w4=int(W[3]);fixed=T-np.abs(E+subset_sum(W,d))
    A=solve_lp(W,E,T,33,True)
    sel=np.flatnonzero(a['W0']==a['W1']);B=solve_lp(W[sel],E[sel],T[sel],33,True)
    print(b0,p,u,w4,int(fixed[3]),int(A['upper']),int(B['upper']),flush=True)
    vectors.append(dict(code=b0,quotient=p,numerator=int(u),W=w4,fixed_slack=int(fixed[3]),
        attainable_upper=A['bound'],relaxed=B['bound'],constraints=len(z),singles=len(sel),
        dual=[(z[j]+1,m,r)for j,m,r in A['dual']],relaxed_dual=[(z[sel[j]]+1,m,r)for j,m,r in B['dual']]))
 write('aliasflow_'+name,dict(from_model=name,details=vectors))
if __name__=='__main__':assess()
