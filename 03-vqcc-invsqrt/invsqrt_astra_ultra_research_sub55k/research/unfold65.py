# SPDX-License-Identifier: Apache-2.0
"""Invert the delayed-low continued-root map on the *encoded* DIV2 dividend.
A flag in an unrecovered sign is allowed to pass through the inverse prefix.
The landing syndrome is measured relative to affine loaded values at rows 6 and 5.
"""
from ride65 import *
from collections import Counter
def invert(q,D):
    ss={1:1-((D>>17)&1),**{j:(D>>(18-j))&1 for j in range(2,19)}}
    step0={};low=(ss[6]^ss[5])+2*(ss[6]^ss[4])
    for j in range(5,18):
        def digit(k):
            t=k-6+j
            if k==13-j:return 1
            if t>=0:return q>>t&1
            return 1-ss[-t] if -t<=j else 0
        start=-2 if j==5 else -3 if j==6 else -5
        cin=digit(-3) if j==5 else ss[6] if j==6 else np.where(ss[6]==ss[j],digit(-7),digit(-6)) if j<17 else digit(-6)
        price=sum(digit(h)<<(h+5) for h in range(start,14-j))+(cin<<(start+5))
        delta=(2*ss[j]-1)*price;step0[j]=delta
        if j>=7:low=(low+delta)&3
    r=low+4*ss[18]
    states={17:r}
    for j in range(17,4,-1):
        if j==6:r=r&-4
        if j==5:r=r&-8
        w=20-j
        r=((r-step0[j])&((1<<w)-1))+(ss[j]<<w)
        states[j-1]=r
    return ss,states,step0
def run():
    x,k,q,r=small();d,v,s=ride(q,r)
    ss,states,step0=invert(q,d)
    assert np.all(((states[5]>>2)&1)==(1^s[5]^s[4]))
    assert np.all(((states[4]>>3)&3)==1+2*(1^s[4]^s[3]))
    profiles=[]
    for mask in range(1,8):
        D=d^mask;s2,z,zz=invert(q,D)
        delta=M._wrap((z[5]-states[5])>>2,13)
        delta2=M._wrap((z[4]-states[4])>>3,13)
        print(mask,'all',Counter(delta.tolist()),'k8',Counter(delta[k==8].tolist()),'k9',Counter(delta[k==9].tolist()),flush=True)
        profiles.append(dict(mask=mask,dr=delta.tolist(),dr2=delta2.tolist()))
    doc=[]
    model=controls();mods=np.array(model['fit']['mods'],I)
    h=variant(6)
    for m in range(1,4):
        dd=d^m
        t=profiles[m-1]
        z1,z2,z3,addr,p=state(q,dd,k,x,h,mods,False)
        for ix in range(63):
            doc.append(dict(x=ix+1,m=m,slack=int(z1[ix]),ideal=int(z2[ix]),D=int(d[ix]),R=int(states[5][ix]>>2),
                diff0=t['dr'][ix],diff1=t['dr2'][ix]))
    print('raw',[(w['x'],w['D']&7,w['R']&7,w['diff0'],w['diff1'],int(w['slack']/1e9))for w in doc if w['m']==2 and w['x']in range(4,16)])
    write('unfold65',dict(profiles=profiles,rows=doc))
if __name__=='__main__':run()
