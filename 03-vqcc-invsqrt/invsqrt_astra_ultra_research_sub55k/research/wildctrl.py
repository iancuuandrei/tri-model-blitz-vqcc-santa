# SPDX-License-Identifier: Apache-2.0
"""Dynamic rounding control. The decision is a parity on all already
revealed numerator signs, d and k. The unreleased MU0 bit stays free."""
from wildcasc import *
from soft65 import slacks
def calc(rows,d):
    a,b=slacks(vars0(rows),d)
    return np.maximum(a,b)
def extract(z0,z,j,delayed=False):
    # Complete omitted rows from either branch using the screening threshold
    # only when the L1 movement of the phase coefficients permits it.
    x=np.union1d(z0['x'],z['x'])
    y=np.searchsorted(x,z0['x']);w=np.searchsorted(x,z['x'])
    a=np.full(len(x),1<<60,I);b=a.copy()
    # Read the exact predecision parity for every affected row. Both
    # choices share the same prefix at the point of the modified control.
    ctl=np.zeros(len(x),I)
    ctl[w]=z['ctl']
    t=j if j<20 else j-20
    first=7 if j<20 else 12
    if j<20:
        add=t+11
        d=z0['D'].astype(I)^np.maximum(z0['k'].astype(I)-7,0)
        prefix=(d>>(18-t))&((1<<t)-1)
        key=(z0['q'].astype(I)&127)|(prefix<<7)|(z0['k'].astype(I)<<(t+7))|1<<add
        valid=x[y]!=4
    else:
        add=t+10
        prefix=(z0['P'].astype(I)>>(19-t))&((1<<t)-1)
        key=(z0['q'].astype(I)&127)|(prefix<<7)|(np.minimum(z0['k'],7).astype(I)<<(t+7))|1<<add
        valid=np.ones_like(y,bool)
    present=ctl[y]!=0
    assert np.array_equal(ctl[y][present&valid],key[present&valid]),(j,ctl[y][:3],key[:3])
    ctl[y[~present]]=key[~present]
    return x,y,w,ctl
def linear(x,m,b):
    s={};miss=0
    for i in range(len(x)):
        q=int(m[i]);k=int(b[i])
        while q:
            h=q&-q
            if h not in s:s[h]=(q,k);break
            v,g=s[h];q^=v;k^=g
        if not q and k:miss+=1
    out=0
    for i in sorted(s,reverse=True):
        c,k=s[i]
        if ((out&c).bit_count()&1)!=k:out|=i
    return dict(rank=len(s),conflicts=miss,mask=out)
def screen():
    z0=terms(1)
    profiles={'inc':read('key11_basis')['model']['fit']['mods'],'new':read('wvs1')['winner']['fit']['mods'],'relaxed':read('wco_1')['winner']['mods']}
    d0=np.array(profiles['inc'],I)
    results={}
    for j in list(range(7,18))+list(range(32,39)):
        z=terms(50+j)
        x,m,n,ctrl=extract(z0,z,j)
        app={}
        for name,d in profiles.items():
            shift=int(np.sum(np.abs(d0-d)))
            a=np.full(len(x),190000000-shift,I)
            b=np.full(len(x),165000000-shift,I)
            a[m]=calc(z0,d)
            b[n]=calc(z,d)
            cols=[]
            for g in (0,15,30,38,42,45):
                forced=np.minimum(a,b)<int(g*1e6)
                e=np.flatnonzero(forced);ans=linear(x[e],ctrl[e],(a[e]<b[e]).astype(I))
                ans.update(goal=g,fixed=len(e),impossible=int((np.maximum(a,b)<g*1.e6).sum()),require=int(np.sum(a<g*1.e6)),delta=shift)
                cols.append(ans)
            app[name]=cols
        results[j]=app
        print(j,[(s,[c['rank'],c['conflicts'],c['require'],c['impossible']]) for s,c in [('i0',app['inc'][0]),('new42',app['new'][4]),('opt40',app['relaxed'][3])]],flush=True)
    write('wildctrl',dict(stage='current 16th row omitted, one tap in DIV1 or DIV2',data=results))
if __name__=='__main__':screen()
