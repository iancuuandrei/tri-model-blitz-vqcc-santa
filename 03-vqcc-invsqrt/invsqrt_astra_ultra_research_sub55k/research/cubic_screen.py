# SPDX-License-Identifier: Apache-2.0
"""Sensitivity of the reversible cubic table to cheaper bit-level encodings.
Addresses are the folded magnitude and sign. Keep all P and U positions."""
from guide import *
from dlast import valid,route
from hsearch import spec
from scale import cols
def detail(q):
    # q = high signed 12-bit T = P >> 7
    mag=(q^(q>>15))>>8
    s=(q<0).astype(I)
    cub=(1-2*s)*np.asarray([0,0,0,1,1,3,4,7],I)[mag]
    parity=np.zeros_like(q)
    def z(i):
        return s if i==1 else (~q>>(12-i))&1
    base=np.full(len(q),2048,I)
    for i in range(1,13):
        for j in range(i+1,13):
            if i+j<=13:base-=(z(i)^z(j))<<(13-i-j)
    raw=base+cub-3
    assert np.array_equal((raw&-2)|(q&1),correction()[q+2048])
    return mag|s<<3,base,cub,raw
def cheap_tables():
    t=np.arange(-2048,2048,dtype=I)
    mag,base,cub,raw=detail(t)
    old=correction()
    return t,mag,base,cub,raw,old
def screen():
    w=get()
    t,code,base,cub,raw,old=cheap_tables()
    # Under one signed offset in {-4,..4}, test every row and either
    # low sign. Separate fixed current LP losses from immutable rows.
    mod=np.array(json.loads((BASE/'receipts/bus_winner.json').read_text())['winner']['fit']['mods'],I)
    choices={}
    for fixed in (-4,-2,0,2,4):
        stats=np.zeros((32,6),I)
        index=np.zeros((32,2),I)
        stats[:,3:5]=1<<62
        for x in chunks(65536):
            h=w[x-1];q=h['q'].astype(I);k=h['k'].astype(I);u=h['U'].astype(I)+fixed
            p=h['P'].astype(I)
            group=(code[(p>>7)+2048]<<1)|(raw[(p>>7)+2048]&1)
            ok=valid(p,u)
            np.add.at(stats[:,0],group,1);np.add.at(stats[:,1],group,~ok)
            ww=[];sl=[]
            for j in (0,1):
                y,r=main(q,u^j)
                W=route(y,k).astype(U);ww.append(W)
                e=((W<<28)+(h['oct'].astype(U)<<61)-refs()[x-1,0]).view(I)
                s=refs()[x-1,1].view(I)-np.abs(e+subset_sum(W,mod))
                sl.append(s)
            best=np.maximum(*sl);hard=np.where(ww[0]==ww[1],best,1<<62)
            np.add.at(stats[:,2],group,best<0);np.add.at(stats[:,5],group,hard<0)
            for i,z in enumerate([best,hard]):
                np.minimum.at(stats[:,i+3],group,z)
                loc=z==stats[group,i+3];index[group[loc],i]=x[loc]
        choices[fixed]=dict(stats=stats.tolist(),idx=index.tolist())
        print(fixed,'hard fails',int(stats[:,5].sum()),'any valid',np.flatnonzero((stats[:,5]<5)&(stats[:,1]==0)).tolist(),flush=True)
    # A full sign-magnitude cube deviation k translates into only a parity
    # dependent even low-P offset, check this projection on the full T domain.
    individual={}
    for c in range(16):
        ans=[]
        for shift in range(-4,5):
            n1=0;n2=0;n3=0
            for b in (0,1):
                diff=(b+shift)&-2
                st=choices[diff]['stats'][2*c+b]
                n1+=st[1];n2+=st[2];n3+=st[5]
            ans.append([shift,n1,n2,n3])
        individual[c]=ans;print('address',c,[e for e in ans if e[2]<15 and not e[1]],flush=True)
    write('cubic_screen',dict(N=N,calibration=mod.tolist(),records=choices,signed_offset_by_address=individual))
if __name__=='__main__':screen()
