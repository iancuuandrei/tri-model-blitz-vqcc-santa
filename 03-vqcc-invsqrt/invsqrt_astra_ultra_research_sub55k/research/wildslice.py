# SPDX-License-Identifier: Apache-2.0
"""What survives the last use of v[0] in MAIN? Use the actual tapered
remainder to distinguish the two adjacent divisor bins."""
from wildcasc import *
def controls():
    return read('key11_basis')['model']['taps']
def run():
    t=table();info=controls()
    dsets={}
    for j in (3,4,5,6,7):
        dsets[j]=[np.full(128,1<<44,I),np.full(128,-1,I),np.zeros(128,I),np.zeros(128,I)]
    from tail_degree import t5
    for x in chunks(65536):
        f=t[x-1];q=f['q'].astype(I);v=q&127
        u=f['U'].astype(I)^express(f,info)
        yy,r=t5(q,u,3)
        y,rr=main4(q,u)
        for j in range(3,8):
            low=7-j
            assert np.array_equal(y>>low,yy)
            code=((y>>low)<<(low+2))|(r&((1<<(low+2))-1))
            a,b,c,d=dsets[j]
            np.minimum.at(a,v,code);np.maximum.at(b,v,code)
            z=code==a[v];c[v[z]]=x[z]
            z=code==b[v];d[v[z]]=x[z]
            if j<7:
                sign=(r<0).astype(I);w=q*2+1;off=int(j==6)
                add=(w>>(j+1+off))+((w>>(j+off))&1)
                r=M._wrap(r+(2*sign-1)*(add<<off),9-j)
                yy=2*yy+(r>=0)
        assert np.array_equal(rr,r)
    data={}
    for j,(lo,hi,xlo,xhi) in dsets.items():
        first=lo[::2];last=hi[1::2]
        gap=first-last
        bad=np.flatnonzero(gap<=0)
        print(j,'gap',int(gap.min()),'bad',len(bad),'first',[(int(k),int(last[k]),int(first[k]),int(xlo[2*k]),int(xhi[2*k+1])) for k in bad[:3]])
        trials=[]
        for cut in range(7):
            a=lo>>cut;b=hi>>cut
            T=b[1::2]+1
            invalid=np.count_nonzero(a[::2]<T)
            limit=max(int(np.max(b[::2]-T)),int(np.max(T-a[1::2])))
            width=limit.bit_length()+1
            trials.append(dict(cut=cut,collision_intervals=invalid,bits=width,bounds=T.tolist()))
        print([(z['cut'],z['collision_intervals'],z['bits'])for z in trials],flush=True)
        data[j]=dict(lo=lo.tolist(),hi=hi.tolist(),ixlo=xlo.tolist(),ixhi=xhi.tolist(),gap=int(gap.min()),trials=trials)
    write('wildslice',dict(rows=N,cases=data))
if __name__=='__main__':run()
