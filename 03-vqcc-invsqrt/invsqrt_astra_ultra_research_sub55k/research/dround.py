# SPDX-License-Identifier: Apache-2.0
"""Change virtual carry inputs, retaining 19 quotient positions and 20-bit U.
For each join propagate a toggled incoming digit through every later division step.
The bit table is shared by the affine carry screens and the full LP tests."""
from dlast import *
from dlast_lp import parity,columns
def flipped(h,j0):
    q=h['q'].astype(I);d=2*q+1
    old=h['P'].astype(I)
    v=h['D'].astype(I)*2
    z11=1-((old>>8)&1)
    p=old&~((1<<(19-j0))-1)
    for j in range(1,19):
        t=(v<0).astype(I)
        if j==j0:
            s=t
            assert np.all(t==(1-(old>>(19-j)&1)))
        if j<=9:amount=d<<(10-j)
        elif j==10:amount=2*(q+t)
        elif j==11:amount=2*((q>>1)+(q&1))
        else:
            if j==12:v+=z11^(q&1)
            lo=(d>>(j-12))&1;hi=(d>>(j-11))&1
            r=np.where(t,hi,lo)
            if j==j0:r^=1;a=lo;b=hi
            amount=(d>>(j-10))+r
        v=M._wrap(v+(2*t-1)*amount,20-j)
        if j>=j0:p|=(v>=0).astype(I)<<(18-j)
    return p,a,b,s,z11
def keys(w,x,j):
    h=w[x-1]
    p,a,b,s,z=flipped(h,j)
    k=a|(b<<1)|(s<<2)|(z<<3)
    v=h['q'].astype(I)&127
    # earlier signs and divisor digits are already live for the HMR restoration.
    items=[s0 for s0 in range(7) if s0 not in (j-13,j-12)]
    for n,z in enumerate(items):k|=((v>>z)&1)<<(4+n)
    return p,k
def oldgate(k):return (k&1)^(((k>>2)&1)&((k^(k>>1))&1))
def archive(j):
    path=BASE/f'scratch/digit{j}.bin';dt=np.dtype([('key','<u2'),('W0','<u8'),('W1','<u8'),('ok','u1')])
    w=get()
    if not path.exists():
        a=path.with_suffix('.tmp')
        with a.open('wb') as out:
            for x in chunks(65536):
                h=w[x-1];t=np.empty(len(x),dtype=dt)
                p,k=keys(w,x,j);t['key']=k
                t['W0']=route(h['Y'].astype(I),h['k'].astype(I))
                t['W1'],t['ok']=design(w,x,p)
                t.tofile(out)
        a.replace(path)
    return np.memmap(path,mode='r',dtype=dt,shape=(N,))
def fullscan(j):
    f=archive(j);w=get()
    n=10 if j==12 else 9;maxk=1<<n
    cert=json.loads((BASE/'receipts/phase_stream_candidates.json').read_text())['full_checks']['y0^k0^k1']
    mod=cert['mods'][:];mod[0]-=1<<28
    worst=np.full((2,maxk),1<<62,I);idx=worst*0;bad=idx[0].copy()
    fail=np.zeros_like(worst)
    for x in chunks(131072):
        t=f[x-1];k=t['key'].astype(I)
        np.add.at(bad,k,1-t['ok'])
        for m in (0,1):
            W=t['W'+str(m)]
            y=refs()[x-1,1].view(I)-np.abs(err(w,W,x)+subset_sum(W,mod))
            np.minimum.at(worst[m],k,y)
            ii=(y==worst[m,k]);idx[m,k[ii]]=x[ii]
            np.add.at(fail[m],k,y<0)
    assert worst[0].min()==61576744
    for m in (0,1):
        ids=np.flatnonzero(idx[m]>0);xx=idx[m,ids]
        theta=f['W'+str(m)][xx-1]
        assert np.all(worst[m,ids]==refs()[xx-1,1].view(I)-np.abs(err(w,theta,xx)+subset_sum(theta,mod)))
    fit=[]
    for b in range(1<<(n+1)):
        if j==12 and b&1:continue
        L=np.array([(int(i)&b).bit_count()&1 for i in range(maxk)])^(b>>n)
        alt=L^oldgate(np.arange(maxk))
        inv=int(np.dot(alt,bad));viol=int(np.dot(alt,fail[1]))
        mask=np.where(alt,worst[1],worst[0])
        fit.append([inv,viol,int(mask.min()),b])
    print(j,'illegal',int(bad.sum()),'best',sorted(fit)[:5],flush=True)
    write(f'upround{j}',dict(digit=j,N=N,n=n,worst=worst.tolist(),idx=idx.tolist(),fail=fail.tolist(),bad=bad.tolist(),ranked=sorted(fit)))
if __name__=='__main__':
    for j in map(int,sys.argv[1:]):fullscan(j)
