# SPDX-License-Identifier: Apache-2.0
"""Verified linear upper certificates shared by all designs having the
same observations at the support rows. Only the k=0 rows constrain this LP.
The y25 selector is the independent intercept. Other scales are relaxed."""
from rotation import *
import struct,itertools
AT=np.dtype([('pos','i8'),('x','i4'),('n','i4'),('code','i4'),('cover','i4'),('word','i4'),('base','i4'),('slack','i8')])
raw=np.memmap(BASE/'scratch/atom32.bin',mode='r',dtype=AT)
NOPT=1<<17;MASK=(1<<NOPT)-1
F=(BASE/'scratch/rowcloud.bin').open('rb')
bitsets=[]
for i in range(17):
    m=int.from_bytes(np.packbits((np.arange(NOPT)>>i)&1,bitorder='little'),'little')
    bitsets.append([MASK^m,m])
@lru_cache(1400)
def expand(c,b):
    if not c:return MASK
    a=c&-c
    return bitsets[a.bit_length()-1][int(bool(a&b))]&expand(c^a,b&~a)
def enc(w,m):
    return ((w+m)>>1)if m<2 else ((w>>2)<<2)+[0,1,1,2][w&3]
def coverage(row):
    pos,x,n,m,c,k,base,s=map(int,row.tolist())
    if c==NOPT:return MASK
    F.seek(pos);buf=F.read(8+20*n)
    assert struct.unpack_from('<ii',buf)==(x,n)
    out=0
    for care,b,p,y0,y1 in struct.iter_unpack('<IIiii',buf[8:]):
        if not y0 or enc(y0,m)!=k or enc(y1,m)!=k:continue
        out|=expand(care,b)
    assert out.bit_count()==c
    return out
def data(A):
    m=int(A['code'][0]);z=A['word'].astype(I);v=refs()[A['x']-1]
    if m==2:
        # Two independent corrections on the non-base trit labels.
        w=(z>>2)|((z%4==1).astype(I)<<24)|((z%4==2).astype(I)<<25)
        E=((z>>2)<<30)-v[:,0].view(I);C=26
        assert np.all((w>>23)&1)
    else:
        w=z
        E=(w<<29)-v[:,0].view(I);C=25
        assert np.all((w>>24)&1)
    return w.astype(U),E,v[:,1].view(I),C
def sample(m):
    A=raw[raw['code']==m]
    s=A['slack'].astype(float)*1.e-6
    c=A['cover'].astype(float)/NOPT
    print(m,len(A),'floor',s.min(),'univ',s[c==1].min(),flush=True)
    for k in (0,25,100,1000,1e4,1e9):
        r=s+k*(1-c)
        p=A[np.argsort(r)[:500]]
        print('k',k,'R',p['cover'].min(),p['cover'].max(),'p0',sum(p['base']))
    J=A[c==1]
    t=solve_lp(*data(J),True)
    print('upper universal',t['bound'],len(t['dual']))
    for j in (0,1):
        a=A[(A['base']==j)&(s<0)]
        print('neg',j,len(a),np.quantile(a['cover'],[.01,.5,.9,.99,1]))
def result(m,atoms=4000,steps=400):
    A=raw[raw['code']==m];r=A['slack'].astype(float)*1e-6;c=A['cover'].astype(float)/NOPT
    sel=set(np.flatnonzero(c==1).tolist())
    for lam in [100,300,600,1000,3000]:
        p=r+lam*(1-c)
        sel.update(worst_rows(p,atoms//3).tolist())
        idx=np.flatnonzero(A['base']==1)
        sel.update(idx[worst_rows(p[idx],atoms//6)].tolist())
    # Include instances from the least perturbed families even if the
    # aggregate mass of the corresponding branch is low.
    p=A[np.array(sorted(sel),dtype=I)].copy()
    p=p[np.argsort(-p['cover'])]
    W,E,T,C=data(p)
    print('atoms',len(p),'start',int(sum(p['cover']==NOPT)),flush=True)
    B=[coverage(v)for v in p]
    print('packed',check_rss(),flush=True)
    remains=MASK;cert=[];loose=[]
    for step in range(steps):
        if not remains:break
        j=(remains&-remains).bit_length()-1
        V=1<<j
        inds=np.array([i for i,b in enumerate(B)if b&V],I)
        q=solve_lp(W[inds],E[inds],T[inds],C)
        if q['upper']>=-20:
            loose.append([j,q['upper']])
            remains^=V
            if len(loose)>10:break
            continue
        def block(indices):
            b=solve_lp(W[indices],E[indices],T[indices],C)
            if b['upper']>=-20:return 0
            return len(indices)
        # Monotone prefix by supported designs. Use as few specific rows
        # as possible while still ruling out the current class.
        l=0;h=len(inds)
        while l+1<h:
            mi=(l+h)//2
            if mi>50 and block(inds[:mi]):h=mi
            else:l=mi
        z=solve_lp(W[inds[:h]],E[inds[:h]],T[inds[:h]],C,True)
        cur=MASK;support=[]
        for i,sig,wt in z['dual']:
            u=inds[i];cur&=B[u]
            support.append([int(p['x'][u]),int(p['word'][u]),sig,wt])
        assert cur&V and Fraction(z['bound'])<0
        added=(remains&cur).bit_count()
        cert.append(dict(value=z['bound'],seed=j,coverage=cur.bit_count(),additional=added,terms=support))
        remains&=~cur
        if step<5 or step%40==0:print(step,j,round(z['upper']),h,cur.bit_count(),added,remains.bit_count(),len(loose),flush=True)
    R=remains
    for j,_ in loose:R|=1<<j
    dest='atom32_'+str(m)+'_'+str(atoms)+'_'+str(steps)
    print('finished',m,len(cert),NOPT-R.bit_count(),loose[:2],flush=True)
    dump(dest,dict(mode=m,count=len(cert),excluded=NOPT-R.bit_count(),unresolved=hex(R),loose=loose,certificates=cert))
if __name__=='__main__':
    if len(sys.argv)==1:
        for i in range(3):sample(i)
    else:result(*map(int,sys.argv[1:]))
