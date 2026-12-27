# SPDX-License-Identifier: Apache-2.0
"""Exact preparation charges. Finite grid plus an interval cover for all excess copies."""
import csv, json, gzip, math, sys, os
from pathlib import Path
import numpy as np
from raw import OFF
from dfthcsos.scoreinfra.costs_prepare import SpinFreeData_V1
s=lambda x:np.ceil(np.log2(x)).astype(np.int64)
def qr(L,M):
    # k increases at L>2*M*4**k. Ties resolve downward as in numpy.argmin.
    p=np.ones_like(L)
    for k in range(10):
        q=(L>2*p*p*M)
        if not q.any():break
        p[q]*=2
    return p,(L+p-1)//p+(p-1)*M
def charges(r,b,c,bits):
    f=r*c;ao=76+f;so=s(ao);sb=s(b+1);b1=so+10;b2=s(b)+11
    p1,q1=qr(ao,b1)
    to=8*so+q1+qr(ao,1)[1]+2*b1+1
    po=so+b1+12
    do=s(ao/p1)+p1*b1+so-2
    p,_=qr(f*b,b2)
    for _ in range(12):
        bad=s(f*((b+p-1)//p))+(p-1)*b2>=75*bits
        if not bad.any():break
        p[bad]//=2
    pi=sb+14+b2+s(r)
    di=s(f*((b+p)//p))+(p-1)*b2+np.maximum(0,sb-2)
    pto=np.minimum(p,1<<np.floor(np.log2(b)).astype(np.int64))
    ti=8*sb+f*((b+pto)//pto)+pto*b2+qr(f,b+1)[1]+b+1+76+b2
    return to,ti,po,pi,do,di
def estimate(sel,bits,J,model='calibrated'):
    # Fixed extrapolation from 3,467/pass at A=1219, b=7, J=5.
    # Cache charges per k from the complete ANF of 4+5,4+6,4+7 (partial).
    K=(74+J)//J
    if model=='optimistic':
        return np.ceil(3467*2.**(sel-11)*np.sqrt(K/15)*(bits-1)/6).astype(int)
    cache=np.choose(sel-9,[37,68,80])
    area=np.choose(sel-9,[512,1024,1219])
    return np.ceil(K*cache+(3467-15*80)*np.sqrt(area/1219)*(bits-1)/6*(K*J/75)).astype(int)
def check(r,b,c,bits,ch,seed):
    rng=np.random.default_rng(seed)
    choose=np.arange(len(r)) if len(r)<7 else rng.choice(len(r),7,replace=False)
    for i in choose:
        m=SpinFreeData_V1(int(r[i]),int(b[i]),int(c[i]),76,10,bits)
        o=m.outer_state_prep_qubit_cost();q=m.inner_state_prep_qubit_cost()
        actual=[m.outer_state_prep(),m.inner_state_prep(),o['persistent'],q['persistent'],o['temporary'],q['temporary']]
        assert actual==[v[i] for v in ch],(actual,[v[i] for v in ch],m)
    return len(choose)
def one(r,b,c,bits,J):
    m=SpinFreeData_V1(r,b,c,76,10,bits)
    o=m.outer_state_prep_qubit_cost();q=m.inner_state_prep_qubit_cost()
    sel=(75+r*b).bit_length()
    ch=(m.outer_state_prep(),m.inner_state_prep(),o['persistent'],q['persistent'],o['temporary'],q['temporary'])
    return make_row(r,b,c,bits,J,ch,sel)
def make_row(r,b,c,bits,J,ch,sa):
    to,ti,po,pi,do,di=map(int,ch);g=150*(2*bits-1);t=to+ti+g
    Q0=po+pi+max(do,di)+bits*J
    Q=po+pi+max(do,di,128-sa-J*bits)+bits*J
    cc=int(estimate(sa,bits,J));fast=int(estimate(sa,bits,J,'optimistic'))
    return dict(R=r,B=b,C=c,brot=bits,J=J,F=r*c,A=r*b+76,sA=sa,sBp1=b.bit_length(),sR=(r-1).bit_length(),
        To=to,Ti=ti,Tg=g,T_heur=t,Po=po,Pi=pi,Do=do,Di=di,Q_total=Q,Q_min=Q0,
        C_est=cc,score_est=round(46.86*Q*(t+2*cc),2),C_optimistic=fast,score_optimistic=round(46.86*Q*(t+2*fast),2),
        max_C_210=math.ceil(.5*(210000000/46.86/Q-t))-1,max_C_243996=math.ceil(.5*(243996000/46.86/Q-t))-1)
def batches():
    # Up to 1972 pooled rows, plus top-ten representatives from every
    # monotonic interval of C>B through F=65536. The formula itself has no C cutoff.
    A=[];count=0
    for r in range(1,1973):
        for b in range((289+r)//r,1972//r+1):
            lo=(289+r)//r
            js=[np.arange(lo,b+1,dtype=np.int64)]
            k=(b-1).bit_length()+11
            start={b+1}
            for p in (1,2,4,8,16,32):
                start.add(2*p*p*k//(r*b)+1)
                for bits in (6,7,8):
                    exp=75*bits-(p-1)*k-1
                    if 0<=exp<29:start.add((1<<exp)//(r*((b+p-1)//p))+1)
            for x in sorted(start):
                if b<x<=65536//r:js.append(np.arange(x,min(65536//r+1,x+10),dtype=np.int64))
            C=np.unique(np.concatenate(js))
            A.append(np.stack([np.full_like(C,r),np.full_like(C,b),C]))
            count+=len(C)
            if count>=60000:
                yield np.concatenate(A,axis=1)
                A=[];count=0
    if A:yield np.concatenate(A,axis=1)
def savecsv(name,rows):
    with open(name,'w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
def rank():
    F=np.load('bounds.npz');tm=F['minus'];tp=F['plus'];tg=F['gram']
    tops={};allsets={};n=0;tested=0;excess=0
    for batch,(r,b,c) in enumerate(batches()):
        f=r*c;sa=s(76+r*b);u=np.minimum(b,76)
        bound=np.maximum(tg[np.minimum(r*np.minimum(c,b),len(tg)-1)],tm[np.minimum(r*u*(u-1)//2,len(tm)-1)]+tp[np.minimum(r*u*(u+1)//2,len(tp)-1)])
        allowed=bound<=(.02)**2
        n+=int((c<=b).sum());excess+=int((c>b).sum())
        sets={'all':np.ones_like(allowed),'rank_filtered':allowed}
        for sel in (9,10,11):
            sets[str(sel)]=allowed&(sa==sel)
            sets['all'+str(sel)]=sa==sel
        focus=((r==10)&(b==94)&(c>=34)&(c<=38))|((r==12)&(b==79)&(c>=28)&(c<=32))|((r==15)&(b==63)&(c>=22)&(c<=26))|((r==16)&(b==59)&(c>=20)&(c<=24))|((r>=20)&(r<=30)&(b>=31)&(b<=47)&(c>=11)&(c<=18))
        sets['focus10']=focus&allowed&(sa==10)
        for key,mask in sets.items():allsets[key]=allsets.get(key,0)+int((mask&(c<=b)).sum())
        rec=[r,b,c,sa]
        for bits in (6,7,8):
            ch=charges(r,b,c,bits)
            tested+=check(r,b,c,bits,ch,batch+500*bits)
            to,ti,po,pi,do,di=ch
            t=to+ti+150*(2*bits-1)
            rec+=ch
            for J in (3,4,5,6):
                q=po+pi+bits*J+np.maximum(np.maximum(do,di),128-sa-bits*J)
                for model in ('calibrated','optimistic'):
                    score=q*(t+2*estimate(sa,bits,J,model))
                    k='score_est' if model=='calibrated' else 'score_optimistic'
                    for key,mask in sets.items():
                        dst=tops.setdefault(key+'_'+model,[])
                        ix=np.flatnonzero(mask)
                        if not len(ix):continue
                        if len(dst)>=10 and score[ix].min()*46.86>dst[-1][k]+.01:continue
                        if len(ix)>10:ix=ix[np.argpartition(score[ix],9)[:10]]
                        for a in ix:
                            row=make_row(int(r[a]),int(b[a]),int(c[a]),bits,J,[x[a] for x in ch],int(sa[a]))
                            row['lower_mHa']=round(float(np.sqrt(bound[a])*1e3),8)
                            dst.append(row)
                        dst.sort(key=lambda z:(z[k],z['R'],z['B'],z['C'],z['brot'],z['J']))
                        del dst[10:]
        ix=c<=b
        np.savez_compressed('grid/block_%03d.npz'%batch,charges=np.array(rec,dtype=np.int32)[:,ix],lower_mHa=np.sqrt(bound[ix])*1e3)
        if batch%8==0:print('batch',batch,'shapes',n,'excess',excess,flush=True)
    for key,top in tops.items():
        for rec in top:
            a=one(*(rec[k] for k in ('R','B','C','brot','J')))
            assert all(rec[k]==v for k,v in a.items())
        savecsv('grid/'+key+'.csv',top)
    prov=dict(unique_nonredundant_shapes=n,nonredundant_configs=n*12,extra_representatives=excess,shape_counts=allsets,random_official_checks=tested,loader_width_assumed=128,top10=tops)
    Path('ranking.json').write_text(json.dumps(prov,indent=2)+'\n')
    print(n,allsets,tested,tops['focus10_calibrated'][0],flush=True)
def original(path):
    count=0;accepted=0
    with gzip.open(path,'rt') as f:
        for a in csv.DictReader(f):
            r,b,c,bits,J=[int(a[k]) for k in ['R','B','C','brot','J']]
            rec=one(r,b,c,bits,J)
            assert all(rec[x]==int(a[x]) for x in ('Q_total','T_heur'))
            count+=1;accepted+=int(r*c>=290)
    Path('prior_grid_check.json').write_text(json.dumps(dict(checked=count,not_excluded_by_rank=accepted))+'\n')
if __name__=='__main__':
    Path('grid').mkdir(exist_ok=True)
    if len(sys.argv)>1:original(sys.argv[1])
    else:rank()

