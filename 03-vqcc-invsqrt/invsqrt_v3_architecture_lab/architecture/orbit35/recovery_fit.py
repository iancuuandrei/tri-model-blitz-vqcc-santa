# SPDX-License-Identifier: Apache-2.0
"""Signed weighted approximation for the inverse carry. The multiplier
is fixed point and the angle denominator does not enter the problem."""
from env35 import *
from scipy.optimize import linprog,milp,LinearConstraint
from itertools import combinations
def dataset(kind='inverse',n=9,m=1):
    p=values();t=p>>6;h=((p&63)+delta(t))>>6
    new=t+h
    if kind=='inverse':
        key=((((new&16383)>>(14-n))<<m) | ((transform(p)>>(7-m))%(1<<m)))<<1 | (h&1)
        vals=h>>1
    elif kind=='forward':
        # The input to each step and its matching output must both be legal.
        x=np.r_[t,new];key=(((x&16383)>>(14-n))<<m)+(np.tile(h,2)&((1<<m)-1))
        vals=np.tile(h,2)>>m
    else:raise ValueError(kind)
    z=np.unique((key<<7)+vals)
    u=z>>7
    if np.any(u[1:]==u[:-1]):return
    return u,z%128
def make_terms(width,deg=2,triples=4):
    return [()]+[(i,)for i in range(width)]+list(combinations(range(width),2))+list(combinations(range(width-triples,width),3))
def matrix(u,terms):
    cols=[]
    for group in terms:
        a=np.zeros_like(u)
        for j in group:a^=(u>>j)&1
        if not group:a+=1
        cols.append(a)
    return np.column_stack(cols)
def run(kind,n,m,triples=4,integer=True):
    data=dataset(kind,n,m)
    if data is None:print('contradiction',kind,n,m,flush=True);return
    x,y=data;terms=make_terms(int(x.max()).bit_length(),triples=triples)
    A=matrix(x,terms);D=A.shape[1]
    lp=linprog([0]*D+[1],A_ub=np.c_[np.r_[A,-A],-np.ones(len(A)*2)],b_ub=np.r_[y,-y],
       bounds=(None,None),options=dict(threads=1))
    print(kind,n,m,triples,A.shape,'relative',lp.fun,flush=True)
    coef=lp.x[:-1];print([(terms[i],round(float(t),4))for i,t in enumerate(coef) if abs(t)>0.001],flush=True)
    if not integer:return
    for b in range(3,8):
        scale=1<<(b-1)
        if lp.fun>(scale-1)/(2*scale)+1e-8:continue
        X=coef*scale;X[0]+=0.5*(scale-1)
        approx=np.rint(X).astype(np.int64)
        d=A@approx-y*scale
        print(b,d.min(),d.max(),int(((d<0)|(d>=scale)).sum()),flush=True)
        if d.min()<0 or d.max()>=scale:
            bounds=(np.floor(X)-1,np.ceil(X)+1)
            opt=milp(np.zeros(D),integrality=np.ones(D),constraints=LinearConstraint(A,y*scale,(y+1)*scale-1),
                  bounds=bounds,options={'time_limit':6,'threads':1})
            if opt.x is None:continue
            approx=np.rint(opt.x).astype(np.int64)
        assert np.array_equal((A@approx)>>(b-1),y)
        print('found',b,[(k,int(v))for k,v in zip(terms,approx) if v%(scale*2)],flush=True)
        save('fit_'+kind+'_'+str(n)+'_'+str(m)+'_'+str(triples)+'.json',dict(kind=kind,b=b,n=n,m=m,terms=terms,weights=approx.tolist()))
        return
if __name__=='__main__':
    for args in [('inverse',9,1,5),('inverse',9,2,5),('inverse',10,3,5),('forward',8,2,4),('forward',6,3,3)]:run(*args)

