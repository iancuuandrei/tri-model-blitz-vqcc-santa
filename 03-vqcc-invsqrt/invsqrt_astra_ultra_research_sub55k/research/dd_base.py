# SPDX-License-Identifier: Apache-2.0
"""Retest DD using exact integer arithmetic, first by the original unmarked
quotient. Analyze exceptions separately and require all inputs for any winner."""
from frontier64 import *
from fractions import Fraction
def rawsmall(x,ll=None):
    if ll is None:ll=SMALL_N
    xx=x.copy()
    for pos,v in enumerate(ll):xx[x==pos+1]=v
    k,n,q,r=M.norm_root(xx);k[x<=3]=8
    D,z=signed(q,r,5,6);assert z==0
    return q,k,D
def natural():
    t=dd()
    x=np.arange(1,64)
    q,k,D=rawsmall(x);p,o=signed(q,D,1,9,True);assert o==0
    w=np.memmap(t.filename,dtype=t.dtype,mode='c',shape=t.shape)
    w['D'][:63]=D;w['P'][:63]=p;w['oct'][3]=0
    return w
def test(name,h,st=1,fifth=0,lower=5,z=None):
    # z=optional vector of d^q addresses for first 63 words
    w=natural()
    if z is not None:
        w['D'][:63]=z[0];w['q'][:63]=z[1];w['P'][:63]=signed(z[1],z[0],1,9,True)[0]
        if len(z)>2:w['oct'][:63]=z[2]
    base=np.empty(N,U);err=np.empty(N,I)
    tn=refs()[:,1].view(I)
    stats=dict(wrap=0,flip=0,offscale=0,guard=0)
    for x in chunks(65536):
        a=w[x-1];q=a['q'].astype(I);k=a['k'].astype(I);p=a['P'].astype(I)
        u=2*p+h[(p>>7)+2048]; y,v=turn(q,u,7,fifth,27)
        c=(u>>8)-(p>>7)
        stats['wrap']+=np.count_nonzero(((u<-(1<<19))|(u>=(1<<19)))&(x>=lower))
        stats['flip']+=np.count_nonzero(((u^p)<0)&(x>=lower))
        stats['offscale']+=np.count_nonzero(((y<1<<25)|(y>=1<<26))&(x>=lower))
        stats['guard']+=np.count_nonzero(((c<-1)|(c>12))&(x>=lower))
        W=word(y,k,25,st);e=((W<<28)+(a['oct'].astype(U)<<61)-refs()[x-1,0]).view(I)
        base[x-1]=W&((1<<33)-1);err[x-1]=e
    row=dict(tag=name,lower=lower,excluded=lower-1,first_words=base[:4].tolist(),first_errors=err[:4].tolist(),stats=stats,
        formula_digest=digest(h.tobytes()),start=st,fifth=fifth)
    use=lower-1
    B=base[use:];E=err[use:];T=tn[use:]
    z=T-np.abs(E)
    starter=np.unique(np.r_[np.arange(256),worst_rows(z,150),worst_rows(T-E,150),worst_rows(T+E,150)])
    del z
    fit=full_fit(B,E,T,33,starter)
    for key in ('support','dual'):
        if key in fit:fit[key]=[[v[0]+use]+v[1:] for v in fit[key]]
    fit['min_x']+=use
    row['fit']=fit
    if fit['min_margin']>0:
        row['rot']=price(fit['min_margin'],33)
        mods=np.array(fit['mods'],I);small=tn[:63]-np.abs(err[:63]+subset_sum(base[:63],mods))
        row['small']=small.tolist()
        row['min_first_four']=int(small[:4].min())
        row['bad_early']=(np.nonzero(small<fit['min_margin'])[0]+1).tolist()
    print(name,lower,stats,'margin',fit['min_margin'],'bad',fit['failures'],'x',fit['min_x'],'early',row.get('bad_early',[])[:12],flush=True)
    return row
def run():
    data=[]
    for diag,clk,b,c in [(14,6,-6,1),(14,6,-5,1),(14,5,-6,1),(14,5,-5,1),(14,6,-6,4),(14,5,-6,4)]:
        h=golden(diag,clk,b,c)
        for st,f in [(1,0),(0,1)]:
            data.append(test(f'G{diag}_{clk}_{b}_{c}_{st}_{f}',h,st,f))
    write('dd64_nomark',dict(trials=data,convention='natural 19-bit D from x>=5, no scale mark, no x=4 transvection. Bounds only.'))
if __name__=='__main__':run()
