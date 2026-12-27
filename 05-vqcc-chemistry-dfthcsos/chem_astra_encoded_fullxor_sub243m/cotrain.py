# SPDX-License-Identifier: Apache-2.0
"""Priority topological schedules, shared parity codes, and signed StageLM.
All residuals are formed in the normalized symmetric basis of the real input."""
import os,time,json,sys
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
from chem import problem,N,decode,step,pack,i,j,scale,square,factors
from screen import metrics
from gauges import ranks
torch.set_num_threads(1)
torch.set_num_interop_threads(1)

def jacobian(theta,edges):
    v=np.zeros((len(theta),76));v[:,0]=1.
    J=np.zeros((len(theta),75,76))
    for k,(a,b) in enumerate(edges):
        cs=np.cos(theta[:,k]);sn=np.sin(theta[:,k])
        J[:,:k,b]=J[:,:k,a]*sn[:,None]
        J[:,:k,a]*=cs[:,None]
        v[:,b]=v[:,a]*sn
        v[:,a]*=cs
        J[:,k,b]=v[:,a]
        J[:,k,a]=-v[:,b]
    return v,J

def weight(w,edges,W,o,ref):
    v,J=jacobian(step*w,edges)
    x=factors(v[76:].reshape(9,127,76),W)
    d,Q=np.linalg.eigh(ref['h']-square(o.ravel()@x))
    m,n=linear_sum_assignment(-abs(v[:76]@Q))
    imp=np.zeros(len(v));imp[m]=d[n]**2
    z=(W@x.reshape(9,45,-1)).reshape(1143,-1)
    imp[76:]=2.*np.sum(z*z,1)
    return np.einsum('ijk,ijk->ij',J,J)*imp[:,None]

def priority(edges,wt):
    # Each edge depends on the last rotation on its parent. All other
    # rotations commute until they touch either of these two coordinates.
    last={0:-1};deps=[]
    for t,(a,b) in enumerate(edges):
        assert a in last and b not in last
        deps.append(last[a]);last[a]=last[b]=t
    score=wt.sum(0);used={-1};p=[]
    while len(p)<75:
        t=max((x for x in range(75) if x not in used and deps[x] in used),key=lambda x:score[x])
        p.append(t);used.add(t)
    return p

def sign_code(w,edges,g):
    v=decode(w*step,edges)
    res=np.empty_like(w)
    for k in reversed(range(75)):
        a,b=edges[k]
        x,y=v[:,a].copy(),v[:,b].copy()
        n=np.rint(np.arctan2(y,x)/step).astype(np.int64)
        q=(n%64)^((((n>>5)&1)^g[:,k])<<6)
        res[:,k]=q
        v[:,a]=np.hypot(x,y)*np.where(((n-q)%128)==0,1.,-1.)
    return res

def code(w,wt,seed,groups,tries=12):
    # For every slot solve one common per-address bit T plus independent
    # L(low) XOR H(bank) terms. For fixed two of the three, weighted
    # majorities solve the third exactly. Preserve the higher-bit checks.
    rng=np.random.default_rng(seed)
    y=w.copy()
    for left,right in groups:
        for s in range(5):
            sl=slice(left*5+s,right*5+s,5)
            b=np.pad((1.-2.*(w[:,sl]&1))*wt[:,sl],((0,13),(0,0))).reshape(77,16,-1)
            raw=np.pad(1.-2.*(w[:,sl]&1),((0,13),(0,0))).reshape(77,16,-1)
            b+=1.e-30*raw
            best=np.inf
            for it in range(tries):
                T=raw[:,:,it%(right-left)].copy()
                L=rng.choice([-1.,1.],size=(16,right-left))
                if it==0:L[:]=1.
                for _ in range(24):
                    H=np.where(np.einsum('hlb,hl,lb->hb',b,T,L)<0,-1.,1.)
                    L=np.where(np.einsum('hlb,hl,hb->lb',b,T,H)<0,-1.,1.)
                    z=H[:,None,:]*L[None,:,:]
                    M=(b*z).sum(2)
                    T=np.where(M<0,-1.,1.)
                proposal=T[:,:,None]*z
                energy=-(b*proposal).sum()
                if energy<best:
                    best=energy;win=proposal.copy()
            y[:,sl]=(w[:,sl]&~1)|(win.reshape(-1,right-left)[:len(y)]<0).astype(np.int64)
    return y

def gn(w,W,edges,ref,altered,rounds,loops,dev):
    # Matrix-free damped Gauss-Newton on 1143 x 75 angles and signed W.
    # Matrix products use FP32 around a refreshed FP64 reference.
    asd=lambda a:torch.as_tensor(a,device=dev,dtype=torch.float64)
    t=w[76:]*step
    W=W.copy()
    M=asd(ref['G']);s=asd(scale).float()
    a=torch.tensor(i,device=dev);b=torch.tensor(j,device=dev)
    id2=np.zeros((76,76),np.int64);id2[i,j]=id2[j,i]=np.arange(len(i))
    idx=torch.tensor(id2,device=dev)
    def residual(t,W):
        u=decode(t,edges)
        H=asd(pack(u).reshape(9,127,-1))
        X=(asd(W).transpose(1,2)@H).flatten(0,1)
        R=X.T@X-M
        return float(R.square().sum().sqrt()),H,X,R
    err,P,X,R=residual(t,W)
    lam=0.005
    history=[]
    # Commit unchanged high-priority edges first. The last stage pins every
    # angle, so the final result honors all selected discrete constraints.
    f0=(1.-altered[76:].astype(float))
    for frac in [0.20,0.52,0.82,0.96,1.0]:
        free=f0.copy()
        free[:,:round(75*frac)]=0
        if frac==1.:free[:]=0
        t=np.where(free>0,t,w[76:]*step)
        err,P,X,R=residual(t,W)
        for rep in range(rounds):
            v,J=jacobian(t,edges)
            v=asd(v).float();J=asd(J).float()
            g0=(2*(X@R)).float();X0=X.float();G=X0@X0.T
            h=P.float();w0=asd(W).float()
            ff=asd(free).float()
            def back(D):
                D=D.view(9,45,-1)
                gw=h@D.transpose(1,2)
                vv=(w0@D).flatten(0,1)/s
                gv=2*(vv[:,idx]@v[:,:,None]).squeeze(2)
                return (J@gv[:,:,None]).squeeze(2)*ff,gw
            def hv(p,q):
                d=(J.transpose(1,2)@(ff*p)[:,:,None]).squeeze(2)
                dP=((d[:,a]*v[:,b]+v[:,a]*d[:,b])*s).view(9,127,-1)
                dx=(q.transpose(1,2)@h+w0.transpose(1,2)@dP).flatten(0,1)
                return back(2*(G@dx+(X0@dx.T)@X0))
            z=(w0@X0.view(9,45,-1)).flatten(0,1)
            st=(4*z.square().sum(1,keepdim=True)*J.square().sum(-1)).clamp_min(1.e-11)
            sw=(2*X0.square().sum(1)).reshape(9,1,45).clamp_min(1.e-10)
            gt,gw=back(g0)
            rt,rw=-gt,-gw
            pt,pw=rt/st,rw/sw
            dt,dw=torch.zeros_like(pt),torch.zeros_like(pw)
            dot=lambda x,y,z,t:(x*y).sum()+(z*t).sum()
            norm=dot(rt,pt,rw,pw)
            for _ in range(loops):
                qt,qw=hv(pt,pw)
                qt+=lam*st*pt;qw+=lam*sw*pw
                alpha=norm/dot(qt,pt,qw,pw).clamp_min(1.e-28)
                dt+=alpha*pt;dw+=alpha*pw
                rt-=alpha*qt;rw-=alpha*qw
                zt,zw=rt/st,rw/sw
                n2=dot(rt,zt,rw,zw)
                beta=n2/norm.clamp_min(1.e-28)
                pt=zt+beta*pt;pw=zw+beta*pw;norm=n2
            nt=t+dt.cpu().numpy();nW=W+dw.cpu().numpy()
            ne,ph,xh,rh=residual(nt,nW)
            if np.isfinite(ne) and ne<err:
                t,W,err,P,X,R=nt,nW,ne,ph,xh,rh
                lam=max(lam*.5,1.e-5)
            else:lam=min(lam*4,1.)
        history.append(dict(frozen=frac,error_2=err,lam=lam))
        print('StageLM',frac,err,lam,flush=True)
    return W,history

def bridge(w,wt,single=False):
    # All pre-existing bit-0 relations remain true when every bit-0 in a
    # connected run moves together. Minimize over the 2^15 distinct low
    # signs exactly, choosing each bank's sign independently for each.
    L=np.where((np.arange(32768)[:,None]>>np.arange(16))&1,-1.,1.)
    def separate(t,c):
        M=np.pad((1.-2.*t)*c,(0,13)).reshape(77,16)
        opt=None
        for start in range(0,len(L),1024):
            part=L[start:start+1024]
            prod=part@M.T
            values=abs(prod).sum(1)
            j=values.argmax()
            if opt is None or opt[0]<values[j]:
                opt=values[j],part[j].copy(),np.where(prod[j]>=0,1.,-1.)
        return (np.outer(opt[2],opt[1]).ravel()[:len(t)]<0)!=t
    groups=[(1,5),(5,7),(7,11),(11,15)]
    y=w.copy()
    if single:
        # A parity across all five slots can be repaired on either side
        # with just one slot, picked independently per address.
        fee=np.stack([wt[:,5*a:5*b].reshape(len(y),-1,5).sum(1) for a,b in groups[2:]],1).reshape(len(y),10)
        which=fee.argmin(1)
        t=((w[:,55:60]^w[:,50:55])&1).sum(1)%2
        wrong=separate(t,fee.min(1))
        for j in range(10):
            a,b=groups[2+j//5]
            y[wrong&(which==j),a*5+j%5:b*5:5]^=1
        return y
    for j in range(5):
        t=np.stack([w[:,5*a+j]&1 for a,b in groups],1)
        fee=np.stack([wt[:,5*a+j:5*b:5].sum(1) for a,b in groups],1)
        rel=np.zeros_like(t);base=t[:,0].copy()
        for iteration in range(5):
            for h in range(1,len(groups)):
                mismatch=separate(t[:,h]^base,fee[:,h])
                rel[:,h]=t[:,h]^base^mismatch
            new=(((t^rel)*fee).sum(1)>.5*fee.sum(1)).astype(int)
            if np.array_equal(new,base):break
            base=new
        for h,(a,b) in enumerate(groups):
            change=(t[:,h]^base^rel[:,h]).astype(bool)
            y[change,5*a+j:5*b:5]^=1
    return y

def run(tag='planted15',mode=0,rounds=2,loops=14):
    ref=problem()
    d=dict(np.load('guarded.npz'))
    w=d['angle_words'];e=d['tree_edges'];W=d['W'];o=d['H2_I']-W.sum(1)
    wt=weight(w,e,W,o,ref)
    p=priority(e,wt)
    z=sign_code(w[:,p],e[p],((w>>6)^(w>>5))&1)
    v=decode(w*step,e);v2=decode(z*step,e[p])
    assert np.max(abs(abs(np.sum(v*v2,1))-1))<2.e-14
    orig=ranks(w);pres=ranks(z)
    print('base',orig,sum(orig),'priority',pres,sum(pres),flush=True)
    if mode==1:
        w=z;e=e[p];wt=wt[:,p]
    groups=[(1,15)] if mode!=2 else [(7,15)]
    y=bridge(w,wt,mode==4) if mode in (3,4) else code(w,wt,883,groups,tries=24)
    rr=ranks(y)
    u=decode(y*step,e)
    initial=metrics(u,W,o,**ref)
    print('rank',rr,sum(rr),'changed',int(np.count_nonzero(w!=y)),'initial',initial,flush=True)
    dev='cuda' if torch.cuda.is_available() else 'cpu'
    print(dev,torch.__version__,torch.cuda.get_device_name() if dev=='cuda' else '',flush=True)
    W1,hist=gn(y,W,e,ref,w!=y,rounds,loops,dev)
    end=metrics(u,W1,o,**ref)
    good=bool(end['error_1']<=.02 and end['error_2']<=.02 and end['lambda_eff']<=46.87 and end['E_gap']>3.914898 and end['Lambda']>49.)
    d.update(angle_words=y,tree_edges=e,W=W1,U=u[76:].reshape(9,127,76),H2_I=o+W1.sum(1))
    np.savez(tag+'.npz',**d)
    report=dict(mode=mode,device=dev,torch=torch.__version__,rounds=rounds,cg=loops,priority=p,
        original=orig,priority_ranks=pres,planted=rr,extra_relations=sum(orig)-sum(rr),changes=int(np.count_nonzero(w!=y)),
        before_refit=initial,stages=hist,metrics=end,eligible=good)
    Path(tag+'.json').write_text(json.dumps(report,indent=2)+'\n')
    print(tag,end,'eligible',good,flush=True)
if __name__=='__main__':run(sys.argv[1],*map(int,sys.argv[2:]))
