# SPDX-License-Identifier: Apache-2.0
"""One-body recovery with the actual #78 f10 ten-follower parity constraints.
The nominal gauge uses M8. The affine checks act on M16 differences.
"""
from one88 import *
from lock88 import om
import importlib.util
def module(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod
codes=module(SRC/'codes.py','cold78_codes')
ori=module(SRC/'orientation.py','cold78_orientation')
def assign(src,t,one,cons,off):
    # Minimize the total diagonal quadratic cost of matching the 76 new
    # eigenvector words to the actual high gauge and parity labels.
    ev=values(one.h,decode(src,t));T=np.array(cons['labels'][:N],dtype='i4')
    d=np.zeros((N,N));allcost=[];colors,inverse=np.unique(off,axis=0,return_inverse=True)
    for col in colors:
        frm=ori.frame(src,t,col)[0]
        u,amp,_,_=one.fw(frm.astype(float)*one.delta)
        h=2.*(ev[:,None]*amp*one.delta)**2
        a=frm^col
        P0=[]
        for ch in cons['chains']:
            P=np.array(ch['P'])
            for j in range(ch['start'],ch['stop']):
                sl=slice(5*j,5*j+5)
                P0.append(codes.solve(a[:,sl],np.zeros_like(h[:,sl]),h[:,sl],P,6,radius=63,floor=-1.))
        allcost.append(np.stack(P0,axis=1))
    v=np.array(allcost)
    for j in range(N):
        for ch in cons['chains']:
            m=np.zeros((N,64))
            for k in range(ch['start']-3,ch['stop']-3):
                m+=v[int(inverse.ravel()[j]),:,k][:,T[j,k]^np.arange(64)]
            d[:,j]+=m.min(1)
    perm=linear_sum_assignment(d.T)[1]
    return perm,d[perm,np.arange(N)].sum(),np.trace(d)
def project(q,one,off,cons,safety=1.,initial=False,split=False):
    u,a,c,s=one.fw(q.astype(float)*one.delta)
    val,res,ev,_=one.match(u)
    g=one.reverse(4*ev[:,None]*(u@res),a,c,s)*one.delta
    if initial:g.fill(0.)
    h=safety*2.*(a*ev[:,None]*one.delta)**2+1.e-24
    x=q^off;r=x.copy();T=np.array(cons['labels'][:N],int)
    for ch in cons['chains']:
        P=np.array(ch['P'])
        cost=np.zeros((N,64));nodes=range(ch['start'],ch['stop'])
        for j in nodes:
            sl=slice(5*j,5*j+5)
            v=codes.solve(x[:,sl],g[:,sl],h[:,sl],P,6,radius=63,floor=-1.)
            cost+=v[np.arange(N)[:,None],T[:,j-3,None]^np.arange(64)]
        a=cost.argmin(1)
        if split:a=codes.parity(x[:,nodes[0]*5:nodes[0]*5+5],P)^T[:,nodes[0]-3]
        for j in nodes:
            sl=slice(5*j,5*j+5)
            r[:,sl],_=codes.solve(x[:,sl],g[:,sl],h[:,sl],P,6,T[:,j-3]^a,63,-1.)
    return r^off
def constrained(one,x,off,cons,steps):
    cur=x.copy();u=decode(cur,one.t)
    best,err,e,order=one.match(u);tr=[best]
    for j in range(steps):
        cand=[]
        for safety in [.70,1.08]:
            split=j%3==2
            y=project(cur,one,off,cons,safety,split=split)
            for i,k in ([(i,i+5) for i in range(15,75,5)] if split else [(15,45),(45,75)]):
                z=cur.copy();z[:,i:k]=y[:,i:k];cand.append(z)
        proposals=np.stack(cand)
        rows=one.fw(proposals.reshape(-1,75).astype(float)*one.delta)[0].reshape(len(cand),N,N)
        old=cur.copy()
        for i in np.random.default_rng(770+j).permutation(N):
            v=rows[:,i]
            g=err-e[i]*np.outer(u[i],u[i])
            cost=e[i]*np.einsum('ij,ij->i',v@g,v)
            a=cost.argmin()
            if cost[a]<e[i]*(u[i]@g@u[i])-1.e-16:
                cur[i]=proposals[a,i];u[i]=v[a];err=g+e[i]*np.outer(u[i],u[i])
        if j%3==0:
            # Work in signed bins in the free prefix; forbid crossing the chart cut.
            y=(cur^off).astype(int);p=y[:,:15];z=(p+64)%128-64
            for i in range(N):
                a=np.broadcast_to(y[i],(30,75)).copy()
                a[:,:15]=np.clip(z[i]+np.vstack([np.eye(15),-np.eye(15)]),-32,31).astype(int)%128
                alt=a^off[i]
                v=one.fw(alt*one.delta)[0]
                g=err-e[i]*np.outer(u[i],u[i])
                cost=e[i]*np.einsum('ij,ij->i',v@g,v)
                pick=cost.argmin()
                if cost[pick]<e[i]*(u[i]@g@u[i])-1.e-16:
                    cur[i]=alt[pick];u[i]=v[pick];err=g+e[i]*np.outer(u[i],u[i])
        score,err,e,order=one.match(u)
        if score>best+1.e-9:cur=old;break
        best=score;tr.append(best)
        if len(tr)>=6 and tr[-6]-tr[-1]<1.e-8:break
    return cur,tr
def rank(a):return a.shape[1]-len(om.bank.null(a))
def verify(q,t,off,cons):
    x=ori.frame(q,t,off)[0];r=[]
    for p in cons['plans']:
        tags=codes.parity(x[:,p['idx']],np.asarray(p['P']))
        assert np.array_equal(tags,p['labels'])
        assert np.array_equal(tags,np.array(p['G'])[np.arange(len(x))//16]^np.array(p['L'])[np.arange(len(x))%16])
        j=p['batch']*5
        a=x[:,j:j+5]^x[:,j-5:j]
        a=a[:1472].reshape(92,16,5)
        z=a^a[:,:1]^a[:1]^a[0,0]
        mat=((z[:,:,:,None]>>np.arange(6))&1).reshape(-1,30)
        r.append(rank(mat))
    return r
def main():
    t,q,w,o=from_archive(f10());ref=reference()
    h=hprime(decode(q[N:],t),w,o);one=One(h,t,7)
    cons=read(f10().with_suffix('.constraints.json'))
    whole=ori.planted_shift(len(q),cons['gauge_seed'])
    off=whole[:N];start=ori.frame(q[:N],t,off)[0]
    assert verify(q,t,whole,cons)==[24]*10
    free=np.load('one_'+f10().stem+'_native_7.npy')
    perm,assign_bill,orig_bill=assign(free,t,one,cons,off)
    x=ori.frame(free[perm],t,off)[0]
    fit=project(x,one,off,cons,initial=True)
    fromfit,trace1=constrained(one,fit,off,cons,24)
    old,trace2=constrained(one,start,off,cons,24)
    trial=fromfit if trace1[-1]<trace2[-1] else old
    word=ori.canonical(trial^off,t,off)
    g=q.copy();g[:N]=word
    ranks=verify(g,t,whole,cons)
    assert max(ranks)<=24
    logs={}
    for name,p in [('unrestricted',free),('retained',word)]:
        path='f10_onebody_'+name+'.npz'
        a=dict(np.load(f10()));a['angle_words'][:N]=p
        np.savez(path,**a)
        t,q,w,o=from_archive(path)
        v=metric(t,q,w,o,7,ref)
        assert v['chemistry_pass']
        logs[name]=dict(path=path,sha=sha(path),metrics=v)
    dump('headroom.json',dict(perm=perm,assignment_bill=assign_bill,identity_bill=orig_bill,trace_SHL=trace1,trace_original=trace2,checks=len(g)*10*6,post_sign_followers=ranks,outputs=logs,peak=peak()))
    print('headroom',trace1[-1],trace2[-1],logs,flush=True)
if __name__=='__main__':main()
