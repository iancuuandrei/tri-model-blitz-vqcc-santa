# SPDX-License-Identifier: Apache-2.0
"""Retest the flag ride on the new arithmetic, including all three
injective fractional positions and both choices on the MAIN parity bus."""
from cube_base import variant
from bus import express
from dd_base import *
from itertools import permutations
def ride(q,dr,g1=0,g2=0,g3=0,g4=0,g5=0,skip=0):
    F=5;v=dr<<F
    sig={1:(v<0).astype(I)}
    for j in range(1,18):
        t=sig[j];p=[None,2,0,1,0,-2,-3][j] if j<=6 else -5
        def value(b):
            if b==13-j:return 1
            r=b-6+j
            if r>=0:return (q>>r)&1
            return 1-sig[-r] if -r<=j else 0
        T=sum(value(i)<<(i+F) for i in range(p,14-j))
        if j<3:T+=(1+2*t)<<(4-2*j+F)
        elif j<=5:T+=value(p-1)<<(p+F)
        elif j==6:T+=t<<(F+p)
        elif j<=16:T+=np.where(t==sig[6],value(-7),value(-6))
        else:T+=value(-6)
        if j==5:v+=((1^sig[4]^sig[3]^g1)<<4)+((1^g2)<<3)
        if j==6:v+=(1^sig[5]^sig[4]^g3)<<2
        if j==7:v+=((sig[6]^sig[4]^g4)<<1)+(sig[6]^sig[5]^g5)
        v=M._wrap(v+(t*2-1)*T,20-j)
        sig[j+1]=(v<0).astype(I)
    D=M.div2_dividend(sig,np.zeros_like(q))
    return D,v,sig
def controls():
    return json.loads((BASE/'receipts/cube3_basis.json').read_text())['model']
def small(xx=None):
    if xx is None:xx=SMALL_N
    x=np.arange(1,256,dtype=I);z=x.copy();z[:3]=xx
    k,n,q,r=M.norm_root(z);k[:3]=8
    return x,k,q,r
def state(q,D,k,x,h,mods,p4=False,flags=False):
    if p4:
        from exception import target_x4
        j=x==4
        D=D.copy();q=q.copy();q[j],D[j]=target_x4()
    z,_=M.div2(q,D);_,P=M.quotient(z)
    u=2*P+h[(P>>7)+2048];octant=offset(x)
    if not p4:octant[x==4]=0
    before=np.rec.fromarrays([q,u,k],names='q,U,k')
    bits=express(before,controls()['taps'])
    live=(u>=-(1<<19))&(u<1<<19)&((u^P)>=0)
    slacks=[];vectors=[]
    for j in (0,1):
        y,r=main(q,u^j)
        ok=(y>=1<<25)&(y<1<<26)&live
        if not flags:
            high=(((y>>24)&1)==((x>=4)&(x<=7))).astype(bool)
            if p4:high[x==4]=((y[x==4]>>24)&1)==0
            ok=ok&((k!=9)|high)
        W=route(y,k).astype(U)
        e=((W<<28)+(octant.astype(U)<<61)+subset_sum(W,mods).astype(U)-refs()[x-1,0]).view(I)
        slack=np.where(ok,refs()[x-1,1].view(I)-np.abs(e),-(1<<61))
        slacks.append(slack);vectors.append(y|((q&7)<<25)|((r&3)<<28))
    real=np.where(bits,slacks[1],slacks[0]);addr=np.where(bits,vectors[1],vectors[0])
    return real,np.maximum(*slacks),np.column_stack(slacks),addr,P
def allmarks(births=3,p4=False):
    x,k,q,r=small()
    d,v,sig=ride(q,r);assert np.array_equal(d,M.div2_dividend(M.div1(q,r)[0],k*0))
    h=variant(6);model=controls();mods=np.array(model['fit']['mods'],I)
    arr=[]
    for m in range(1<<births):
        D,v,st=ride(q,r,*[(m>>j)&1 for j in range(births)])
        a,b,opts,addr,P=state(q,D,k,x,h,mods,p4)
        arr.append((D,a,b,opts,addr,P))
    return x,k,q,r,[np.stack(v,axis=0) for v in zip(*arr)]
def conflict(q,d):
    y=((q-128)<<18)|(d&((1<<18)-1))
    u,rev,c=np.unique(y,return_inverse=True,return_counts=True)
    return [(np.flatnonzero(rev==j)+1).tolist() for j in np.flatnonzero(c>1)]
def run():
    data=[]
    for p4 in (False,True):
        x,k,q,r,(D,actual,ideal,slacks,addr,P)=allmarks(5,p4)
        m=controls()['fit']['min_margin']
        if p4:
            from exception import target_x4
            q[3],D[:,3]=target_x4()
        scores={}
        for tag,V in [('actual',actual),('free_low',ideal)]:
            s={j:[(len(i),int(a[(k==j)].min()),i.tolist()) for a in V for i in [x[(a<m)&(k==j)]]] for j in (7,8,9)}
            scores[tag]=s
            for g in (8,9):
                print('patch',p4,tag,'k',g,'bad',[(i,a[0]) for i,a in enumerate(s[g][:8])],'best5',sorted((a[0],i)for i,a in enumerate(s[g]))[:4],flush=True)
        cand=[]
        for i,j in permutations(range(1,8),2):
            c=np.maximum(k-7,0);idx=np.choose(c,[0,i,j])
            val=np.arange(255)
            d=D[idx,val];errors=x[actual[idx,val]<m];bad=x[ideal[idx,val]<m]
            collisions=conflict(q,d);pc=conflict(q,P[idx,val])
            post=addr[idx,val];pairs=len(post)-len(np.unique(post))
            cand.append(dict(k8=i,k9=j,fail=errors.tolist(),unavoidable=bad.tolist(),collisions=collisions,post_count=pairs,P_projection_collisions=pc))
        poses=sorted(cand,key=lambda o:len(o['unavoidable'])+len(o['collisions']))
        data.append(dict(p4=p4,per_class=scores,assignments=poses))
        print('best',[(t['k8'],t['k9'],len(t['fail']),len(t['unavoidable']),len(t['collisions'])) for t in poses[:4]],flush=True)
    write('ride65_variants',dict(minimum_slack=m,variants=data,domain=255))
if __name__=='__main__':run()
