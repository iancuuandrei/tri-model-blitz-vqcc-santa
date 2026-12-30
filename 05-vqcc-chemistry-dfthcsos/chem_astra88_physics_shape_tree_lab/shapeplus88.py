# SPDX-License-Identifier: Apache-2.0
"""Pareto screen adding RB^2 as a separate objective. Constructive continuous
upper bounds by projecting and truncating actual cold-start #78 factors."""
from geometry88 import *
from atlas88 import names
def anchor(tag):
    root=SRC/'runs'/tag/'continuous/gap_corrected'
    for k,h in read(root/'state.json').items():assert sha(root/(k+'.npy'))==h
    u,w=(np.load(root/(k+'.npy')) for k in ['u','w'])
    u=u.reshape(-1,N);u/=np.linalg.norm(u,axis=1)[:,None]
    return u,w
def family(tag):
    u,w=anchor(tag)
    r,b,c=w.shape;M=target()
    norm=np.linalg.norm(np.load('spectrum.npy'))**2
    K=((u@u.T)**2).reshape(r,b,r,b).transpose(0,2,1,3)
    diag=K[np.arange(r),np.arange(r)]
    T=[]
    for a in u.reshape(r,b,N):
        p=pack(a);T.append((p@M)@p.T)
    del M
    T=np.array(T)
    # Greedy solo-deletion estimate. Independent projection onto the retained
    # projector span follows. No original coefficient is attributed to a different rho.
    leverage=np.sum(w*w,axis=2)/np.diagonal(np.linalg.inv(diag),axis1=1,axis2=2)
    order=np.argsort(-leverage,axis=1)
    K=np.take_along_axis(K,order[:,None,:,None],axis=2)
    K=np.take_along_axis(K,order[None,:,None,:],axis=3)
    T=np.take_along_axis(np.take_along_axis(T,order[:,:,None],axis=1),order[:,None,:],axis=2)
    w=np.take_along_axis(w,order[:,:,None],axis=1)
    G=K[np.arange(r),np.arange(r)]
    original=G@w
    out=np.full((128,r+1,c+1),np.inf)
    for B in range(33,128):
        k=G[:,:B,:B]
        y=np.linalg.solve(k,original[:,:B])
        e,V=np.linalg.eigh(y.transpose(0,2,1)@k@y)
        # Right orthogonal copy rotation puts importance in descending order.
        new=y@V[:,:,::-1]
        A=new.transpose(0,2,1)
        gram=A[:,None]@(K[:,:,:B,:B]@new[None])
        v=np.sum(new*(T[:,:B,:B]@new),axis=1)
        # Prefix of min(R,r) groups and min(C,c) strongest copies per group.
        cross=np.cumsum(np.cumsum(gram**2,axis=3),axis=2).diagonal(axis1=2,axis2=3)
        mass=np.cumsum(np.cumsum(cross,axis=0),axis=1)[np.arange(r),np.arange(r)]
        val=norm+mass-2*np.cumsum(np.cumsum(v,axis=1),axis=0)
        out[B,1:,1:]=1.e3*np.sqrt(np.maximum(0.,val))
    expected=read(SRC/'runs'/tag/'continuous/report.json')['gap_corrected']['e_c_mHa']
    print(tag,out[127,r,c],expected,peak(),flush=True)
    assert abs(out[127,r,c]-expected)<1e-6
    return out
def pareto(data):
    # Sort on T ascending, then cheap selectors, then high capacities.
    # Fenwick prefix query returns the largest RB2 already seen among
    # Q and H16 no larger, and rank no smaller. Equal tuples retain every tie.
    result=set()
    qs={v:i+1 for i,v in enumerate(sorted(set(x[1] for x in data)))}
    F=np.zeros((len(qs)+1,115,225),dtype='i4')
    prev=None
    for nl,q,h,rneg,rbneg,num in sorted(data):
        key=nl,q,h,rneg,rbneg
        if key!=prev:
            x=qs[q];y=h;z=513+rneg
            best=0;i=x
            while i:
                j=y
                while j:
                    k=z
                    while k:
                        best=max(best,int(F[i,j,k]));k-=k&-k
                    j-=j&-j
                i-=i&-i
            flag=best < -rbneg
            if flag:
                i=x
                while i<len(F):
                    j=y
                    while j<115:
                        k=z
                        while k<225:
                            if F[i,j,k]<-rbneg:F[i,j,k]=-rbneg
                            k+=k&-k
                        j+=j&-j
                    i+=i&-i
            prev=key
        if flag:result.add(num)
    return result
def main():
    caps=[]
    for tag in 'ABCD':
        p=Path('capacity_'+tag+'.npy')
        if not p.exists():np.save(p,family(tag))
        caps.append(np.load(p))
    file=Path('shape_pareto_atlas.csv');prev=[]
    with file.open() as f:
        inp=csv.reader(f);header=next(inp)
        for i,row in enumerate(inp):
            if row[header.index('rank_possible')]=='1':
                prev.append((int(row[9]),int(row[8]),int(row[6]),-int(row[header.index('psd_rank_cap')]),-int(row[4]),i))
    assert len(prev)==read('atlas.json')['possible']
    front=pareto(prev);del prev
    count=0;named={};top=1e10
    with file.open() as f,open('expanded.csv','w',newline='') as g,open('capacity_frontier.csv','w',newline='') as j:
        inp=csv.reader(f);head=next(inp)
        out=csv.writer(g);frontier=csv.writer(j)
        fields=head.index('dimension_upper')+1
        h=head[:fields]+['RB2_pareto_rank_possible','projected_SVD_upper_mHa','anchor']
        out.writerow(h);frontier.writerow(h)
        for num,row in enumerate(inp):
            r,b,c=map(int,row[:3])
            upper,which=min((a[min(127,b),min(a.shape[1]-1,r),min(c,a.shape[2]-1)],key) for a,key in zip(caps,'ABCD'))
            assert upper>=max(float(row[head.index('psd_floor_mHa')]),float(row[head.index('mode1_floor_mHa')]))-1e-5
            z=row[:fields]+[int(num in front),format(upper,'.12g'),which]
            if num in front:frontier.writerow(z)
            out.writerow(z)
            if (r,b,c) in names:named[f'{r}/{b}/{c}']=dict(upper=upper,anchor=which,pareto=num in front)
            if upper<=20:count+=1
            top=min(upper,top)
    assert num+1==276821
    Path('expanded.csv').replace(file)
    dump('capacity.json',dict(constructive_sub20=count,frontier=len(front),minimum=top,named=named,peak=peak()))
    print('capacity',count,len(front),peak(),flush=True)
if __name__=='__main__':main()
