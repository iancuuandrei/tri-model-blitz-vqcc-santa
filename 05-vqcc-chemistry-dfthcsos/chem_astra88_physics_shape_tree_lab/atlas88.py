# SPDX-License-Identifier: Apache-2.0
from core88 import *
import math
names=[(11,127,37),(11,127,42),(10,127,43),(9,127,45),(12,111,36),(11,111,39),(16,95,27),(15,95,29),(20,79,21),(24,63,18),(28,63,15),(14,95,31),(11,111,37),(28,63,24),(10,126,43),(10,128,43),(12,112,36),(16,96,27),(20,80,21),(24,64,18),(10,127,42),(9,127,48),(10,127,41),(11,127,36),(10,143,43),(9,143,48),(9,143,46),(11,127,38),(11,127,39),(10,127,40)]
FLOOR=3.914898
g0=float(rr.UPPER_ENERGY-np.load('small.npz')['ecore']+113*beta)
def resources(r,b,c,bits=7,j=5):
    m=SpinFreeData_V1(r,b,c,76,10,bits)
    a=m.outer_state_prep_qubit_cost();z=m.inner_state_prep_qubit_cost()
    A=76+r*b
    lo=a['persistent']+z['persistent']+bits*j
    temp=max(a['temporary'],z['temporary'])
    q=lo+max(temp,128-(A-1).bit_length()-bits*j)
    return int(q),int(m.outer_state_prep()),int(m.inner_state_prep()),int(m.givens_rotations()),int(lo+temp)
def atlas():
    vals=np.load('spectrum.npy')
    neg=float(np.dot(np.minimum(vals,0),np.minimum(vals,0)))
    lower=np.sqrt((np.maximum(vals,0)[::-1]**2).cumsum()[::-1]+neg)*1e3
    M=target()
    # Contract over one orbital and a complete symmetric-pair basis.
    mode=np.zeros((N,N))
    for j in range(N):
        a=np.arange(N);v=np.maximum(a,j);d=v*(v+1)//2+np.minimum(a,j)
        sl=M[d]/fac[d,None];mode+=sl@sl.T
    tucker=np.sqrt(np.r_[np.linalg.eigvalsh(mode).clip(0).cumsum()[::-1],0.])*1e3
    assert abs(tucker[0]-lower[0])<1e-6
    del M
    lammin=math.sqrt(-FLOOR*g0)
    # Exact integer strict thresholds at 46.935, and optimistic envelope from g0.
    goals=[243730000,220000000,200000000,190000000]
    count=sum(512//r for b in range(33,192) for r in range(1,1724//b+1))
    arr=np.empty((count,12),dtype=np.int32);n=0
    for b in range(33,192):
        for r in range(1,1724//b+1):
            A=76+r*b
            for c in range(1,512//r+1):
                q,ot,it,gt,qmin=resources(r,b,c)
                arr[n]=(r,b,c,A,(A+15)//16,(A+31)//32,r*min(c,b),q,ot+it+gt,ot,it,qmin)
                n+=1
        if b%25==0:print('B',b,n,peak(),flush=True)
    assert n==count
    # Pareto order: minimize H16, Q and Tnl, maximize representable PSD rank.
    # Batch ties attain equal Pareto status. A smaller H16 also implies H32 no larger.
    order=np.lexsort((arr[:,4],arr[:,7],arr[:,8],-arr[:,6]))
    dom=np.zeros(n,'?')
    besth=np.full(arr[:,7].max()+1,1000,dtype=np.int32)
    last=None
    for i in order:
        h,rk,q,nl=map(int,arr[i,[4,6,7,8]])
        key=(rk,nl,q,h)
        if key!=last:
            flag=besth[q]<=h
            if not flag:np.minimum(besth[q:],h,out=besth[q:])
            last=key
        dom[i]=flag
    def line(i):
        r,b,c,A,h,k,rk,q,nl,ot,it,qmin=map(int,arr[i])
        budgets=[((t*1000-1)//(q*46935)-nl)//2 for t in goals]
        opt=[math.ceil((t/(q*lammin)-nl)/2)-1 for t in goals]
        for j,t in enumerate(goals):
            assert (2*budgets[j]+nl)*46935*q<t*1000<=(2*budgets[j]+2+nl)*46935*q
        return [r,b,c,A,r*b*b,r*c,h,k,q,nl,ot,it,1950,qmin,*budgets,*opt,rk,format(lower[rk],'.12g'),format(tucker[min(r*b,76)],'.12g'),int(max(lower[rk],tucker[min(r*b,76)])<=20),int(not dom[i]),r*(75*b+b*min(b,c)-min(b,c)*(min(b,c)-1)//2)]
    header='R B C A RB2 RC H16 H32 Q T_nl T_outer T_inner T_givens Q_no_ancilla ccx243730000 ccx220M ccx200M ccx190M ideal243730000 ideal220M ideal200M ideal190M psd_rank_cap psd_floor_mHa mode1_floor_mHa rank_possible pareto dimension_upper'.split()
    with open('shape_pareto_atlas.csv','w',newline='') as f,open('frontier.csv','w',newline='') as g:
        out=csv.writer(f);front=csv.writer(g)
        out.writerow(header);front.writerow(header)
        named={}
        lookup=set(names)
        for i in range(count):
            row=line(i);out.writerow(row)
            if not dom[i] and row[-3]:front.writerow(row)
            if tuple(row[:3]) in lookup:named['/'.join(map(str,row[:3]))]=dict(zip(header,row))
    for r,b,c in names:
        key=f'{r}/{b}/{c}'
        if key not in named:
            q,ot,it,gt,qmin=resources(r,b,c)
            named[key]=dict(outside=True,A=76+r*b,Q=q,T_nl=ot+it+gt,psd_floor_mHa=lower[r*min(b,c)],RC=r*c,RB2=r*b*b,H16=(91+r*b)//16,H32=(107+r*b)//32,**{k:((t*1000-1)//(q*46935)-ot-it-gt)//2 for k,t in zip(header[14:18],goals)})
    ok=lower[arr[:,6]]<=20
    z=dict(count=n,possible=ok.sum(),pareto_all=(~dom).sum(),pareto_possible=(~dom&ok).sum(),minrank=int(np.argmax(lower<=20)),tail289=lower[289],tail290=lower[290],negative_floor_mHa=1000*np.sqrt(neg),g0=g0,lambda_lower=lammin,threshold_lambda=46.935,named=named,ancilla_sensitive=int((arr[:,7]!=arr[:,11]).sum()),peak=peak())
    dump('atlas.json',z)
    print({k:v for k,v in z.items() if k!='named'},flush=True)
if __name__=='__main__':atlas()
