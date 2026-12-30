# SPDX-License-Identifier: Apache-2.0
"""Higher-compression suffix stress test using the same P throughout."""
from polish82 import *
def main():
    x=inputs();P=bank.output_basis(22,82);H=weighted(x,.14)
    order,labels,base=endpoint_order(x,P,H)
    labels=labels[:,None]
    for n in [1,2,4,6,8,10,11]:
        t=time.time();name=f'wide{n:02d}'
        q,w,labels,v=chain(x,n,P,H,order,labels,passes=2)
        print(name,'project',time.time()-t,v[:N].sum(),v[N:].sum(),flush=True)
        q,w,o,fit=stable(x,q,w,x.o,5*(14-n),its=85,alpha=.065)
        q,b=polish_grid(x,q,w,o,14-n,P,rounds=9)
        for k in range(15-n,15):
            prev,post=q[:,5*k-5:5*k],q[:,5*k:5*k+5]
            bank.materialize(bank.pack5(prev^post),P,15)
            assert modes(prev,post)==(22,15)
        path='tables/'+name+'.npz'
        store_table(path,q,x.e,w,o)
        info=dict(m=22,L=15,followers=n,order=order.tolist(),P=P.tolist(),labels=labels.tolist(),pair_bills=base,
            one_penalty=v[:N].sum(),two_penalty=v[N:].sum(),fit=fit,edits=b,elapsed=time.time()-t,peak=check())
        save('results/'+name+'.json',info)
        readback([path])
if __name__=='__main__':main()
