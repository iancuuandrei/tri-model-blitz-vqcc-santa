from tune_v3 import *
for F in (5,4):
    k,q,D,P=load(F)
    idx=np.unique(np.r_[np.arange(255),np.arange(260,NX,29)])
    ks,qs,Ds,Ps=[x[idx].astype('i8') for x in (k,q,D,P)]
    xs=idx+1;d=2*qs+1;n=xs<<(2*ks);delta=n-16*d*d
    De=-delta*4096./d
    Pe=-delta*2.**21/(d*d)
    print('F',F,flush=True)
    for name,e in [('D',Ds-De),('P2',Ps-Ds*512./d),('P',Ps-Pe)]:
        print(name,'err',np.round(np.percentile(e[255:],[0,1,25,50,75,99,100]),3),np.round(e[:24],2),flush=True)
    print('front input misses',len(xs)-len(set(zip(ks,qs,Ps))),flush=True)
    for s in (5,6,7):
        z=correction(F,s,9,1,0,'exact')
        uhat=2*Ps+z[(Ps+(1<<18))>>s]^(ks>=9).astype('i4')
        Uid=2**27*(4*d/np.sqrt(n)-1)
        err=uhat-Uid
        print(s,'Uerr',np.round(np.percentile(err[255:],[0,1,25,50,75,99,100]),3),np.round(err[:24],2),flush=True)
