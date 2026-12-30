from jacobi import *
e=Engine("cuda",F64); U,w,W=load("joint_base.npz","cuda",F64); R,B,C=w.shape
full=torch.cat([w,(-(W+w.sum(1))).unsqueeze(1),W.unsqueeze(1)],1)
rr=[torch.tensor(p,device="cuda").T for p in rounds(C)]
bad=0
for k,ij in enumerate(rr):
    i,j=ij; p,q=full[:,:,i],full[:,:,j]
    P_,Q_=p[:,:-1].transpose(1,2).contiguous(),q[:,:-1].transpose(1,2).contiguous()
    th,f,f0=pair_min(P_,Q_)
    d=(P_*torch.cos(th)[...,None]+Q_*torch.sin(th)[...,None]).abs().sum(-1)**2+(-P_*torch.sin(th)[...,None]+Q_*torch.cos(th)[...,None]).abs().sum(-1)**2
    err=(d-f); wst=err.max()
    if float(wst)>1e-9 and bad<4:
        bad+=1; r,c=divmod(int(err.argmax()),err.shape[1]); a,b=P_[r,c],Q_[r,c]
        print("round",k,"group",r,"pair",int(i[c]),int(j[c]),"theta %.17g closed %.12g direct %.12g at0 %.12g"%(th[r,c],f[r,c],d[r,c],f0[r,c]))
        g=torch.linspace(0,HALF_PI,400001,dtype=F64,device="cuda")
        h=lambda t:(a[:,None]*torch.cos(t)+b[:,None]*torch.sin(t)).abs().sum(0)
        print("   brute min %.12g"%float(torch.cat([(h(x)**2+h(x+HALF_PI)**2) for x in g.split(20000)]).min()))
        tb=torch.remainder(torch.atan2(-a,b),math.pi); print("   n tb==0:",int((tb==0).sum()),"n tb>=pi:",int((tb>=math.pi).sum()),"n p==0:",int((a==0).sum()),"n q==0:",int((b==0).sum()),"min pos tb %.3g"%float(tb[tb>0].min()),"n |p|<1e-12 %d"%int((a.abs()<1e-12).sum()))
        z=(tb==0)&(a!=0); print("   tb==0 but p!=0:",a[z][:5].tolist(),b[z][:5].tolist())
    th=torch.where(f<f0*(1-1e-14),th,torch.zeros_like(th)).unsqueeze(1); c,s=torch.cos(th),torch.sin(th); full[:,:,i]=c*p+s*q; full[:,:,j]=-s*p+c*q
print("bad rounds found",bad)
