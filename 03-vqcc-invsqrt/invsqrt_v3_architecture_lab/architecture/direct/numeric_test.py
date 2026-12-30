"""Calibrate with one subset and independently re-evaluate rounded integer angles on the entire domain."""
from design import *
def verify(kw,parity=1,fn=None,code=(0,1,2),name='edge'):
    w=np.empty(N,np.int64);e=np.empty_like(w);tol=np.empty_like(w)
    wraps=invalid=0;uni={};Dmin,Dmax=0,0
    for i in range(0,N,65536):
        x=np.arange(i+1,min(i+65536,N)+1,dtype=np.int64)
        if fn is None:k,q,D,p,U,y,r,tag=run_point(x,kw,code,parity)
        else:k,q,D,p,U,y,r,tag=fn(x,kw,code,parity)
        if i==0:uni=dict(enter=len(set(zip(q[:255],U[:255]))),exit=len(set(zip(q[:255]%8,y[:255],r[:255]%4))))
        Dmin=min(Dmin,int(D.min()));Dmax=max(Dmax,int(D.max()))
        wraps+=int(np.sum(tag!=0))
        invalid+=int(np.sum((y<1<<25)|(y>=1<<26)|(U<-(1<<19))|(U>=1<<19)))
        obs=observable(y,k)
        target,tx=reference(x)
        z=((obs.astype(np.uint64)<<28)+(offset(x).astype(np.uint64)<<61)-target).view(np.int64)
        w[i:i+len(x)]=obs;e[i:i+len(x)]=z;tol[i:i+len(x)]=tx
    sol=ft.fit(w,e,tol)
    ans=dict(domain=N,kw=kw,parity=parity,code=code,unique=uni,wrap=wraps,invalid=invalid,Dmin=Dmin,Dmax=Dmax,angles=sol)
    if sol['charge']:
        ans['initial_div1_limit']=58000/36-(1286-257)-sol['charge']
    print(name,{k:v for k,v in ans.items() if k!='angles'},{k:v for k,v in sol.items() if k!='delta'},flush=True)
    (HERE/(name+'.json')).write_text(json.dumps(ans,indent=2)+'\n')
    return ans
if __name__=='__main__':verify(dict(extra=1))

