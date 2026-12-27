from prepare import *
def replay(i,p):
    starts,targets,L,n=cases[i]; a=starts+[None]*(n-len(starts)); seen=set(starts); trace=[]
    assert isinstance(p,list) and len(p)<=4096
    for op,x,y,d in p:
        assert all(type(u)==int and 0<=u<n for u in (x,y,d))
        u,v=a[x],a[y]; assert u and v
        if op=='+': z=u+v
        elif op=='-':z=u-v
        elif op=='*':z=u*v
        elif op=='/':assert u%v==0;z=u//v
        else:raise ValueError(op)
        assert 0<z<=L
        a[d]=z; seen.add(z); trace.append((op,u,v,z))
    assert seen.issuperset(targets)
    return trace
def blocks(path,ids,pr,prefix='',gpu=False):
    with open(path,'w',encoding='ascii',newline='\n') as f:
        for i in ids:
            p=pr[i]; s,t,l,n=cases[i]
            trace=replay(i,p)
            if gpu:print(i,l,n,len(s),len(t),len(p),*s,*t,file=f)
            else:print(prefix+'P',i,len(s),*s,len(t),*t,l,n,len(p),file=f)
            for x in (trace if gpu else p):print(*x,file=f)
if __name__=='__main__':
    blocks('hyper.pfmt',top[16:19],seed)
    blocks('tri.pfmt',top[19:22],seed)
    blocks('test.cases',top[:1],seed,gpu=True)
    blocks('test.pfmt',top[:1],seed,'0.08 4 3 ')
