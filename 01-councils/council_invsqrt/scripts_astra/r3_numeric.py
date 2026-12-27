"""Round 3 numerical screening at the physical cuts. Only native Python."""
from r2_fuse import *
sys.path.insert(0,str(DD))
from router import observable
def poly(p,deg):
    # Taylor coefficients, x=P/2^25.  Horner, 17 fixed point
    # guard bits on x=0.0625 would overflow, use 10 then compare midpoint analytically.
    a=[1,1,3,5,35,63,231,429,6435]
    b=[0,1,3,4,7,8,10,11,15]
    z=np.zeros_like(p)
    for i in range(deg,1,-1):z=((z*p+(1<<24))>>25)+(a[i]<<(37-b[i]))
    z=(z*p+(1<<24))>>25
    return (z*p+(1<<24))>>25
def n4(p,k,deg,L=0):
    ph=p if not L else ((p>>L)<<L)+(1<<(L-1))
    C=poly(ph,deg)
    r=(k>>1)&3
    # fused implementation. H=P+round(P/8 + 9 C/16 - r/4)
    h=p+((2048*ph+9*C-4096*r+8192)>>14)
    return 4*h+r,C
def n6(z,k,model,b=0):
    p=z['p'].astype(np.int64)
    if model.startswith('w'):
        t=wtable(model)
        return 2*p+t[(p>>(int(model[1])-1))+len(t)//2]+b
    if model=='n':u=z['u'].astype(np.int64)
    elif model=='old':
        from oracle import correction
        cfg,table=correction(60);u=2*p+table[(p>>5)+len(table)//2]
    elif model.startswith('p'):
        deg=int(model[1]);u=2*p+((poly(p,deg)+(1<<9))>>10)
    else:raise ValueError(model)
    return u+b
from functools import lru_cache
@lru_cache(None)
def wspec(model):
    from polynomial_dd import derive
    _,L,g,cb,off=model.split('_') if '_' in model[1:] and model[1]=='_' else (None,model[1],model[2],model[3],model[4:])
    cfg=derive(6,int(L),int(g),int(cb));cfg['bias']+=int(off)
    return cfg
@lru_cache(None)
def wtable(model):
    from polynomial_dd import values
    return values(wspec(model))
def evaluate3(tag,model,b=0,bits=32,layout='gray',L=0):
    data=load(tag);truth=load('truth');m=int(tag[1]);is4=tag=='d4'
    if is4:bits=31
    word=np.empty(N,np.int64);err=np.empty(N,np.int64)
    c=Counter();rsmall=[];ymin=1<<26;ymax=0
    ang=nominals(2,31) if is4 else np.array([1<<(61-bits+i) for i in range(bits)],np.int64)
    for x in chunks():
        I=idx(x);z=data[I];p=z['p'].astype(np.int64);d=z['d'].astype(np.int64)
        k=main_k(x,tag)
        if is4:
            u,cor=n4(p,k,model,L);ranges(c,cor=(cor+512)>>10)
            K=9<<25
            Y,r=do_div(K+u,m,d,3,0,'a',True,c)
            W=((Y<<k)+1)>>1
            g,lift,_=masks(W,0,2,31,0)
            D=d<<19;H=(K+(D>>1))//D
            c['out_head']+=int(np.sum(abs(K+u-H*D)>=D))
        else:
            if layout=='pre' and x[0]==1:
                z=z.copy()
                z['p']^=np.array([0,1,3,2],np.int32)[np.maximum(0,k-7)]
            u=n6(z,k,model,b)
            if layout=='gray':u=u^np.array([0,1,3,2])[np.maximum(0,k-7)]
            if layout=='rps':u=(u&~1)|((k>>2)&1)
            K=1<<27
            Y,r=do_div(K+u,m,d,m,0,'r',True,c)
            W=observable(Y,k) if layout in ('gray','pre') else Y<<k
            g=(W>>(33-bits))&((1<<bits)-1);lift=W>>33
            c['out_u']+=int(((u< -(1<<(26-m)))|(u>=1<<(26-m))).sum())
            c['out_y']+=int(((Y<1<<25)|(Y>=1<<26)).sum())
        if int(x[0])==1:
            kk=np.minimum(k,7) if layout in ('gray','pre') and not is4 else k
            rsmall=list(zip(d[:255].tolist(),u[:255].tolist(),kk[:255].tolist()))
        word[I]=g
        err[I]=scatter(g,ang)+(lift<<61)-truth[I,0]
        ranges(c,u=u,Y=Y)
    c['small_alias']=len(rsmall)-len(set(rsmall))
    del data,z
    rawb=0
    if is4 and model<=5:
        for i in range(0,N,65536):
            rawb+=int(np.sum(np.abs(err[i:i+65536])>truth[i:i+65536,1]))
    opt=solve(word,err,truth[:,1],bits,bound=1e13)
    # 1 T for combined eighth-turn parity in the abstract. Actual #38 router separately counted.
    return dict(tag=tag,model=model,bias=b,bits=bits,layout=layout,L=L,stats=dict(c),lp=opt,charge=price(bits,opt['fit']['margin'],1),
                angles=(ang+np.array(opt['adjust'])).tolist(),peak=peak())
def perform(names,path):
    out={}
    for name,args in names:
        z=evaluate3(*args);out[name]=z
        print(name,z['stats'],z['lp']['raw']['bad'],z['lp']['fit']['margin'],round(z['lp']['numerical_bound']),z['charge'],z['peak'],flush=True)
        Path(path).write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':
    cases=[('4p'+str(i),('d4',i)) for i in (3,4,5,6)]
    cases.extend([('4p6L'+str(L),('d4',6,0,31,'raw',L)) for L in (2,1)])
    cases.extend([('6'+t+str(bits),('d6',t,-1 if t!='old' else 0,bits)) for t in ('n','p3','p4','old') for bits in (32,33)])
    perform(cases,'r3_fits.json')
