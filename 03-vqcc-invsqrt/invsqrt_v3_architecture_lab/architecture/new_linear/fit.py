"""Full-domain integer fit for the m=7 linear reduction."""
from screen import *
from scipy.optimize import linprog
import warnings
warnings.filterwarnings('ignore',message='Unrecognized options detected:')
def split(p,h,b,curve=True):
    # P+.5=A+B.  A is midpoint of a cell selected by h sign-inclusive bits.
    # B is quantized by replacing a subcell by its midpoint.
    s=19-h
    a=((p>>s)<<s)+(1<<(s-1))
    v=((p>>b)<<b) + .5*(1<<b)-a
    cc=(3*a*a)/(2.**26)+(5.0*a**3.0/2.**52)
    # First-order polynomial in v with slope 3A/2^25
    return 2*p+np.rint(cc+1.0+3*a*v/2.**25+(.25*2.**(2*s-26) if curve else 0)).astype(np.int64)
def corr(p,style):
    if style=='cube': return ideal(p+.5)
    if style.startswith('split'):return split(p,int(style[5]),int(style[6]))
    if style.startswith('tab'):
        j=int(style[3])
        v=((p>>j)<<j)+.5*(1<<j)
        return 2*p+ideal(v)-np.rint(2*v).astype(np.int64)+1
    raise KeyError(style)
def stored():
    path=ROOT/'cache.npy'
    if path.exists(): return np.load(path,mmap_mode='r')
    dtype=[('k','u1'),('q','u1'),('target','u8'),('tol','i8')]+[('p'+str(f),'i4') for f in (4,5,6)]
    db=np.lib.format.open_memmap(path,mode='w+',dtype=dtype,shape=(N,))
    for i in range(0,N,65536):
        x=np.arange(i+1,min(i+65536,N)+1,dtype=np.int64)
        k,n,q,d,g=inputx(x)
        t,tm=reference(x)
        a=db[i:i+len(x)]
        a['k']=k;a['q']=q
        off=np.where(x==1,7,np.where(x==2,4,np.where(x==3,3,0)))
        a['target']=t-(off.astype(np.uint64)<<61);a['tol']=tm
        for f in range(4,7):
            D=~tapered(g,d,5,12,f)[0]
            a['p'+str(f)]=second(D,d)
    db.flush()
    return db
def evaluate(db,f,style,code=(0,1,2),tight=False):
    w=np.empty(N,np.int64); e=np.empty(N,np.int64)
    weird=set(); unique={}
    for i in range(0,N,65536):
        a=db[i:i+65536]
        k=a['k'].astype(np.int64);q=a['q'].astype(np.int64)
        p=a['p'+str(f)].astype(np.int64)^np.array(code)[np.maximum(0,k-7)]
        u=corr(p,style)
        y,r=main(q,u)
        obs=observable(y,k)^(((1^(y>>5)^(y>>6)^(y>>13)^(y>>14))&(k==9))<<11)
        e[i:i+len(a)]=((obs.astype(np.uint64)<<28)-a['target']).view(np.int64)
        w[i:i+len(a)]=obs
        danger=(y<1<<25)|(y>=1<<26)|(u<-(1<<19))|(u>=(1<<19))|((u^p)<0)
        if danger.any():weird.update((np.flatnonzero(danger)+i+1).tolist())
        if i==0:
            unique=dict(post=len(set(zip(q[:255]%8,y[:255],r[:255]%4))),pre=len(set(zip(q[:255],p[:255]))))
    return w,e,sorted(weird),unique
def fit(w,e,tol,mask=0):
    # Constraint generation. Linear program in units of 2^-36 turns.
    inv=(mask>>np.arange(33))&1
    bias=(1<<33)-mask if mask else 0
    start=np.abs(e)-tol
    ix=np.unique(np.r_[np.arange(255),np.argpartition(start,-2500)[-2500:]])
    init=dict(plain_failed=int((start>0).sum()),plain_min_slack=int(-start.max()),plain_worst=int(np.argmax(start)+1))
    del start
    for it in range(20):
        rows=((w[ix,None]>>np.arange(33))&1)-inv
        B=np.concatenate((rows,-rows))
        B=np.column_stack([B,np.ones(len(B),np.int64)])
        b=np.concatenate((tol[ix]-e[ix],tol[ix]+e[ix]))/2**28+np.repeat([-bias,bias],len(ix))
        lp=linprog([0]*33+[-1],A_ub=B,b_ub=b,bounds=(None,None),options=dict(threads=1))
        if not lp.success: return dict(**init,error=lp.message)
        delta=np.rint(lp.x[:-1]*2**28).astype(np.int64)
        basis=(bias<<28)-int(delta@inv)
        vals=np.arange(256)
        M=(((vals[:,None]>>np.arange(8))&1)@np.pad(delta,(0,7)).reshape(5,8).T).T
        z=e+basis
        for j in range(5): z+=M[j,(w>>(8*j))&255]
        slack=tol-np.abs(z)
        lo=slack.min()
        if lo>=-lp.fun*2**28-25 or it==19:break
        ix=np.unique(np.r_[ix,np.argpartition(slack,499)[:500]])
    m=int(lo);scorecharge=33/4*(.56*math.log2(2**64*33/(math.pi*m))+5.3)+0.25 if m>0 else None
    return dict(**init,mask=mask,constant=int(basis),delta=delta.tolist(),min_slack=m,actual_failed=int((slack<=0).sum()),max_ratio=float((np.abs(z)/tol).max()),worst_x=int(slack.argmin())+1,charge=scorecharge,lp_upper_estimate=float(-lp.fun*2**28),iterations=it+1)
if __name__=='__main__':
    db=stored();print('ready',flush=True)
    data=[]
    for f,style in [(5,'cube'),(6,'cube'),(4,'cube'),(5,'tab7'),(5,'split65'),(5,'split66'),(6,'split66'),(6,'split75'),(5,'split75')]:
        w,e,bad,unique=evaluate(db,f,style)
        a=fit(w,e,db['tol'])
        print(f,style,'bad states',len(bad),bad[:5],unique,{k:v for k,v in a.items() if k!='delta'},flush=True)
        data.append(dict(f=f,style=style,invalid_count=len(bad),invalid=bad[:8],**unique,**a))
        (ROOT/'fit.json').write_text(json.dumps(data,indent=2)+'\n')
        del w,e
