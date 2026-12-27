"""Produce reproducible, temporary arithmetic caches for the Round 2 audit. Run in scripts_astra."""
from root3 import *
import psutil
HERE=Path(__file__).parent
PARENT=Path(r'D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike')
CHAMP=PARENT/'invsqrt_astra_wave11_62837_sub58k'/'src'
DD=PARENT/'invsqrt_astra_wave10_m6_dd_q35'
def peak():return int(psutil.Process().memory_info().peak_wset)
def save(name,z):
    (HERE/('r2_'+name+'.json')).write_text(json.dumps(z,indent=2,default=lambda u:u.item())+'\n')
def idx(x):return slice(int(x[0]-1),int(x[-1]))
def src(name):return HERE/('r2tmp_'+name+'.npy')
def load(name):return np.load(src(name),mmap_mode='r')
def main_k(x,tag):
    k=(21-np.floor(np.log2(x)).astype(np.int64))//2
    if tag=='c7':k=np.where(x<4,8,k)
    return k
def truth():
    z=np.empty((N,2),np.int64)
    for x in chunks():
        tar,tol=ref(x)
        z[idx(x),0]=tar.view(np.int64);z[idx(x),1]=tol
    np.save(src('truth'),z)
def ddho(P,m):
    seg,db={6:(5,5),5:(6,5),4:(8,7)}[m]
    w=25-m
    u=P*2.**-25
    ideal=np.rint((1<<27)*((1-u)**(-.5)-1-.5*u)).astype(np.int64)
    mag=np.where(P<0,~P,P)
    acc=((3*((1<<w)-1)*mag)>>21)+np.where(P<0,(6*mag)>>21,0)
    for j in range(1,w):
        for i in range(max(0,21-j),j):
            acc-=(3*(((mag>>j)^(mag>>i))&1))<<(i+j-21)
    s=w+1-seg;mid=((P>>s)<<s)+(1<<(s-1))
    u=mid*2.**-25
    c=s-db
    delta=((((P-mid)>>c)<<c)+(1<<(c-1)))*2.**-25
    val=(1-u)**(-.5)-1-.5*u-.375*u*u
    slope=.5*(1-u)**(-1.5)-.5-.75*u
    out=((acc+16)>>5)+np.rint((1<<27)*(val+slope*delta)).astype(np.int64)
    return out, out-ideal
def ddmain(x,m,cts):
    k,d,a,dt=norm(x,m)
    z,_=div(d,m,-dt,19-2*m,m+5,5,1,counts=cts,name='d1')
    P,_=div(d,m,z,22-2*m,m+2,2,1,counts=cts,name='d2')
    c,err=ddho(P,m)
    ranges(cts,z=z,err=err)
    cts['z_over_neon']+=int(np.sum(sg(z,25-m)!=z))
    return d,P,2*P+c
def make(tag):
    m=int(tag[1]);out=np.empty(N,dtype=[('d','u2'),('p','i4'),('u','i4')])
    cts=Counter()
    if tag=='c7':
        sys.path.insert(0,str(CHAMP))
        from numeric import frontend,main
        from exception import adjust
        from folded import correction
        from router import observable
        from angles import fit
        from exception import offset
        from fit import scatter
        coeff=fit()
        true=load('truth')
    if tag[0]=='a':
        kw=json.loads((HERE/('f13' if m==6 else 'narrow7')).with_suffix('.json').read_text())['kw']
    for x in chunks():
        I=idx(x)
        if tag[0]=='d':d,p,U=ddmain(x,m,cts)
        elif tag[0]=='a':
            k,d,z,p,U,y=run(x,**kw);ranges(cts,z=z)
        else:
            k,q,p=adjust(x,*frontend(x));d=2*q+1
            U=2*p+correction()[(p>>7)+2048]; y,r=main(q,U)
            w=observable(y,k)
            actual=(w<<28)+(offset(x)<<61)+scatter(w,np.array(coeff['delta'],np.int64))
            assert int(coeff['bias'])==0
            sl=true[I,1]-abs(actual-true[I,0])
            cts['champ_margin']=min(cts.get('champ_margin',2**64),int(sl.min()))
            cts['low1']+=int((U&1).sum())
            carry=(U>>8)-(p>>7)
            assert np.all((U&1)==((p>>7)&1))
            assert np.all(((U^(U>>8))&1)==(carry&1))
            cts['wrong_carry_when_replaced']+=int(np.sum((U&1)!=(k>=4)))
        ranges(cts,p=p,U=U)
        out['d'][I]=d;out['p'][I]=p;out['u'][I]=U
    if tag[0]=='d':
        middle=round((cts['err_min']+cts['err_max'])*.5)
        out['u']-=middle;cts['recenter']=middle
    np.save(src(tag),out)
    cts['peak']=peak()
    print(tag,dict(cts),flush=True)
    save('input_'+tag,dict(cts))
if __name__=='__main__':
    for t in (sys.argv[1:] or ['truth','c7','d5','d6','d4','a6','a7']):
        if t=='truth':truth()
        else:make(t)