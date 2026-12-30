"""Exact second moment for the full FeMoCo residual with independent angular perturbations."""
from common import *
from polish import graph
import gc
def cmom(t,eps,model='uniform'):
    # C[p,q] = E cos(theta+z)^p sin(theta+z)^q via harmonics through 4.
    c=[None];s=[None]
    for j in range(1,5):
        a=np.sinc(j*eps/np.pi) if model=='uniform' else np.cos(j*eps)
        if model=='stochastic':
            x=t/step;f=np.floor(x);weight=x-f
            c.append((1-weight)*np.cos(f*(step*j))+weight*np.cos((f+1)*(step*j)))
            s.append((1-weight)*np.sin(f*(step*j))+weight*np.sin((f+1)*(step*j)))
        else:
            c.append(a*np.cos(t*j));s.append(a*np.sin(t*j))
    z=np.zeros(t.shape+(5,5))
    z[:,:,0,0]=1;z[:,:,1,0]=c[1];z[:,:,0,1]=s[1]
    z[:,:,2,0]=(1+c[2])/2;z[:,:,0,2]=(1-c[2])/2;z[:,:,1,1]=s[2]/2
    z[:,:,3,0]=(3*c[1]+c[3])/4;z[:,:,0,3]=(3*s[1]-s[3])/4
    z[:,:,2,1]=(s[1]+s[3])/4;z[:,:,1,2]=(c[1]-c[3])/4
    z[:,:,4,0]=(3+4*c[2]+c[4])/8;z[:,:,0,4]=(3-4*c[2]+c[4])/8
    z[:,:,3,1]=(2*s[2]+s[4])/8;z[:,:,1,3]=(2*s[2]-s[4])/8
    z[:,:,2,2]=(1-c[4])/8
    return z
def mean_and_graph(cm,e):
    t=graph(e).copy()
    n=len(cm)
    def dfs(k):
        if k>=75:return [k-75]
        return dfs(t[k,0])+dfs(t[k,1])
    order=np.array(dfs(0));inverse=np.argsort(order)
    t[t>=75]=75+inverse[t[t>=75]-75]
    inc=np.empty((151,n));inc[0]=1.
    for i,(l,r) in enumerate(t):
        inc[l]=inc[i]*cm[:,i,2,0];inc[r]=inc[i]*cm[:,i,0,2]
    first=np.ones((N,n))
    lo=np.arange(151)-75;hi=lo+1
    mu=np.empty((len(I),n))
    for k in range(N):mu[k*(k+1)//2+k]=inc[75+k]
    for i in range(74,-1,-1):
        l,r=t[i];a,b,c=lo[l],lo[r],hi[r]
        root=inc[i]*cm[:,i,1,1]*np.sqrt(2.)
        for k in range(b,c):mu[k*(k+1)//2+a:k*(k+1)//2+b]=first[a:b]*(first[k]*root)
        first[a:b]*=cm[:,i,1,0];first[b:c]*=cm[:,i,0,1]
        lo[i]=a;hi[i]=c
    ix=np.maximum(order[I],order[J]);iy=np.minimum(order[I],order[J])
    return np.ascontiguousarray(t,'i4'),np.ascontiguousarray(mu.T),ix*(ix+1)//2+iy
def expand(z):
    d=np.empty((len(z),N,N))
    for i in range(0,len(z),48):
        part=d[i:i+48];part[:,I,J]=part[:,J,I]=z[i:i+48]/sc
    return d
def expectation(u,w,e,M,eps=step/2.,model='uniform',trace=False):
    a0=time.perf_counter()
    n=len(u);nr,b,c=w.shape
    cm=cmom(angles(u,e),eps,model)
    t,mu,perm=mean_and_graph(cm,e)
    G=w@w.transpose(0,2,1);d=G.diagonal(axis1=1,axis2=2).copy().ravel()
    G[:,np.arange(b),np.arange(b)]=0
    B=(G@mu.reshape(nr,b,-1)).reshape(n,-1)
    muv=mu.reshape(nr,b,-1)
    dot=muv@muv.transpose(0,2,1)
    m2=np.einsum('ij,ij->i',mu,mu);b2=np.einsum('ij,ij->i',B,B);bu=np.einsum('ij,ij->i',mu,B)
    D=np.zeros((len(I),len(I)));vals=np.empty((n,2));pair=np.empty((nr,b,b,2))
    lib=ct.CDLL(str(HERE/'moments.dll'))
    f=lib.exactmom;f.restype=None;f.argtypes=[ct.c_int]*2+[ct.c_void_p]*8
    Ue=expand(mu);Be=expand(B)
    if trace:print('input',n,rss(),time.perf_counter()-a0,flush=True)
    f(n,b,*[x.ctypes.data for x in (t,cm,d,Be,Ue,vals,D,pair)])
    del Be,Ue,cm
    gc.collect()
    if trace:print('summed',rss(),time.perf_counter()-a0,flush=True)
    assert np.max(abs(pair[:,:,:,0]-pair[:,:,:,0].transpose(0,2,1)))<1.e-10
    assert abs(np.trace(D)-d.sum())<1.e-8
    trT=pair[:,:,:,0].diagonal(axis1=1,axis2=2).ravel()
    assert abs(np.sum(np.diag(D))-d.sum())<1e-8
    offCov=pair[:,:,:,0]-pair[:,:,:,1]-pair[:,:,:,1].transpose(0,2,1)+dot**2
    var=1-m2
    # Mean residual; subtract M by indexed blocks to avoid a full reordered copy.
    D+=mu.T@B
    for i in range(0,len(I),60):D[i:i+60]-=M[np.ix_(perm[i:i+60],perm)]
    mean=float(np.vdot(D,D))
    single=(2*b2*var+2*(vals[:,0]-bu**2)+d**2*(1-trT)+4*d*(bu-vals[:,1])).sum()
    pairvar=(G**2*(var.reshape(nr,b,1)*var.reshape(nr,1,b)+offCov)).sum()
    ans=mean+single+pairvar
    assert min(mean,single,pairvar)>-1.e-10
    return dict(mean_residual_Ha2=mean,one_row_Ha2=single,two_row_Ha2=pairvar,expected_e2_sq_Ha2=ans,
            rms_e2_mHa=1000*np.sqrt(ans),seconds=time.perf_counter()-a0,peak_rss=rss())
def tests():
    u,w,o,e,_=loadcase('R11B')
    u=u[:3];w=np.random.default_rng(42).normal(size=(1,3,4))*.45
    M=np.zeros((len(I),len(I)))
    m=np.random.default_rng(421).normal(size=(3,len(I)))*.002
    M+=m.T@m
    eps=np.zeros((3,75));eps[0,0]=.42;eps[0,3]=.27;eps[1,2]=.34;eps[2,1]=.33
    ans=expectation(u,w,e,M,eps,'sign');vals=[]
    th=angles(u,e)
    for k in range(16):
        d=eps.copy()
        d[d!=0]*=1-2*((k>>np.arange(4))&1)
        v=unit(dm.reconstruct_u_vectors((th+d)/np.pi,e))
        y=tensor(v,w)
        vals.append(np.vdot(y@y.T,y@y.T)-2*np.vdot(y@M,y)+np.vdot(M,M))
    print(ans,'exact 16 realizations',np.mean(vals),flush=True)
    assert abs(ans['expected_e2_sq_Ha2']-np.mean(vals))<1.e-10
    save('results/moment_test.json',dict(analytic=ans,bruteforce=np.mean(vals),absolute_gap=abs(ans['expected_e2_sq_Ha2']-np.mean(vals))))
def run():
    tests()
    M=np.load('cache/M.npy',mmap_mode='r')
    records={}
    for c in ['R11B','B28']:
        u,w,o,*_=loadcase(c)
        ec=e2(u,w)/1000.
        for tag in ['tree_max_followers','tree_min_q','balanced','skew','huffman']:
            e=np.load('trees/'+c+'_'+tag+'.npy')
            z=expectation(u,w,e,M,trace=True)
            z['increase_Ha2']=z['expected_e2_sq_Ha2']-ec**2
            z['extra_rms_mHa']=1000*np.sqrt(z['increase_Ha2'])
            records[c+'_'+tag]=z
            print(c,tag,z,flush=True)
            save('expectations.json',records)
            check()
if __name__=='__main__':run()
