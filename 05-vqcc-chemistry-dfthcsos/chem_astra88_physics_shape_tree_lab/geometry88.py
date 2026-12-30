# SPDX-License-Identifier: Apache-2.0
from core88 import *
from scipy.optimize import linear_sum_assignment
import heapq
def energies(u,w):
    r,b,c=w.shape
    u=u.reshape(r,b,N)
    gram=u@u.transpose(0,2,1);z=w@w.transpose(0,2,1)
    h=((z@(gram**2))*z).sum(-1)
    v=(z*gram)@u
    return h.ravel(),v.reshape(-1,N)
def chart(u,t):
    a=u.copy();ang=np.empty((len(a),75))
    for j in range(74,-1,-1):
        p,c=t[j];ang[:,j]=np.arctan2(a[:,c],a[:,p])
        a[:,p]=np.hypot(a[:,c],a[:,p])
    return ang
def words(u,t,bits=7):return np.rint(chart(u,t)*(2**(bits-1)/np.pi)).astype('i4')%(1<<bits)
def chart0(q,t,bits=7):
    m=np.zeros((len(q),76),np.int32)
    y=q.astype('i4').copy();top=1<<(bits-1)
    for k in range(74,-1,-1):
        p,c=t[k]
        v=(y[:,k]*(1-2*(m[:,p]^m[:,c])))%(top*2)
        f=(v//top)^((v//(top//2))&1)
        m[:,p]^=f
        y[:,k]=v^(f*top)
    return y.astype('u1')
def support(t):
    m=np.eye(N);sub=np.empty((75,N))
    for k in range(74,-1,-1):
        p,c=t[k];m[p]+=m[c];sub[k]=m[p]
    return sub
def values(h,u):
    ev,V=np.linalg.eigh(h)
    j=linear_sum_assignment(-np.abs(u@V))[1]
    return ev[j]
def split_jac(u,t,h,v,angles=None):
    if angles is None:angles=chart(u,t)
    co=np.cos(angles);si=np.sin(angles);m=np.zeros_like(u);m[:,0]=1
    amp=np.empty_like(angles);adj=v.copy();d=np.empty_like(angles)
    for k,(p,c) in enumerate(t):
        amp[:,k]=m[:,p]
        m[:,c]=si[:,k]*m[:,p];m[:,p]*=co[:,k]
    for k in range(74,-1,-1):
        p,c=t[k]
        d[:,k]=amp[:,k]*(co[:,k]*adj[:,c]-si[:,k]*adj[:,p])
        adj[:,p]=co[:,k]*adj[:,p]+si[:,k]*adj[:,c]
    return 4*h[:,None]*amp**2+8*d*d,amp
def price(u,w,t,theta=None):
    h,v=energies(u,w)
    return split_jac(u,t,h,v,theta)[0]
def formula(x):
    z=x.sum(0).reshape(15,5).sum(1)
    return dict(total=z.sum(),leaders=z[:3].sum(),share=z[:3].sum()/z.sum(),tail=z[3:].sum(),peak=z[3:].max(),last=z[-1],last3=z[-3:].sum(),batches=z.tolist())
def tensor(u,w):
    r,b,c=w.shape
    out=np.empty((r,c,D))
    for i,block in enumerate(u.reshape(r,b,N)):
        out[i]=w[i].T@pack(block)
    return out.reshape(-1,D)
def error(u,w):
    Y=tensor(u,w);M=target()
    v=0.
    for i in range(0,D,400):
        d=Y[:,i:i+400].T@Y-M[i:i+400]
        v+=np.vdot(d,d)
    return np.sqrt(v)*1000
def forest(mass,style):
    # Every heap merge is a Givens split in reverse. Root is the least representative.
    if style=='star':return np.array([(0,c) for c in range(1,N)])
    if style=='binary':return np.array([((i-1)//2,i) for i in range(1,N)])
    if style=='balanced':mass=np.ones(N)
    if style=='norm_star':return np.array([(0,c) for c in np.argsort(-mass[1:])+1])
    q=list(zip(mass,range(N)));heapq.heapify(q);t=[]
    for j in range(75):
        v,a=heapq.heappop(q);z,b=heapq.heappop(q)
        a,b=sorted([a,b]);t.append((a,b));heapq.heappush(q,(v+z,a))
    return np.array(t[::-1])
def masked(mass,src,seed):
    state=np.zeros(N,int);pattern=[]
    for i in range(74,-1,-1):
        p,c=src[i]
        assert state[p]==state[c]
        pattern.append(state[p]);state[p]^=1<<(i%5)
    rng=np.random.default_rng(seed)
    q=[(float(x),0,i) for i,x in enumerate(mass)]
    t=[]
    for j,v in enumerate(pattern):
        cand=sorted([a for a in q if a[1]==v],key=lambda a:a[0]*(np.exp(.43*rng.normal()) if seed else 1))
        x,y=cand[:2];q.remove(x);q.remove(y);a,b=sorted((x[2],y[2]))
        t.append([a,b]);q.append((x[0]+y[0],v^(1<<((74-j)%5)),a))
    return np.array(t[::-1])
def improve(src,x,w,mode,seed,steps,units=64):
    dll=ct.CDLL(str(HERE/'tree88.dll'));i=ct.c_int;p=ct.c_void_p
    dll.lab88.argtypes=[p,p,i,p,p,i,i,i,i];dll.lab88.restype=None
    t=np.ascontiguousarray(src,'i4');out=np.zeros_like(t)
    x=np.ascontiguousarray(x,'f8');w=np.ascontiguousarray(w,'f8')
    assert x.shape==(len(w),76) and check(src)[0]
    dll.lab88(t.ctypes.data,x.ctypes.data,len(x),w.ctypes.data,out.ctypes.data,mode,seed,steps,units)
    assert check(out)[0]
    return out.astype('i8')
def trialset(c):
    u,w,o=continuous(c);h=hprime(u,w,o);e,U=np.linalg.eigh(h);a,v=energies(u,w)
    return u,w,o,e,U.T,a,v
def trees():
    records={c:trialset(c) for c in (42,37)};src=np.load(TREE)
    stack=np.vstack([u**2 for u,w,o,e,a,h,v in records.values()])
    wt=np.concatenate([h/h.sum() for u,w,o,e,a,h,v in records.values()])
    mass=(wt@stack)/2
    pool={'tree79':src}
    for st in ['star','binary','balanced','norm_star','huffman','degree']:
        pool[st]=forest((mass**.56 if st=='degree' else mass),st)
    pool['protected_huffman']=masked(mass,src,0)
    for c in records:pool['native'+str(c)]=from_archive(base(c))[0]
    for seed in range(6):
        st=masked(mass,src,seed)
        t=improve(st,mass[None],np.ones(1),0,100+seed,64000)
        pool[f'stiff{seed}']=t
    top=np.argsort(-wt)[:425]
    for seed in range(5):
        st=src if seed==0 else masked(mass,src,seed)
        t=improve(st,stack[top],wt[top],1,882+seed,8500)
        t=improve(t,stack,wt,1,111+seed,1100)
        pool[f'noise{seed}']=t
        print('tree search',seed,peak(),flush=True)
    t=improve(src,stack[top],wt[top],1,612,7100,32)
    pool['sixbit']=improve(t,stack,wt,1,117,1050,32)
    Path('trees').mkdir(exist_ok=True)
    desc={};edges=[];loss={}
    for name,t in pool.items():
        np.save('trees/'+name+'.npy',t)
        ok,root=check(t);supp=support(t);desc[name]={'safe':ok,'mask':root}
        for c,(u,w,o,e,one,h,v) in records.items():
            ang=chart(u,t);H,amp=split_jac(u,t,h,v,ang)
            H1=2*e[:,None]**2*((one*one)@supp.T)
            info=formula(H)
            q=np.rint(ang*64/np.pi).astype(int)%128
            q6=np.rint(ang*32/np.pi).astype(int)%64
            d=ang-q*np.pi/64
            d=(d+np.pi)%(2*np.pi)-np.pi
            x=decode(q,t);xx=x.reshape(11,127,76)
            # Exact residual reranking on the full packed integral, no metric surrogate.
            if name in ['star','binary','balanced','huffman','norm_star','degree','tree79','protected_huffman','native'+str(c)] or name.startswith(('noise','stiff')):
                e2=error(x,w)
            else:e2=None
            loc=1000*np.sqrt(np.sum((d*d)*H))
            info.update(raw=e2,linear_mHa=loc,one=formula(H1),support_depth=np.unique(supp.sum(0),return_counts=True)[0].astype(int).tolist())
            desc[name][str(c)]=info
            for j,(p,ch) in enumerate(t):
                edges.append(dict(tree=name,C=c,edge=j,batch=j//5,lane=j%5,p=p,child=ch,n_orbitals=int(supp[j].sum()),H2=H[:,j].sum(),S2=np.linalg.norm(np.sqrt(H[:,j])),H1=H1[:,j].sum(),S1=np.sqrt(H1[:,j].sum()),mean_abs_theta=np.abs(ang[:,j]).mean(),variance=ang[:,j].var(),amp2=amp[:,j].dot(amp[:,j]),rounding_linear_sq=(d[:,j]**2)@H[:,j]))
            np.savez_compressed('trees/'+name+'_'+str(c)+'_sens.npz',S2=np.sqrt(H),S1=np.sqrt(H1))
        print(name,ok,[(round(desc[name][str(c)]['raw'] or 0,3),round(desc[name][str(c)]['share'],5),round(desc[name][str(c)]['peak'],3)) for c in records],flush=True)
        dump('tree_summary.json',desc)
    cand=[n for n in desc if desc[n]['safe'] and desc[n]['42']['raw'] is not None]
    def objective(n):
        return sum((d['tail']+1.35*d['peak']-.35*d['leaders'])/desc['tree79'][c]['total'] for c in ['42','37'] for d in [desc[n][c]])
    stiff=min(cand,key=objective)
    low=min(cand,key=lambda n:sum(desc[n][c]['raw']**2 for c in ['37','42']))
    np.save('optimal_stiffness_tree.npy',pool[stiff]);np.save('optimal_lowquant_tree.npy',pool[low])
    dump('winners.json',dict(stiff=stiff,low=low))
    rows('edge_sensitivities.csv',edges)
    print('selected',stiff,low,peak(),flush=True)
if __name__=='__main__':trees()
