# SPDX-License-Identifier: Apache-2.0
from projection import *
lib()
from dfthcsos.scoreinfra import dfthc_math as dm,reference as ref,costs_prepare as cp
from lambda_floor_polish import context,hprime,read,factors,I,J,SCALE,pack,metrics
from onebody_residue import decode,match,evaluate
from joint_tree_1body import bend_packed
from common import density,fixed
from chemistry import rotate
from raw_check import resource
from scipy.linalg import solve_triangular
base,g0=context()
seed=np.load(V/'context.npz')['d']
dll=ct.CDLL(str(W/'moves138.dll'))
fn=dll.anneal
fn.argtypes=[ct.c_void_p]*5+[ct.c_int,ct.c_int,ct.c_double,ct.c_double,ct.c_uint64,ct.c_int]
def exact_blocks(u,w,sweeps=10):
    # FP64 rank-C PSD conditional minima, whitening on the occupied span.
    # Same subproblem as #113 coupled.exact_refit, blocked for a small RSS.
    r,b,c=w.shape
    M=np.load(V/'M.npy',mmap_mode='r')
    gram=(u.reshape(-1,76)@u.reshape(-1,76).T)**2
    gram=gram.reshape(r,b,r,b).transpose(0,2,1,3)
    target=[];white=[]
    for i,ui in enumerate(u):
        d,v=np.linalg.eigh(gram[i,i])
        keep=d>d.max()*1.e-11
        white.append(v[:,keep]/np.sqrt(d[keep]))
        p=ui[:,I]*ui[:,J]*SCALE
        target.append((p@M)@p.T)
    del M
    w=w.copy()
    for _ in range(sweeps):
        for j in range(r):
            A=white[j]
            X=gram[j]@w
            X[j]=0
            X=X.transpose(1,0,2).reshape(b,r*c)
            mat=A.T@(target[j]-X@X.T)@A
            d,v=np.linalg.eigh((mat+mat.T)*.5)
            z=A@(v[:,-c:]*np.sqrt(d[-c:].clip(0)))
            if z.shape[1]<c:z=np.pad(z,((0,0),(0,c-z.shape[1])))
            L,_,Rt=np.linalg.svd(z.T@gram[j,j]@w[j])
            w[j]=z@(L@Rt)
    return w
def offset(u,w):
    y=factors(u,w)
    d=density(base,lambda x:(y@x)@y,seed,n=55)
    o=-(y@d).reshape(len(w),-1)
    H=hprime(y,o,base)
    v=np.linalg.eigvalsh(H)
    gap0=g0-2*v[v<0].sum()
    # Respect the gap with a pure offset move when below the floor.
    if gap0+.5*np.sum(o*o)<3.914912:
        a,b=1.,1.02
        for _ in range(32):
            m=(a+b)/2
            if metrics(hprime(y,m*o,base),w,m*o,g0)['E_gap']>=3.914912:b=m
            else:a=m
        o=o*b
    w,o=rotate(w,o,n=15)
    y=factors(u,w)
    return hprime(y,o,base),y,w,o


def project_refit(tab,q,fi,js,sweeps=4):
    z=tab.z;e=z['e']
    u=decode(q[76:],e).reshape(*z['W'].shape[:2],76)
    u/=np.linalg.norm(u,axis=-1,keepdims=True)
    w=exact_blocks(u,z['W'],sweeps)
    H,y,w,o=offset(u,w)
    frozen=np.zeros((76,15),bool)
    frozen[:,js]=~z['stiff'][fi,:76][:,js]
    frozen[:,:-1]|=frozen[:,1:]
    depth=np.ascontiguousarray(np.repeat(frozen,5,1)*6,np.int32)
    edges=np.ascontiguousarray(e,np.int32)
    q=q.copy()
    for i in range(2):
        words=np.ascontiguousarray((q[:76].astype(int)+32)%128-32,np.int32)
        old,ev,_=evaluate(q[:76],e,H)
        ev=np.ascontiguousarray(ev,np.float64);target=np.ascontiguousarray(H,np.float64)
        fn(*(x.ctypes.data for x in (words,edges,depth,ev,target)),6,24,0.,0.,138+i,7)
        cand=(words%128).astype('u1')
        assert not np.any((cand^q[:76])[depth!=0])
        if evaluate(cand,e,H)[0]<old:q[:76]=cand
        H,o,norm=bend_packed(decode(q[:76],e),H,w,o,y,g0,float('inf'))
    return q,w,o+w.sum(1)
def start():
    global raw,S,beta
    pins=json.loads((V/'raw_replay.json').read_text())['inputs']
    for k,p in dict(FCIDUMP=ref.PACKAGED_FCIDUMP,shifts=ref.PACKAGED_FIXED_SHIFTS,checker=dm.__file__,parser=ref.__file__,costs=cp.__file__).items():
        assert pins[k]==sha(p),(k,sha(p))
    z=json.loads((V/'inputs.json').read_text())
    assert sha(V/'M.npy')==z['packed_sha256'] and sha(V/'context.npz')==z['context_sha256']
    save('raw_pins.json',dict(inputs=pins,packed=z['packed_sha256'],context=z['context_sha256']))
    raw=ref.load_reference(ref.check_fcidump())
    fix=ref.load_fixed_shifts()
    S=dm.symmetric_from_lower(fix['Hsym_lower'],76).astype(float)
    beta=float(fix['H1_I'])-.5*np.trace(S)
    assert np.allclose(raw['h1_thc']-raw['electrons']*.5*S+beta*np.eye(76),base,rtol=0,atol=1.e-10)
    print('loaded',peak(),flush=True)
def score(q,w,H2,e):
    m=dm.evaluate_dfthc_angle_words(q,w,H2-w.sum(1),S,beta,raw,brot=7,tree_edges=e,energy_upper=ref.UPPER_ENERGY)
    m['pass_chemistry']=bool(m['gap_in_domain'] and max(m['error_1'],m['error_2'])<=.020 and m['Lambda']>49 and m['E_gap']>3.914898)
    for k in m:
        if not np.isfinite(m[k]):m[k]=None
    return m
def qhash(q):return hashlib.sha256(q.tobytes()).hexdigest()
def run():
    start()
    tables={r:Table(r) for r in inputs}
    folder=W/'raw';folder.mkdir(exist_ok=True)
    def write(name,data):
        data.update(peak_bytes=peak(),seconds=time.time()-t0)
        save(folder/(name+'.json'),data)
        print(name,*[round(data[x]*1000,7) for x in ('error_1','error_2')],data['lambda_eff'],peak(),round(data['seconds'],3),flush=True)
    for r,tab in tables.items():
        z=tab.z
        for key in ['original','permuted','q']:
            name=f'{r}_{key}'
            if (folder/(name+'.json')).exists():continue
            t0=time.time();w=z['W'] if key!='original' else np.load(inputs[r])['W']
            m=score(z[key],w,z['H2_I'],z['e'])
            assert m['pass_chemistry']
            m.update(qhash=qhash(z[key]),resource=resource(w.shape,m['lambda_eff']))
            write(name,m)
    for case in cases():
        name=label(*case)
        if (folder/(name+'.json')).exists():continue
        t0=time.time()
        r,fi,nj,mode,m,L=case
        tab=tables[r];z=tab.z
        q,js=tab.make(fi,nj,m,L)
        meta=dict(r=r,fi=fi,pct=int(z['frac'][fi]),nj=nj,mode=mode,m=m,L=L,js=js,projected=qhash(q),changed=int((q!=tab.q).sum()))
        refcase=None
        if not meta['changed']:refcase=f'{r}_q'
        elif mode==3 and L==12:refcase=label(r,fi,nj,1,m,15)
        if refcase:
            old=json.loads((folder/(refcase+'.json')).read_text())
            assert old.get('projected',old['qhash'])==meta['projected']
            meta.update(reused=refcase,**{k:old[k] for k in ['qhash','error_1','error_2','E_SOS','E_gap','lambda_eff','Lambda','gap_in_domain','pass_chemistry']})
        else:
            qp,w,H2=project_refit(tab,q,fi,js)
            tre=time.time()
            data=score(qp,w,H2,z['e'])
            if data['error_2']<.027:
                # Deepen the local refit of near-feasible tables.
                q2,w2,H22=project_refit(tab,q,fi,js,18)
                d2=score(q2,w2,H22,z['e'])
                if max(d2['error_1'],d2['error_2'])<max(data['error_1'],data['error_2']):qp,w,H2,data=q2,w2,H22,d2
            meta.update(**data,qhash=qhash(qp),fit_seconds=tre-t0)
            if data['pass_chemistry'] or data['error_2']<.027:
                np.savez(folder/(name+'.npz'),angle_words=qp,W=w,H2_I=H2,tree_edges=z['e'],brot=7,**fixed()[0])
        write(name,meta)
    save('raw_done.json',dict(peak_bytes=peak(),cases=len(list(cases()))))
if __name__=='__main__':run()
