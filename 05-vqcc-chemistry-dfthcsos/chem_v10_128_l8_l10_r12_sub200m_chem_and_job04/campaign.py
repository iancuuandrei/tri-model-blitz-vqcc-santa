# SPDX-License-Identifier: Apache-2.0
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
from follow_sub200m_gpu import *
import psutil, time
home=Path(__file__).resolve().parent
assert Path.cwd()==home
P=home.parent
K=P/'chem_v9_113_brot6_jointgroup_and_colab'/'colab_v9_sub200m'
A=P/'chem_v9_105_gpu_lm_shape_strike'
B=P/'chem_v9_106_gpu_v9_locking_strike'
C=P/'chem_v9_111_gpu_15x95_deepfollowers_and_24x63'
MP=B/'M.npy'
sources={'100':P/'chem_astra100_certify_gpu98_260m_allgreen/release/submission.npz',
'106':B/'exports/15_95_29_margin.npz',
'111':C/'exports/15_95_29_F07_L12_dual7_close_0.npz',
'111b':C/'exports/15_95_29_F01_L12_bq1_2.npz',
'15':A/'checkpoints/15_95_29.npz','24':C/'runs/push24_4.npz',
'22':A/'checkpoints/24_63_22.npz','26':K/'checkpoints/26_63_20.npz'}
sys.path.insert(0,str(K))
with np.load(B/'context.npz') as data:base,g0=data['base'],float(data['g0'])
start=time.time()
def peak():
    val=psutil.Process().memory_info().peak_wset
    assert val<260000000,val
    return val
def emit(name,data):
    data.update(rss=peak(),seconds=time.time()-start)
    print(name,data.get('e2'),data.get('e1'),data['rss'],round(data['seconds'],2),flush=True)
    file=home/(name+'.json')
    tmp=file.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,allow_nan=False))
    tmp.replace(file)
def read(name):
    with np.load(sources[name]) as f:
        u,w,o=f['U'],f['W'],f['H2_I']
        if 'angle_words' in f:
            q,e=f['angle_words'],validate(f['tree_edges'])
            o=o-w.sum(1)
            x=q.astype(float)
            assert np.max(abs(decode(x,e)[76:]-u.reshape(-1,76)))<1.e-12
        else:
            e=validate(np.load(sources['106'])['tree_edges'])
            y=factors(u,w)
            one=np.linalg.eigh(base-full(o.ravel()@y))[1].T
            x,mass=encode(np.vstack((one,u.reshape(-1,76))),e)
            q=words(x)
    return x,q,e,w,o
def stiffness(x,e,w):
    from schur_fast import derivatives,schur_numpy
    u=decode(x,e)
    mass=np.ones_like(x)
    for k in range(len(w)):
        ix=slice(76+k*w.shape[1],76+(k+1)*w.shape[1])
        v,d=derivatives(u[ix],e)
        mass[ix]=schur_numpy(v,w[k],d,eps=1e-12)
    _,m=encode(u[:76],e)
    mass[:76]=m
    return np.maximum(mass,1e-20)

def psd(u,w,steps=4):
    r,b,c=w.shape
    L=np.linalg.cholesky((u@u.swapaxes(1,2))**2+1e-12*np.eye(b))
    inv=np.linalg.inv(L)
    z=L.swapaxes(1,2)@w
    t=np.empty((r,b,b))
    m=np.load(MP,mmap_mode='r')
    for j in range(r):
        q=inv[j]@proj(u[j])
        t[j]=(q@m)@q.T
    del m,q
    # Fresh Schur complements, only small b-by-b cross-products.
    corr=np.empty((r,r,b,b))
    for j in range(r):
        corr[j]=inv[j]@((u[j]@u.swapaxes(1,2))**2)@inv.swapaxes(1,2)
    a=corr@z
    z0=z.copy()
    for _ in range(steps):
        for j in range(r):
            y=a[j].transpose(1,0,2).reshape(b,r*c)
            d,v=np.linalg.eigh(t[j]+z[j]@z[j].T-y@y.T)
            z[j]=v[:,-c:]*np.sqrt(d[-c:].clip(0))
            a[:,j]=corr[:,j]@z[j]
    l,_,rt=np.linalg.svd(z.swapaxes(1,2)@z0)
    return inv.swapaxes(1,2)@(z@(l@rt))

def measure(x,e,w,o,ns=3,ss=3,allow_off_gap=False):
    allu=decode(x,e)
    u=allu[76:].reshape(*w.shape[:2],76)
    v=psd(u,w,ns) if ns else w
    y=factors(u,v)
    score=energy(y,MP)
    a,st=snap(o,y,v,allu[:76],base,g0,ss,allow_off_gap=allow_off_gap)
    return dict(**st,e2=score),v,a
menu=[(12,12),(16,10),(12,10),(20,8),(16,8),(14,8),(12,8)]
def direct(name):
    x,q,e,w,o=read(name)
    m=stiffness(x,e,w)
    st,v,a=measure(x,e,w,o,0,4)
    emit('baseline_'+name,st)
    for r,l in menu:
        for js in [(14,),(12,14),(10,12,14)]:
            label=f'direct_{name}_{r}_{l}_{len(js)}'
            if Path(label+'.json').exists():continue
            profile={j:(r,MASKS[l]) for j in js}
            z=project(x,q,m,profile)
            st,v,a=measure(z.astype(float),e,w,o,4,4)
            st.update(audit=audit(z,profile),diff=int(np.sum(z!=q)),r=r,L=l,batches=js)
            if max(st['e1'],st['e2'])<=20:
                np.savez(label+'.npz',angle_words=z,W=v,o=a,tree_edges=e)
            emit(label,st)
if __name__=='__main__':
    if sys.argv[1]=='controls':
        for n in ('22','26'):
            x,q,e,w,o=read(n)
            st,_,_=measure(x,e,w,o,0,0)
            emit('control_'+n,st)
    else:direct(sys.argv[1])
