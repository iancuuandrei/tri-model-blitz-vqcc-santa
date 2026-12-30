# SPDX-License-Identifier: Apache-2.0
"""Astra 89. Small CPU-only fixed-word screen inspired by Astra 88's per-copy retraction.
No alternate factorization is emitted. Use a packed symmetric representation of the
reference and rotate neither the one-body nor the two-body rows.
"""
from pathlib import Path
import sys,json,time,hashlib
sys.path.insert(0,str(Path(__file__).resolve().parent/'src'))
from runtime89 import restrict,peak
restrict('verify_logs')
import numpy as np
start=time.monotonic()
ref=Path(sys.argv[1])
def digest(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
raw=ref/'FeMoCo76o113e.fcidump'
shifts=ref/'FeMoCo76o113e.fixed_shifts.npz'
rec=json.loads(Path('inputs/A.official.json').read_text())
assert digest(raw)==rec['input_sha256']['FCIDUMP'] and digest(shifts)==rec['input_sha256']['shifts']
assert digest('inputs/A.npz')==rec['archive_sha256']
with np.load('inputs/A.npz',allow_pickle=False) as z:w,u,h,q=(z[k] for k in ['W','U','H2_I','angle_words'])
assert hashlib.sha256(q.tobytes()).hexdigest()==rec['post_sha256']
n=76
i,j=np.tril_indices(n)
size=len(i);idx=np.zeros((n+1,n+1),int)
idx[i+1,j+1]=idx[j+1,i+1]=np.arange(size)
idx=idx.tolist()
V=np.zeros((size,size),dtype='f4')
count=0
with raw.open('rb') as f:
    for line in f:
        if b'&END' in line:break
    for line in f:
        z,a,b,c,d=line.split()
        if d==b'0':continue
        row,col=idx[int(a)][int(b)],idx[int(c)][int(d)]
        V[row,col]=V[col,row]=float(z)
        count+=1
with np.load(shifts,allow_pickle=False) as z:sym=z['Hsym_lower'].astype('f4').astype(float)
diag=(i==j).astype(float);fac=(2.-diag)**.5
u=u/np.linalg.norm(u,axis=2,keepdims=True)
Y=np.empty((407,size))
for r in range(11):
    Y[37*r:37*(r+1)]=(w[r].T@(u[r][:,i]*u[r][:,j]))*fac
K=(Y@Y.T)**2
R=np.zeros(len(Y))
err=0.
for a in range(0,size,64):
    sl=slice(a,a+64)
    T=V[sl].astype(float)
    T+=.5*(np.outer(sym[sl],diag)+np.outer(diag[sl],sym))
    T*=fac[sl,None]*fac[None,:]
    diff=Y[:,sl].T@Y-T
    err+=np.vdot(diff,diff)
    R+=np.sum((Y@diff.T)*Y[:,sl],axis=1)
del V
metrics=rec['post_sign']
assert abs(np.sqrt(err)-metrics["error_2"])<1e-10,(err**.5,metrics)
s=w.sum(1).ravel()
L=abs(w).sum(1).ravel()
o=h.ravel()-s
z2=o**2
gap=metrics["E_gap"]
L0=metrics["Lambda"]
def l2(a):return .25*np.sum((a*L+abs(o+a*s))**2/a)
constant=L0-l2(1.)
# Use a subgradient at each absolute-value corner. K is the exact Hessian
# of the squared Gram residual up to a constant factor of two.
grad=.25*((L+np.sign(o+s)*s)**2-z2)
options=[]
cap=.0199499
for ridge in (1e-12,1e-8,1e-5,1e-3,.01,.1):
    p,g,v=np.linalg.solve(K+ridge*np.eye(len(o)),np.array([-R,-grad,z2]).T).T
    # Normalize in the exact Gram metric. Project out the gap normal.
    p-=v*((p@z2)/(v@z2))
    g-=v*((g@z2)/(v@z2))
    g/=np.sqrt(g@(K@g))
    for scale in np.linspace(.0,1.3,53):
        center=p*scale
        for offset in (0.,.1,.25,.5,.75,1.):
            a=1.+center+g*(offset*np.sqrt(cap**2-err))
            if a.min()<.25:continue
            for _ in range(6):
                a+=v*((z2/a).sum()-z2.sum())/((z2/a**2)@v)
            if a.min()<.25:continue
            d=a-1.
            e2=np.sqrt(err+2*d@R+d@(K@d))
            Lnew=constant+l2(a)
            residual=.5*np.sum(z2/a-z2)
            if abs(residual)>1e-10 or e2>cap:continue
            lam=np.sqrt(gap*(2*Lnew-gap))
            options.append(dict(lambda_eff=float(lam),e2_mHa=float(1000*e2),
                        e1_preserved_mHa=1000*metrics['error_1'],gap_change=float(residual),
                        ridge=ridge,scale=float(scale),offset=offset,min_amplitude=float(a.min()**.5),max_amplitude=float(a.max()**.5)))
best=min(options,key=lambda e:e['lambda_eff'])
out=dict(kind="Bounded fixed-word per-copy rescaling model",source=rec['archive_sha256'],
         angle_words_unchanged=True,post_sign_sha256=rec['post_sha256'],fcidump_two_body_lines=count,
         e2_recomputed_mHa=float(np.sqrt(err)*1000),preserves_one_body_operator=True,
         initial_lambda_eff=metrics["lambda_eff"],feasible=len(options),best=best,resource=peak(),
         estimated=True,official_trials=0,accepted=False,seconds=time.monotonic()-start)
Path('verify_logs/scaling_A.json').write_text(json.dumps(out,indent=2)+'\n','utf8',newline='\n')
print(out)
