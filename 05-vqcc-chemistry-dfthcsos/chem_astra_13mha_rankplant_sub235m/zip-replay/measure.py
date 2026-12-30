# SPDX-License-Identifier: Apache-2.0
"""Double-precision controls. No external trained arrays in the generator."""
from pathlib import Path
import hashlib, json, sys
import numpy as np
from scipy.optimize import minimize, linear_sum_assignment
from scipy.linalg import qr
from raw import pack,unpack,ref,math,fac,i,j
from angles import encode,decode,words,from_words,edges
from rank import canonical,ranks
from dual import makeY

def load():
    with np.load('reference.npz') as f:
        return f['v'], f['a'], float(f['g0'])

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def offsets(a,g0,y,w,anchor=None,regularizer=0.,iters=320):
    # Positive w, t=-offset. t >= sum w makes the two-body triangle bound tight.
    # This smoothed gap objective is convex in t. A small positive-spectrum
    # penalty also controls 2*Lambda-gap. The anchor penalizes changes to h1.
    s=w.sum(1).ravel()
    assert w.min()>=0
    def fg(t):
        v=t@y
        e,u=np.linalg.eigh(a+unpack(v))
        ab=np.hypot(e,2.e-6)
        c=0.007
        val=g0+.5*t@t+((1+c)*ab+(c-1)*e).sum()
        gv=pack((u*((1+c)*e/ab+c-1))@u.T)
        if regularizer and anchor is not None:
            res=v-anchor
            val+=regularizer*res@res
            gv+=2*regularizer*res
        return float(val),t+y@gv
    sol=minimize(fg,1.48*s,method='L-BFGS-B',jac=True,bounds=list(zip(s,[None]*len(s))),
                 options=dict(maxiter=iters,maxcor=14,ftol=1.e-14,gtol=1.e-10))
    return -sol.x.reshape(w.shape[0],w.shape[2])

def measure(a,g0,y,w,o,rows=None,e2=None):
    h=a-unpack(o.ravel()@y)
    ev,u=np.linalg.eigh(h)
    if rows is None: rows=u.T
    rows=rows/np.linalg.norm(rows,axis=1,keepdims=True)
    rr,cc=linear_sum_assignment(-np.abs(rows@u))
    assert np.array_equal(rr,np.arange(76))
    e1=np.linalg.norm(rows.T@(rows*ev[cc,None])-h)
    lam=abs(ev).sum()+math.lambda_h2(w,o)
    gap=g0+abs(ev).sum()-ev.sum()+.5*np.sum(o*o)
    domain=0<gap<2*lam
    return dict(e1_mHa=float(1000*e1),e2_mHa=float(1000*e2) if e2 is not None else None,
                Lambda=float(lam),E_gap=float(gap),gap_in_domain=bool(domain),
                lambda_eff=float(np.sqrt(gap*(2*lam-gap))) if domain else None,
                positive_trace_Ha=float(ev.clip(min=0).sum()),gap_floor_pass=bool(gap>3.914898))

def project_floor(v,u):
    # For p_b = pack(u_b u_b^T) every possible X^T X is supported on span(P).
    # Fitting an arbitrary symmetric matrix on that space relaxes even PSD,
    # block diagonality, the copy count and signs. Pivoted QR and explicit
    # subtraction avoid cancellation. Include all Q columns even at rank loss.
    p=(u[:,:,i]*u[:,:,j]*fac).reshape(-1,len(fac))
    q,_,_=qr(p.T,mode='economic',pivoting=True,check_finite=False)
    m=q.T@v
    return 1000*float(np.linalg.norm(v-q@((m@q)@q.T)))

def audit(path,check_cache=None):
    v,a,g0=load()
    z=np.load(path,allow_pickle=False)
    u,w=z['V'].astype(float),z['W'].astype(float)
    u/=np.linalg.norm(u,axis=-1,keepdims=True)
    r,b,c=w.shape
    print('checkpoint',path,'fields',z.files,'shape',w.shape,'range',w.min(),w.max(),flush=True)
    out=dict(sha256=sha(path),keys=z.files,shape=list(w.shape),fcidump=ref.FCIDUMP_SHA256,
             shifts=ref.FIXED_SHIFTS_SHA256,stored_e2_mHa=float(z['err2']*1000))
    if check_cache:
        with np.load(check_cache) as cache:
            out['cache_diff_max']=float(abs(v-cache['G_target']).max())
    y=makeY(u,w)
    o=offsets(a,g0,y,w)
    anchor=-(o.ravel()@y)
    cont=measure(a,g0,y,w,o,e2=np.linalg.norm(v-y.T@y))
    print('continuous + newly fitted offsets',cont,flush=True)
    out['continuous']=cont
    h=a+unpack(anchor)
    ev,e=np.linalg.eigh(h)
    ow=canonical(words(encode(e.T),7),7)
    out['one_only']=measure(a,g0,y,w,o,from_words(ow,7),e2=cont['e2_mHa']/1000)
    z2=canonical(words(encode(u),7),7)
    uq=from_words(z2,7)
    yq=makeY(uq,w)
    out['rounded_frozen']=measure(a,g0,yq,w,o,from_words(ow,7),np.linalg.norm(v-yq.T@yq))
    allz=np.vstack([ow,z2.reshape(-1,75)])
    out['ranks']=ranks(allz,7)
    print('one only',out['one_only'],'rounded',out['rounded_frozen'],'ranks',out['ranks'],flush=True)
    np.savez('control_'+Path(path).stem+'.npz',w=w,o=o,z=allz,anchor=anchor)
    out['rounded_relaxed_floor_mHa']=project_floor(v,uq)
    print('fixed rounded span relaxed lower bound (mHa)',out['rounded_relaxed_floor_mHa'],flush=True)
    Path('audit_'+Path(path).stem+'.json').write_text(json.dumps(out,indent=2)+'\n')

if __name__=='__main__': audit(*sys.argv[1:])
