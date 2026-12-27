"""Read-only postmortem. Historical archives are not imported by the training experiments."""
from chemdata import *
S=BASE/'sota_strike'
B7=S/'chem_astra_wave10_doublecliff_wf_j6'
W10=S/'chem_astra_wave10_cold_brot7_admm/work'
W12=S/'chem_astra_wave12_allgreen_b7_sub220m/work'
samples={'37':B7/'q7tight-measured.npz','43_45':W10/'fin45-joint.npz','43_48':W10/'clean160-best.npz',
         '48_32':W12/'d13c32joint.npz','48_release':W12/'best/submission.npz'}
def decode(words,E):
    x=np.zeros((len(words),76));x[:,0]=1.;dead=0
    active=x!=0
    for (p,q),theta in zip(E,words.T):
        dead+=int(np.sum(~active[:,p]))
        active[:,q]=active[:,p]&(theta%64!=0);active[:,p]&=theta%64!=32
        a=np.pi*theta/64
        x[:,q]=x[:,p]*np.sin(a);x[:,p]*=np.cos(a)
    return x/np.linalg.norm(x,axis=1,keepdims=True),dead
def examine(path,M,A,g0):
    from scipy.optimize import linear_sum_assignment
    z=np.load(path,allow_pickle=False)
    W=z['W'].astype(float);b=z['H2_I'].astype(float);s=W.sum(1);o=b-s
    q=z['angle_words'].astype(np.int64);E=z['tree_edges'].astype(int)
    x,dead=decode(q,E);one=x[:76];u=x[76:].reshape(*W.shape[:2],76)
    i,j=np.tril_indices(76);scale=np.sqrt(1.+(i!=j))
    Y=np.vstack([w.T@((v[:,i]*v[:,j])*scale) for w,v in zip(W,u)])
    e2=0.
    for k in range(0,len(i),64):
        block=Y[:,k:k+64].T@Y-M[k:k+64]
        e2+=np.vdot(block,block)
    h=A.copy();h[i,j]-=o.ravel()@Y/scale;h[j,i]=h[i,j]
    val,V=np.linalg.eigh(h)
    ind=linear_sum_assignment(-abs(one@V))[1]
    e1=np.linalg.norm((one.T*val[ind])@one-h)
    gap=g0-2*np.minimum(val,0).sum()+.5*np.vdot(o,o)
    l=abs(W).sum(1)
    Lambda=np.abs(val).sum()+.25*np.sum((l+abs(b))**2)
    leff=np.sqrt(gap*(2*Lambda-gap))
    spec=2*np.maximum(val,0).sum()
    mixed=.5*np.sum(l*l-s*s);cross=np.sum(l*abs(b)+s*b)
    neg=np.maximum(0,-(W@W.transpose(0,2,1))).sum()
    corr=2*np.maximum(0,(W@b[...,None])).sum()
    assert abs(spec+mixed+cross-(2*Lambda-gap+g0))<1e-8
    assert neg<=mixed+1e-8 and corr<=cross+1e-8
    return dict(path=str(path),sha=sha(path),shape=list(W.shape),dead=dead,
                e1=e1*1e3,e2=np.sqrt(e2)*1e3,gap=gap,Lambda=Lambda,leff=leff,
                spectrum=spec,mixed=mixed,cross=cross,core_lower=neg,offset_lower=corr,
                gauge_floor=np.sqrt(gap*(-g0+spec+neg+corr)),
                conditional_fixed_core_at_floor=np.sqrt(3.914898*(-g0+neg)))
if __name__=='__main__':
    M,A,g0=official_packed()
    out={}
    for name,p in samples.items():
        out[name]=examine(p,M,A,g0)
        print(name,out[name],peak(),flush=True)
    save('ledger.json',dict(data=out,g0=g0,excess_limit=46.92**2/3.91491+g0,peak=peak()))
