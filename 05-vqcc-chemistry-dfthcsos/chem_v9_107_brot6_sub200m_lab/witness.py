# SPDX-License-Identifier: Apache-2.0
from groups import *
from refine import fit
import reference
def psd(name,c=640):
    e,w,b,U=get(name)
    lam=np.load('evals.npy')[:c]
    # Project the leading PSD square root onto the dictionary with one common group.
    Z=np.load('modes.npy',mmap_mode='r')[:c]*np.sqrt(lam[:,None])
    weights,D=fit(U,Z)
    del Z,D
    wt=weights[None]
    actual=replay(U,wt)
    log('unrestricted PSD',actual)
    out=name+'_psd'
    np.savez(out+'.npz',tree_edges=e,words2=w,w_b_rho_c=wt,bits=b)
    info=dict(name=out,sha256=sha(out+'.npz'),shape=list(wt.shape),maxweight=float(abs(wt).max()),
              e2_mHa=actual,peak_bytes=peak())
    save(out+'.json',info)
def raw(name):
    file=name+'_psd'
    assert json.loads(Path(file+'.json').read_text())['e2_mHa']<=22
    # Native official decoder and fixed shifts. Keep only the packed pairs
    # to avoid allocating the 76^4 expansion of the reference.
    from dfthc_math import reconstruct_u_vectors,symmetric_from_lower
    e,w,b,U=get(file)
    assert b==6 and w.max()<64 and e.shape==(75,2)
    seen={0}
    for p,q in e:
        assert p in seen and q not in seen;seen.add(q)
    u=reconstruct_u_vectors(w/32.,e)
    delta=float(np.max(abs(u-U)));assert delta<1.e-12
    u/=np.linalg.norm(u,axis=1,keepdims=True)
    wt=np.load(file+'.npz')['w_b_rho_c'][0]
    Y=wt.T@proj(u)
    sh=reference.load_fixed_shifts()
    s=symmetric_from_lower(sh['Hsym_lower'],N).astype(float)[I,J]*S
    f=reference.check_fcidump()
    raw=np.zeros((P,P),np.float32)
    lookup=np.zeros((77,77),int);lookup[I+1,J+1]=lookup[J+1,I+1]=np.arange(P)
    count=0
    with f.open('rb') as lines:
        for line in lines:
            if b'&END' in line:break
        for line in lines:
            fields=line.split()
            if len(fields)!=5 or fields[4]==b'0':continue
            val,i,j,k,l=fields
            a=lookup[int(i),int(j)];b=lookup[int(k),int(l)]
            raw[a,b]=raw[b,a]=float(val);count+=1
    diag=np.flatnonzero(I==J);M=matrix();err=0.;absmax=0.
    for i in range(0,P,48):
        h=raw[i:i+48].astype(float)
        h*=S[i:i+len(h),None];h*=S[None,:]
        for j in diag:
            if i<=j<i+len(h):h[j-i]+=.5*s
            h[:,j]+=.5*s[i:i+len(h)]
        absmax=max(absmax,float(np.max(abs(h-M[i:i+len(h)]))))
        h-=Y[:,i:i+len(h)].T@Y;err+=np.vdot(h,h)
    val=float(1000*np.sqrt(err))
    assert absmax<1.e-12 and abs(json.loads(Path(file+'.json').read_text())['e2_mHa']-val)<1.e-7
    data=dict(e2_raw_mHa=val,count=count,word_decoder_max_delta=delta,cache_max_delta=absmax,
              fcidump_sha256=reference.FCIDUMP_SHA256,fixed_sha256=reference.FIXED_SHIFTS_SHA256,
              witness=file,peak_bytes=peak())
    log(data);save(file+'_raw.json',data)
if __name__=='__main__':
    (psd if sys.argv[1]=='psd' else raw)(sys.argv[2])

