# SPDX-License-Identifier: Apache-2.0
"""Add residual projectors on the eight-bit grid and optimize their actual words.
Adapted from the local raw Astra expand.py and rescue.py (Apache-2.0).
"""
from quantize import *
def extend(src,name,B=137,steps=1650):
    t.manual_seed(6841)
    t.use_deterministic_algorithms(True)
    M=np.load('reference.npz')['v']
    D=pack(np.load('density.npy'))
    D=D/np.linalg.norm(D)
    target=M+.00187*np.outer(D,D)
    init=np.load(src+'.npz')
    b=int(init['bits'])
    assert b==8
    wd=init['angle_words'].astype(np.int64)
    R,B0,C=init['w'].shape
    assert 129<=B<=143 and 0<B-B0<=16
    w=gpu(init['w'])
    u=gpu(from_words(wd,b))
    F=Fit(target,w.shape)
    _,y=F.forward(u,w)
    g=(y@t.addmm(F.v,y.T,y,beta=-1.)).view(R,C,-1)
    yr=y.view(R,C,-1)
    # Whiten each copy's error by the copy Gram and search the dominant
    # directions in this metric. Only small eigenproblems need float64.
    gram=cpu(yr@yr.mT).astype(float)
    val,p=np.linalg.eigh(gram)
    gg=(p.transpose(0,2,1)@cpu(g).astype(float))/np.sqrt(np.maximum(val[...,None],0)+.0001)
    val,p=np.linalg.eigh(gg@gg.transpose(0,2,1))
    add=B-B0
    modes=p[:,:,-add:].transpose(0,2,1)@gg
    mat=unpack(modes.reshape(-1,len(D)))
    val,p=np.linalg.eigh(mat)
    extra=p[np.arange(len(p)),:,np.abs(val).argmax(-1)].reshape(R,add,n)
    # Eigensolver sign changes cannot change the added rank-one projectors.
    pivot=np.take_along_axis(extra,abs(extra).argmax(-1,keepdims=True),axis=-1)
    extra*=np.where(pivot<0,-1.,1.)
    a=np.concatenate((np.where(wd>=128,wd-256,wd)*np.pi/128,encode(extra)),axis=1)
    w=t.cat([w,w.new_zeros((R,add,C))],dim=1)
    F=Freeze(target,w.shape,b)
    F.reg=priced(np.zeros(tuple(w.shape)),0.,6.6e-6)
    F.mask[:,:B0]=0.
    x=asvec(gpu(a),w)
    x=train(F,x,steps=steps,update=150,hist=10,eps=.0007,report=750)
    for frac in (.03,.08,.15,.25,.36,.48,.60,.75,.9,1.):
        F.lock(x,1.-(1.-frac)*add/B)
        count=150 if frac<1. else 1100
        x=train(F,x,steps=count,update=min(count,275),hist=10,eps=.0005,report=count)
    a,w=F.split(x)
    q=words(cpu(a).astype(float),b)
    assert np.array_equal(q[:,:B0],wd)
    w=cpu(w).astype(float)
    u=from_words(q,b)
    e,pen=calc(u,w,M)
    np.savez(name+'.npz',angle_words=q,w=w,bits=b,progress=1.)
    info=dict(src=src,brot=b,name=name,shape=w.shape,raw_error_2=e,mixed_price_Ha=pen,
              sha256=sha256(Path(name+'.npz').read_bytes()).hexdigest())
    Path(name+'.json').write_text(json.dumps(info,indent=2))
    print('EXTENDED',info,flush=True)
if __name__=='__main__':
    for job in sys.argv[1:]:
        src,name,B=job.split(':')
        extend(src,name,int(B))
