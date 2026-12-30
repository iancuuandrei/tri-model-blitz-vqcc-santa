# SPDX-License-Identifier: Apache-2.0
"""Separate, disclosed hybrid starts from Apache research trajectories 91 and 105."""
from grouping import *
from sub200_atlas import row
SHAPES=[(24,63,20),(26,63,20),(16,95,26),(15,95,26),(22,63,24),(28,47,22),(30,47,20),(32,47,19),(34,47,18),(18,63,26)]
def source(r,b):
    if b==47 or (b==63 and r==22):
        name='28_47_28' if b==47 else '22_63_26'
        f=ROOT.parent/'chem_astra_gpu91_nonthrash_shape_cliff_scout'/'runs'/name/'s30000'
        meta=json.loads((f/'cpu.json').read_text())
        f=f/'corrected'
        assert sha(f/'state.json')==meta['corrected_sha256']
        pins=json.loads((f/'state.json').read_text())
        for a in ('u','w','o'):
            assert sha(f/(a+'.npy'))==pins[a]
        w=np.load(f/'w.npy')
        u=np.load(f/'u.npy').reshape(*w.shape[:2],N)
        o=np.load(f/'o.npy')
        tag=dict(source='91/'+name,hashes=pins)
        target=meta['official']['error_2']*1000
    else:
        name='15_95_29' if b==95 else ('20_63_26' if r<22 else '24_63_24')
        f=P/'checkpoints'/(name+'.npz')
        meta=json.loads(f.with_suffix('.json').read_text())
        assert sha(f)==meta['sha256']
        with np.load(f) as z:
            u,w,o=z['U'],z['W'],z['H2_I']
        tag=dict(source='105/'+name,sha256=meta['sha256'])
        target=meta['e_c_mHa']
    u=unit(u)
    tag.update(chem(ymat(u,w),w,o))
    assert abs(tag['e_c_mHa']-target)<1e-6
    return u,w,tag
def trial(r,b,c):
    zero=time.monotonic()
    key=f'{r}_{b}_{c}'
    u,w,meta=source(r,b)
    print(key,meta['source'],meta['e_c_mHa'],peak(),flush=True)
    rec=dict(shape=[r,b,c],origin=meta,rank_lower_mHa=1000*np.linalg.norm(eig[r*c:]))
    if r<len(u):
        # Greedily drop groups with least self Gram Frobenius energy.
        y=ymat(u,w).reshape(len(u),-1,D)
        order=np.argsort(-np.linalg.norm(y@t(y),axis=(1,2)))[:r]
        del y
        u,w=u[order],w[order]
        rec['selected']=order.tolist()
    old=len(u)
    if r>old:
        ue,we,rec['spectral_new']=extra(u,w,r-old,b,c)
        u=np.concatenate((u,ue))
        w=np.concatenate((w,np.pad(we,((0,0),(0,0),(0,w.shape[-1]-c)))))
    a=Blocks(u)
    x0=a.x(w)
    x,rec['uniform']=a.solve(x0,[c]*r,ns=14)
    print(key,'uniform',rec['uniform'],peak(),time.monotonic()-zero,flush=True)
    rec['rank_tests']=spread_tests(a,x0,c)
    # Anchor rotation via the best column subset of the original W, then reduce the mixed-sign cost.
    import scipy.linalg as la
    ref=np.stack([m[:,la.qr(m,pivoting=True,mode='economic')[2][:c]] for m in x0])
    wc=a.weights(align(x,ref))
    del a
    cand,o,rec['corrected']=correct(u,wc,380)
    rec['resources']=row(r,b,c,lam=rec['corrected']['lambda_eff'])
    rec['peak_RSS']=peak()
    rec['seconds']=time.monotonic()-zero
    Path('hybrid').mkdir(exist_ok=True)
    np.savez('hybrid/'+key+'.npz',U=u,W=cand,H2_I=o,raw=wc)
    save('hybrid/'+key+'.json',rec)
    print(key,rec['corrected'],peak(),rec['seconds'],flush=True)
if __name__=='__main__':
    for shape in SHAPES:
        if not Path('hybrid/%d_%d_%d.json'%shape).exists(): trial(*shape)
