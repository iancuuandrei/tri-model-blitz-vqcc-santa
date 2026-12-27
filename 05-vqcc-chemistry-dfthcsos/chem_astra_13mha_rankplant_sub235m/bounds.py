# SPDX-License-Identifier: Apache-2.0
"""A posteriori bounds on refitting the actual discrete tables."""
from measure import *
from chains import mixed_rank

def stored(name):
    with np.load(Path(name)/'submission.npz') as z:
        w=z['W']
        o=z['H2_I']-w.sum(1)
        u=from_words(z['angle_words'],int(z['brot']))[76:].reshape(*w.shape[:2],76)
        return w,o,u,mixed_rank(z['angle_words'],int(z['brot']))

def run(tags):
    v,a,g0=load()
    result={}
    for tag in tags:
        w,o,u,_=stored(tag+'_uncoded')
        anchor=o.ravel()@makeY(u,w)
        for suffix in ['uncoded','p2']:
            name=tag+'_'+suffix
            w,o,u,r=stored(name)
            x=makeY(u,w)
            H=x@x.T
            h=x@anchor
            fit=np.linalg.lstsq(H,h,rcond=1.e-13)[0]
            ls=float(np.linalg.norm(anchor-fit@x))
            # The stronger test allows an arbitrary cross-group coefficient for
            # every projector. Hence even changing the block weights cannot help.
            p=(u[:,:,i]*u[:,:,j]*fac).reshape(-1,len(fac))
            q,_,_=qr(p.T,mode='economic',pivoting=True,check_finite=False)
            m=q.T@v
            floor=1000*float(np.linalg.norm(v-q@((m@q)@q.T)))
            free=float(np.linalg.norm(anchor-q@(q.T@anchor)))
            actual=float(np.linalg.norm(anchor-o.ravel()@x))
            e2=1000*float(np.linalg.norm(x.T@x-v))
            assert e2>=floor-1.e-6
            assert free<=ls+1.e-7 and ls<=actual+1.e-7
            entry=dict(sum_r=sum(r),e2_mHa=e2,fixed_words_relaxed_e2_floor_mHa=floor,
                       actual_anchor_drift_mHa=1000*actual,fixed_weights_best_anchor_drift_mHa=1000*ls,
                       relaxed_anchor_drift_floor_mHa=1000*free)
            print(name,entry,flush=True)
            result[name]=entry
            Path('fixed_bounds.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':run(sys.argv[1:])
