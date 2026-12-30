# SPDX-License-Identifier: Apache-2.0
"""Constrained #98 regrowth. The free prefix is the only legal proposal domain."""
from pathlib import Path
import os,sys
os.environ['SHAPE144']='11_127_'+sys.argv[1][-2:]
from regrow98 import *
import polish96,joint96,regrow98
from working_set import limit_rss
limit_rss(202)
def go(key):
    src=HERE.parent/'inputs'/(key+'.npz')
    prior=HERE.parent/'exports'/('retry'+key+'.npz')
    q,w,o=loadq(src);dest=HERE.parent/'exports'
    raw=Raw();raw.e=np.load(src)['tree_edges']
    with np.load(HERE.parent/'context.npz') as z:
        raw.d=z['d'];raw.gap=float(z['gap'])
        raw.target=raw.M+np.outer(raw.d,raw.d)*(2*max(raw.gap-3.914912,0)/(raw.d@raw.d)**2)
    cut=15 if key.startswith('H1') else 10
    fixed=q[:,cut:].copy();srcq=q.copy()
    prefix=np.load(prior)['angle_words'];assert np.array_equal(prefix[:,cut:],fixed)
    def validate():
        pure(q)
        assert np.array_equal(q[:,cut:],fixed)
    def restricted(x,g,h,spec,start,margin,conditional=False):
        assert not spec
        g=g.copy();g[:,cut:]=0
        y,gain,groups=proposal(x,g,h,[],start,margin,conditional)
        assert np.array_equal(x[:,cut:],y[:,cut:])
        return y,gain,groups
    joint96.proposal=polish96.proposal=restricted
    def mark(i):
        validate()
        y=y_of(decode(q[76:],raw.e),w)
        m,_=summary(raw,y,w,o,decode(q[:76],raw.e));m['e2_mHa']=1000*np.linalg.norm(y.T@y-raw.M)
        print('MARK',key,i,m,'peak',peak_rss(),flush=True)
        if i>=0:
            dst=dest/('regrow'+key+'_'+str(i)+'.npz')
            store(raw,q,w,o,dst)
            savejson(dst.with_suffix('.json'),dict(src=digest(src),prefix=digest(prior),sha256=digest(dst),metrics=m,n_free=cut,frozen=np.array_equal(q[:,cut:],fixed),peak=peak_rss()))
        return m
    # Greedily reintroduce GPU proposals under the joint finite-change test.
    y=y_of(decode(q[76:],raw.e),w);u=decode(q[76:],raw.e)
    rows=decode(q[:76],raw.e);H=raw.base-unpack(o.ravel()@y)
    e,ev,U,vals,perm=matched(H,rows)
    idx=np.flatnonzero((q[76:]!=prefix[76:]).any(axis=1))
    alt=prefix[76:][idx]
    z=(w@o[:,:,None]).reshape(-1)
    for i in range(0,len(idx),160):
        loc=idx[i:i+160]
        q[76:],n,d=joint96.accept(q[76:],loc,alt[i:i+160],u,w,raw.e,y,raw.target,rows,e,U,perm,z,.015)
        validate()
        if n:
            u=decode(q[76:],raw.e);y=y_of(u,w)
            e,ev,U,vals,perm=matched(raw.base-unpack(o.ravel()@y),rows)
    print('adopted',np.count_nonzero(srcq!=q),flush=True)
    m=mark(-1)
    for i,eta in enumerate((4e-7,1e-7,3e-8,6e-7)):
        for j in range(8):
            a=(.09 if m['e1_mHa']>35 else .028 if m['e1_mHa']>23 else .013 if m['e1_mHa']>20.3 else .004 if m['e1_mHa']>19 else .0004)*[.6,1.3,.85,.45][i]
            if j in (3,7):a*=.25
            n=regrow98.step_joint(raw,q,w,o,[],a,j);validate()
            if not n:break
        y=y_of(decode(q[76:],raw.e),w)
        H=raw.base-unpack(o.ravel()@y)
        q[:76],_=polish96.one(q[:76],H,raw.e,[],6);validate()
        o=absorb_one(raw,y,w,o,decode(q[:76],raw.e),cut=.0197)
        w,o=gap_retract(raw,y,w,o)
        w,o,st=regrow98.continuation(raw,q,w,o,14.,eta,.01985,n=210)
        validate()
        m=mark(i)
        if max(m['e1_mHa'],m['e2_mHa'])<19.998:break
if __name__=='__main__':go(sys.argv[1])
