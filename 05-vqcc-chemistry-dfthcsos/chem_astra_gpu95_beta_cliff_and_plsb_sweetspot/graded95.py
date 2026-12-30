# SPDX-License-Identifier: Apache-2.0
"""Nested pure-high prefix projection with exact per-bank minimization in the diagonal metric."""
from rowproj95 import *
def graded(h,e,q2,flex):
    ev,V=np.linalg.eigh(h);ix=np.argsort(-abs(ev));ev=ev[ix];U=V[:,ix].T
    t=chart(angles(U,e),e,0)[0]/STEP
    g=flex.g[:N];y=(t-g+64)%128-64
    step=np.arange(8);near=step+8*np.rint((y[:,:,None]-step)/8).clip(-4,3)
    stiffness=(ev*ev)[:,None]*((U*U)@splitmass(e).T)
    cost=(y[:,:,None]-near)**2*stiffness[:,:,None]
    out=np.rint(y).clip(-32,31).astype(int)
    for bank in range(5):
        lo,hi=16*bank,min(76,16*bank+16);K=flex.at(lo)
        assert K.plant
        mx=max(K.widths);sy=np.arange(1<<mx);price=np.zeros(len(sy));slots=[]
        if not mx:continue
        for k in range(15):
            r=max(K.widths[k:k+2])
            if not r:continue
            B,H=members(tuple(map(tuple,K.checks[:r])))
            a=sum(cost[lo:hi,5*k+l,B[:,:,l]] for l in range(5))
            price+=a.min(2).sum(0)[sy%len(B)]
            slots.append((k,B,a.argmin(2)))
        code=int(price.argmin()) if bank!=4 else int(((dbits(q2[0,-5:].reshape(1,5))@H.T&1)@(1<<np.arange(mx)))[0])
        for k,B,ids in slots:
            s=code%len(B);b=B[s,ids[:,s]]
            out[lo:hi,5*k:5*k+5]=np.take_along_axis(near[lo:hi,5*k:5*k+5],b[:,:,None],axis=-1)[:,:,0]
    q=((out+g)%128).astype('u1')
    flex.relaxed.check(q[:32],0)
    flex.normal.check(np.vstack([q[32:],q2[:4]]),32)
    return q
def main():
    checkenv()
    import rowproj95
    rowproj95.projection=graded
    x=Raw();inp=load()
    base=HERE/'runs/S4_graded_14_planted'
    for tag in ('0','2','4','all'):
        d=base/('patch'+tag)
        cfg=json.loads((d/'config.json').read_text())
        z=dict(np.load(d/'initial.npz'))
        x.e=z['tree_edges'];w=z['W'];o=z['H2_I']-w.sum(1)
        q2=z['angle_words'][N:]
        h=x.base-unpack(o.ravel()@tensor(decode(q2,x.e),w))
        q1,info=alternate(x,h,q2,cfg,cfg['patch'])
        q=np.vstack((q1,q2));Flexible(cfg['widths'],cfg['plant'],cfg['checks'],cfg['patch']).check(q)
        f=d/'nested.npz';store(x,q,w,o,f)
        rec=table(f,inp);rec['trajectory']=info
        savejson(f.with_suffix('.cpu.json'),rec)
        print(tag,rec['official'],rec['passes'],peak_rss(),flush=True)
if __name__=='__main__':main()
