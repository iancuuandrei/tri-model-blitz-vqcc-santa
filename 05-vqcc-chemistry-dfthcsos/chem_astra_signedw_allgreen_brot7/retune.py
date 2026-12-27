# SPDX-License-Identifier: Apache-2.0
"""A local search for lower normalization under an active one-body error budget."""
from onefit import *
def tune(tag,name,ceiling=46.8997,steps=26):
    f=np.load('reference.npz')
    M=f['v'];A=f['a'];G=float(f['g0'])
    z=dict(np.load(tag+'.npz',allow_pickle=False))
    edges[:]=z['tree_edges']
    W=z['W'];U=z['U'];Y=makeY(U,W)
    ow=z['angle_words'][:n].copy()
    o=(z['H2_I']-W.sum(1)).ravel()
    def probe(o,v):
        R,O,H=correct(W,o,A,Y,G)
        return metrics(H,G,R,O,v,0.),R,O
    rec=[]
    limit=.01994
    for it in range(steps):
        H=A-unpack(o@Y)
        V=from_words(ow,7)
        r,R,O=probe(o,V)
        print('tune',it,r['error_1']*1000,r['lambda_eff'],flush=True)
        rec.append(dict(iteration=it,err=r['error_1'],eff=r['lambda_eff']))
        if r['lambda_eff']<ceiling and r['error_1']<limit:break
        d,Q=np.linalg.eigh(H)
        rows,idx=linear_sum_assignment(-np.abs(V@Q))
        Pv=pow2(V[rows[np.argsort(idx)]])
        Pe=pow2(Q.T)
        J=Y-(Y@Pe.T)@Pv
        F=pack(H)-d@Pv
        # First-order steering from the positive trace and mixed-sign excess.
        # Evaluate the full scaled function for each candidate displacement.
        s=R.sum(1)
        active=np.clip((O+s)/.002,-1,1)
        g=.5*(s+abs(R).sum(1)*active).ravel()-Y@(np.clip(d/.004,0,1.)@Pe)
        best=(r['lambda_eff']+max(0.,r['error_1']-limit)*40,None)
        for ridge in (.012,.0012,.00012):
            Hn=J@J.T
            Hn.flat[::len(Hn)+1]+=ridge
            dx,dy=solve(Hn,np.stack((J@F,g),1),assume_a='pos',check_finite=False).T
            dy/=np.linalg.norm(dy)
            for s0 in (.002,.006,.014,.028,.045,.080,.15):
                step=dx-s0*dy
                new=o+step
                score=probe(new,V)[0]
                cost=score['lambda_eff']+max(0.,score['error_1']-limit)*40
                if cost<best[0]:best=(cost,new)
        if best[1] is None:break
        o=best[1]
        ow,e=polish(A-unpack(o@Y),ow,7,steps=10,seed=637+it)
    gauge=canonical(np.vstack([ow,z['angle_words'][n:]]),7)
    rows=from_words(gauge,7)
    z['U']=rows[n:].reshape(U.shape)
    _,R,O=probe(o,rows[:n])
    z.update(W=R,H2_I=O+R.sum(1),angle_words=gauge)
    y=makeY(z['U'],R)
    h=A-unpack(O.ravel()@y)
    result=metrics(h,G,R,O,rows[:n],np.linalg.norm(y.T@y-M))
    result.update(**weight_diagnostics(z['U'],R,O,h,G,result),trace=rec)
    print('final',result,flush=True)
    np.savez(name+'.npz',**z)
    Path(name+'.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':tune(*sys.argv[1:])
