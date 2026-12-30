# SPDX-License-Identifier: Apache-2.0
"""Reopen all individual one-body roots, keeping every legal delta exactly.
A trial is retained only after repeating the eigensystem assignment.
"""
from hybrid93 import *
def polish_rows(h,q,e,groups,steps):
    moves=np.zeros((len(groups)*5,63,75),'u1')
    for s,cc in enumerate(groups):
        for j in range(5):
            for k in cc:moves[5*s+j,:,5*k+j]=np.arange(1,64)
    moves=moves.reshape(-1,75)
    rng=np.random.default_rng(193)
    q=q.copy()
    rows=decode(q,e)
    err,ev,U,vals,pr=matched(h,rows)
    score=np.vdot(err,err)
    for it in range(steps):
        old=score
        for j in rng.permutation(N):
            extra=bank.physical(q[j]^moves,q[j])
            v=decode(extra,e)
            r=rows[j]
            a=vals[j]*(err-vals[j]*np.outer(r,r))
            prod=v@a
            one=(prod*v).sum(1)-r@a@r
            best=np.argmin(one)
            # Evaluate the best few pairs from a linearized cross term.
            ii=np.arange(len(one)).reshape(-1,63)
            target=ii[:,0]+one.reshape(-1,63).argmin(1)
            t=(v[target]-r)
            pair=one[target,None]+one[target][None,:]+2*(t@a)@t.T
            pair[np.triu_indices(len(pair))]=np.inf
            kk=np.argpartition(pair.ravel(),6)[:6]
            i1,i2=np.unravel_index(kk,pair.shape)
            moves2=moves[target[i1]]^moves[target[i2]]
            opt=np.vstack([q[j],extra[best],bank.physical(q[j]^moves2,q[j])])
            w=decode(opt,e)
            loss=(w*(w@a)).sum(1)
            k=loss.argmin()
            if k==0 or loss[k]>=loss[0]-1.e-15:continue
            updated=rows.copy();updated[j]=w[k]
            er,ev,U,values,pr=matched(h,updated)
            test=np.vdot(er,er)
            if test<score-1.e-14:
                rows,err,vals,score=updated,er,values,test
                q[j]=opt[k]
        if old-score<1.e-11:break
    return q
def run(src):
    path=(HERE/src/'table.npz').resolve()
    assert path.is_relative_to(HERE)
    info=json.loads((path.parent/'hybrid.json').read_text())
    assert info['table_sha256']==digest(path)
    x=Raw()
    with np.load(path) as a:
        q,w,x.e=a['angle_words'],a['W'],a['tree_edges'];o=a['H2_I']-w.sum(1)
    orig=q.copy()
    locks=info['base']['locks']+[l['k'] for l in info['labels']]
    parts=components(locks);dest=path.parent/'one';dest.mkdir()
    trace=[]
    for i in range(4):
        h=x.base-unpack(o.ravel()@tensor(decode(q[N:],x.e),w))
        q[:N]=polish_rows(h,q[:N],x.e,parts,3)
        o=offsets(x,q,w,o)
        rec=diagnostics(x,q,w,o)
        trace.append(rec)
        print(src,i,peak_rss(),flush=True)
        if rec['e1_mHa']<19.92:break
    for k in locks:assert np.array_equal(np.bitwise_xor(*col.ends(orig,k)),np.bitwise_xor(*col.ends(q,k)))
    assert np.array_equal(q[N:],orig[N:])
    f=dest/'table.npz';store(x,q,w,o,f)
    info.update(source=src,source_sha256=digest(path),table_sha256=digest(f),trace=trace,process=cpu_info())
    savejson(dest/'hybrid.json',info)
    subprocess.run([sys.executable,'-u','-B',str(HERE/'receipt92.py'),str(f)],check=True)
if __name__=='__main__':run(sys.argv[1])
