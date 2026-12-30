# SPDX-License-Identifier: Apache-2.0
from merge_proof import *
def finish():
    db=cache()
    s=json.loads((HERE/'phase_certificate.json').read_text())
    base=np.array(sorted({x-1 for v in s['cases']+[s['ceiling']]for x in v['x']}))
    found=read_found()
    pool=np.load(HERE/'slack.npy',mmap_mode='r')
    mix=pool[:2].min(axis=0)
    for sz in (0,1400,8000,40000,150000):
        remain=sorted(set(CASES)-found.keys())
        if not remain:break
        ix=np.union1d(base,np.argpartition(mix,sz)[:sz])
        part=db[ix];t=part['tol']
        w0,e0=columns(part,0);w1,e1=columns(part,1)
        for i,j,m in remain:
            mask=(1<<i)|(1<<j)
            g=combine(w0,i,j,m)
            h=combine(w1,i,j,m)
            ok=((w0&~mask)==(w1&~mask))&(g==h)
            # A common offset and an arbitrary weight for the merged control.
            A=features(w0[ok],j);A[:,i]=g[ok]
            e=e0[ok]-(w0[ok]&mask)*S
            b=np.r_[t[ok]-e,t[ok]+e]/S
            lp=linprog([0]*33+[-1],A_ub=np.c_[np.r_[A,-A],np.ones(2*len(A))],b_ub=b,bounds=(None,None),options=dict(threads=1))
            if not lp.success or lp.fun<=0:continue
            u=np.flatnonzero(abs(lp.ineqlin.marginals)>1e-10)
            signs=1-2*(u>=len(A)).astype(np.int64)
            sub=u%len(A)
            try:weights=relation(A[sub],signs)
            except AssertionError:continue
            coeff=[int(b)*w for b,w in zip(signs,weights)]
            x=(ix[ok][sub]+1).tolist()
            rows={v:(int(db['ref'][v-1]),int(db['tol'][v-1]))for v in x}
            if checkterm(x,coeff,rows):found[i,j,m]=clean(x,coeff)
        write(found)
        print(sz,len(found),sorted(set(CASES)-found.keys())[:15],flush=True)
if __name__=='__main__':finish()
