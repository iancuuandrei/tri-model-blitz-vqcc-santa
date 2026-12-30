# SPDX-License-Identifier: Apache-2.0
"""Independent audit of proposed m=6 words. Check the actual arithmetic
interfaces (v, min(k,7), P) and (v, min(k,7), U). A phase fit alone does
not certify a reversible implementation. Numeric oracle imported from lane.
"""
from round_lp import *
SHORT=HERE.parent/'neon58_short'
sys.path.insert(0,str(SHORT))
from verify_a1_pass import FD, VFC, E, TB, A0, T, binom_cubic_a1_m6_7bit
SPECS=json.loads((SHORT/'a1_champions_3133452.json').read_text())
def front(j):
    path=HERE/('p%d.npy'%j)
    if path.exists():return np.load(path,mmap_mode='r')
    db=np.empty(N,dtype=[('q','u1'),('k','u1'),('p','i4')])
    conf=SPECS[j]
    for sl in batches():
        x=np.arange(sl.start+1,sl.stop+1,dtype=np.int64)
        k,n,q,dr=FD.norm_root_full_m(x,6,small_n=conf['small_n'])
        s1,_,w1=VFC.div1_a1_m6_exact_ext(q,dr,m=6,F1=5)
        D=E.div2_dividend_m(s1,18)
        z2,_,w2=A0.tapered_odd_div(q,D,6,K=11,rows=19,F=j+1)
        assert not w1 and not w2
        p=-(z2[1]<<19)
        for t in range(2,21):p+=((1-z2[t])<<(20-t))
        p^=np.where(k<=7,0,k-7)
        db[sl]['k']=k;db[sl]['q']=q;db[sl]['p']=p
    np.save(path,db)
    return db
def formula(j):
    t=np.arange(-8192,8192,dtype=np.int64)
    sq=TB.ho_folded_square_precise(t,14,15,frac_bits=1)
    f3=[binom_cubic_a1_m6_7bit,FD.binom_cubic_a1_m6_6bit][j](t,6)
    return t,sq,f3
def evaluate(db,f):
    p=db['p'].astype(np.int64)
    u=2*p+f[(p>>6)+8192]
    w=np.empty(N,np.int64)
    for sl in batches():
        y,_=E.main_m(db['q'][sl].astype(np.int64),u[sl],6)
        w[sl]=T.obs_standard(y,db['k'][sl].astype(np.int64))
    return u,w
def lookup(db,u):
    def group(b):
        return ((np.minimum(db['k'],7).astype(np.int64)*64+db['q']-64)<<22)+(b%(1<<22))
    def cases(g):
        order=np.argsort(g,kind='stable')
        ix=np.flatnonzero(g[order[1:]]==g[order[:-1]])
        return int(len(ix)),[[int(order[i])+1,int(order[i+1])+1]for i in ix[:3]]
    p=cases(group(db['p'].astype(np.int64)));full=cases(group(u))
    return dict(pre=p,post=full)
def all_pairs(f):
    p=np.arange(-(1<<19),1<<19,dtype=np.int64)
    u=2*p+f[(p>>6)+8192]
    return int(len(p)-len(np.unique(u)))
def recheck(j):
    ref=cache()
    db=front(j);t,q,c=formula(j)
    f=q+c+1
    u,w=evaluate(db,f)
    info=lookup(db,u)
    doc=SPECS[j];cfg=doc['lp']
    error=((w.astype(np.uint64)<<28)-ref['ref']).view(np.int64)
    sl=ref['tol']-np.abs(error+apply(w,cfg['delta'])+cfg['bias'])
    assert int(np.min(sl))==cfg['integer_margin_ticks']
    assert [int(u.min()),int(u.max())]==doc['U_range']
    out=dict(variant=doc['name'],N=N,neutral_bias_margin=int(np.min(sl)),range=doc['U_range'],
        correction_grid_duplicates=all_pairs(f),state_duplicates=info,witnesses=[])
    for one,two in info['post'][1]:
        ids=np.asarray([one-1,two-1])
        out['witnesses'].append(dict(x=[one,two],k=db['k'][ids].tolist(),qv=db['q'][ids].tolist(),p=db['p'][ids].tolist(),u=u[ids].tolist()))
    print(out,flush=True)
    save('audit_m6_%d.json'%j,out)
    return out
if __name__=='__main__':
    for j in range(2):recheck(j)
