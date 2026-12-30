# SPDX-License-Identifier: Apache-2.0
"""Optional post-grid alternating fit. Keep the two-body angles immutable throughout."""
from recovery95 import *
from coset95 import relax
def improve(folder,rounds,mode):
    checkenv();folder=Path(folder).resolve()
    assert folder.is_relative_to(HERE/'runs')
    m=json.loads((folder/'config.json').read_text())
    z=dict(np.load(folder/'initial.npz'))
    x=Raw();x.dual();x.e=z['tree_edges']
    q=z['angle_words'];w=z['W'];o=z['H2_I']-w.sum(1)
    orig=q[N:].copy()
    inputs=load()
    F=Flexible(m['widths'],m['plant'],m['checks'],m['patch'])
    F.check(q)
    lim=np.r_[np.full(32,prefix(F.relaxed.widths)),np.full(44,prefix(F.normal.widths))]
    free=32 if lim[0]==75 else 0
    ga=F.g[:76,:5]>>6
    logs=[]
    start=clock()
    def commit(key,q,w,o):
        F.check(q);assert np.array_equal(q[N:],orig)
        f=folder/(key+'.npz');store(x,q,w,o,f)
        rec=table(f,inputs);savejson(f.with_suffix('.cpu.json'),rec)
        a=rec['official']
        print(folder.parent.name,folder.name,key,round(1000*a['error_1'],6),round(1000*a['error_2'],6),round(a['lambda_eff'],7),rec['passes'],round(clock()-start,1),peak_rss(),flush=True)
        return rec
    for i in range(rounds):
        if mode=='floor':alpha,reg,cut=0.,1e-8,.0196
        else:
            alpha=[.03,.085,.16,.32,.72,1.35,2.4,4.0][min(i,7)]
            reg=4e-7 if i<4 else 9e-7;cut=.01922
        w,o,rec=fit(x,q,w,o,280 if mode=='floor' else 130,alpha,reg,cut)
        y=tensor(decode(q[N:],x.e),w)
        h=x.base-unpack(o.ravel()@y)
        if mode!='floor':
            for j in range(2):
                q[:N],probes=relax(h,q[:N],x.e,F,rounds=3)
                rec.setdefault('word_moves',[]).append(probes)
                if lim[0]:
                    q[:N]=v8.polish_one_fast(h,q[:N],x.e,ga,free_rows=free,n_pref=lim,rounds=9,seed=691+2*i+j)
                F.check(q)
            a=absorb_one(x,y,w,o,decode(q[:N],x.e),.01986)
            if np.linalg.norm(a-o)>1e-10:o=a
        v=commit(mode+str(i),q,w,o);logs.append(rec)
        savejson(folder/(mode+'.json'),dict(steps=logs,process=cpu_info()))
        if v['passes']:break
        if mode!='floor' and v['official']['error_2']>.023 and i>=2:break
if __name__=='__main__':improve(sys.argv[1],int(sys.argv[2]),sys.argv[3])
