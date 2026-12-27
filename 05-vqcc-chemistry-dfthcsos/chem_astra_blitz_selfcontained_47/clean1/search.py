# SPDX-License-Identifier: Apache-2.0
"""Search adjacent delta chains, changing original words only where dead."""
from discover import *
from material import encode
def chain(root,source,ks,runs):
    Z=dict(np.load(source));w=Z['angle_words'];orig=w.copy()
    dead=deadmask(w,Z['tree_edges'])
    for k in ks:
        both=dead.copy()
        allowprev=k-1 not in CODED
        if allowprev:both[:,5*k:5*k+5]|=dead[:,5*k-5:5*k]
        t=Dataset(w,k,both)
        check(t)
        best=None
        for it in range(runs):
            seed=1777*k+1971+it;rng=Random(seed);V=t.parity(rng)
            hit=candidate(t,rng,V,seed)
            if not hit:continue
            key=lambda r:(len(r['terms']),len(r['edits']))
            if not best or key(hit)<key(best):
                best=hit
                print('candidate',k,seed,key(hit),[m['products'] for m in hit['groups']],flush=True)
            if best and len(best['terms'])<=(148 if t.b==24 else 143):break
        assert best,k
        for a,f in best['edits']:
            for i in bits(f):
                j=5*k+i//7
                if not dead[a,j]:
                    assert allowprev and dead[a,j-5]
                    j-=5
                w[a,j]^=1<<(i%7)
        (root/f'cover{k}.json').write_text(json.dumps(best)+'\n')
        info=encode(w,best,root/f'angle_k_{k}.plan')
        print('DONE',k,info,flush=True)
    assert np.array_equal(deadmask(w,Z['tree_edges']),dead) and not np.any((orig!=w)&~dead)
    np.save(root/f'part{ks[0]}.npy',w^orig)
def combine(root,source):
    Z=dict(np.load(source));w=Z['angle_words'];orig=w.copy()
    dead=deadmask(w,Z['tree_edges'])
    for k in (2,6,8,12):w^=np.load(root/f'part{k}.npy')
    assert np.array_equal(deadmask(w,Z['tree_edges']),dead) and not np.any((orig!=w)&~dead)
    info=[]
    for k in CODED:
        best=json.loads((root/f'cover{k}.json').read_text())
        info.append(encode(w,best,root/f'angle_k_{k}.plan'))
    print('merge',sum(i['ccx'] for i in info),'edits',int((w!=orig).sum()),'dead',int(dead.sum()))
    np.savez(root/'factor.npz',**Z)
    (root/'counts.json').write_text(json.dumps(info,indent=2)+'\n')
if __name__=='__main__':
    import subprocess
    from concurrent.futures import ThreadPoolExecutor
    root=Path(sys.argv[1]);root.mkdir(exist_ok=True)
    source='inherited/guarded.npz'
    if len(sys.argv)>3:chain(root,source,list(map(int,sys.argv[3:])),int(sys.argv[2]))
    else:
        def work(g):
            with (root/f'run{g[0]}.log').open('w') as f:
                subprocess.run([sys.executable,'-u',__file__,str(root),sys.argv[2],*map(str,g)],check=True,stdout=f,stderr=subprocess.STDOUT)
        with ThreadPoolExecutor(4) as p:list(p.map(work,[[2,3,4],[6],[8,9,10],[12,13,14]]))
        combine(root,source)
