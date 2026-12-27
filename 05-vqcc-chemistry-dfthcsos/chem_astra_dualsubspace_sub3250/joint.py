# SPDX-License-Identifier: Apache-2.0
"""Search from a numerical table. For each k compare fresh factorizations
in a small family of invertible binary bases. Keep no solver state between runs."""
from triangular import *
from symmetry import symmetry,transform,rotations,decode_words
from concurrent.futures import ThreadPoolExecutor
import subprocess
def retarget(plan,ops):
    lines=plan.read_text().splitlines()
    forward=['c '+str(i)+' > '+str(j) for i,j in ops]
    plan.write_text('\n'.join(lines[:4]+forward+lines[4:]+forward[::-1])+'\n')
def work(path,name,mode,seed,allow_gl,limit=3,chain=0):
    dest=Path(name);dest.mkdir(exist_ok=True,parents=True)
    z,meta=symmetry(path,mode,seed);w=z['angle_words'];orig=w.copy()
    initial=decode_words(z);dead=deadmask(w,z['tree_edges'])
    solved=set();summary=[]
    order=CODED if not chain else [3,2,4,6,9,8,10,13,12,14]
    for k in order:
        allow=dead.copy()
        if k-1 not in solved:allow[:,5*k:5*k+5]|=dead[:,5*k-5:5*k]
        if k+1 in solved:allow[:,5*k:5*k+5]&=False
        if k+1 in solved and k-1 not in solved:allow[:,5*k:5*k+5]=dead[:,5*k-5:5*k]
        best=None;trials=[]
        for r,ops in enumerate(rotations(90210+41*k,4 if allow_gl else 0)):
            W=transform(w,ops);H=transform(allow,ops)
            t=Dataset(W,k,H);check(t)
            entry=dict(basis=ops,rank=t.b,costs=[])
            trials.append(entry)
            if t.b not in (23,24):continue
            for i in range(limit):
                s=77143+200*k+i
                rec=optimize_trial(t,s)
                if rec is None:continue
                n=len(rec['terms'])
                entry['costs'].append(n+79)
                # Fewer products first, then fewer address CNOTs, then
                # fewer dead-cell changes. No run depends on timing.
                key=(n,len(ops),len(rec['edits']),i)
                if best is None or key<best[0]:best=(key,ops,rec)
                if n<=(147 if t.b==24 else 142):break
        if best is None:raise RuntimeError(('no fit',k,name))
        key,ops,rec=best
        addr=transform(np.arange(A),ops)
        for a,f in rec['edits']:
            a=addr[a]
            for i in bits(f):
                j=5*k+i//7
                if k+1 in solved or not dead[a,j]:
                    assert k-1 not in solved and dead[a,j-5]
                    j-=5
                w[a,j]^=1<<(i%7)
        plan=dest/f'angle_k_{k}.plan'
        info=encode(transform(w,ops),rec,plan,save=False)
        assert info['ccx']==key[0]+79
        retarget(plan,ops);solved.add(k)
        info.update(ops=ops,seed=rec['seed'],edits=len(rec['edits']),groups=rec['groups'],trials=trials)
        print(name,k,info['ccx'],ops,[x['products'] for x in rec['groups']],flush=True)
        summary.append(info)
        (dest/'progress.json').write_text(json.dumps(summary,indent=2))
    assert np.array_equal(deadmask(w,z['tree_edges']),dead)
    assert not np.any((orig!=w)&~dead)
    delta=float(np.max(abs(initial-decode_words(z))));assert delta<1e-14
    meta.update(max_dead_deviation=delta,dead_cells=int(dead.sum()),changed_dead=int((w!=orig).sum()),
                out_of_support=int(((w!=orig)&~dead).sum()),coded=sum(x['ccx'] for x in summary),rows=summary)
    np.savez(dest/'factor.npz',**z)
    (dest/'analysis.json').write_text(json.dumps(meta,indent=2))
    print('TOTAL',name,meta['coded'],meta['changed_dead'],flush=True)
def compare(path,out,workers=2):
    out=Path(out);out.mkdir(exist_ok=True)
    def trial(x):
        name,mode,gl=x
        with (out/(name+'.log')).open('w') as f:
            subprocess.run([sys.executable,'-u',__file__,'one',path,str(out/name),mode,'0',str(gl),'4','0'],stdout=f,stderr=subprocess.STDOUT,check=True)
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(trial,[('both','blocks',1),('gl','unchanged',1),('axis','unchanged',0),('rows','blocks',0)]))
if __name__=='__main__':
    if sys.argv[1]=='one':work(*sys.argv[2:5],*map(int,sys.argv[5:]))
    elif sys.argv[1]=='compare':compare(*sys.argv[2:4])
