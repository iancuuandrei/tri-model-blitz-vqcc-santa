# SPDX-License-Identifier: Apache-2.0
"""One redundant pair gives a bankwise null vector. Its toggles solve
all high-only residual checks, including the partial bank, by one linear solve."""
from defect import geometry
from relation import data
from narrow import narrow
from finish import *
from archive import dump
import subprocess,shutil
def paired(k,w,Z,seed):
    rows,src=data(k,w)
    rng=Random(seed+73*k)
    # Stop at seventeen checks so a 194-column cover has one dependence.
    proc=subprocess.run([str(Path('wide38.exe').resolve()),'2','17','14',str(seed)],input=src,stdout=subprocess.PIPE,check=True)
    actual=[v for i,v in enumerate(targets(w,k)) if i%7<6]
    small=[sum(((x>>(i*8))&1)<<i for i in range(153)) for x in actual]
    legs=[sum((((x>>(i*8+l))^(x>>(i*8)))&1)<<i for i in range(153)) for x in actual for l in (1,2)]
    _,H,_,_=setup()
    R=perp(H+legs,153)
    piv=next(x for x in R if x>>152)
    for line in proc.stdout.splitlines():
        p=list(map(int,line.split()))
        q=p[5:];assert len(q)==3*p[4]
        options=[(a,b,sum(1<<(7*j)for j in bits(c)),c)for a,b,c in zip(q[::3],q[1::3],q[2::3])]
        print('options',k,p[:5],len(span([x*f for a,b,f,c in options for x in (a,b)])),flush=True)
        for it in range(30):
            rng.shuffle(options);used=[];cols=[];S={}
            for a,b,f,c in options:
                T=S.copy()
                add(T,a*f,0);add(T,b*f,0)
                if len(T)-len(S)<(2 if len(S)<192 else 1):continue
                cols.extend([a*f,b*f]);S=T;used.append((a,b,c))
                if len(T)==193:break
            if len(S)!=193:continue
            dep,=kernel(cols);C=span(cols);B=[0]*194
            for i,h in enumerate(rows[:-1],1):
                m=solve(C,h);assert m is not None
                for j in bits(m):B[j]|=1<<i
            for trial in range(3):
                phi=mul(rng.getrandbits(len(R)),R)
                if not phi>>152:phi^=piv
                checks=Z+[phi]
                T=[v|((int((v&phi).bit_count())&1)<<152)for v in B]
                assert all(not ((z&v).bit_count()&1)for v in T for z in checks)
                # With t_h chosen jointly on all rows, dP/dt is a known
                # thirty-bit output vector at each h, since t_h squared = t_h.
                diff=[1<<30]*153;res=small.copy()
                for j,(a,b,c) in enumerate(used):
                    x,y=T[2*j:2*j+2];u=dep>>(2*j)&1;v=dep>>(2*j+1)&1
                    for bit in bits(c):res[bit]^=x&y
                    for h in bits((u*y)^(v*x)^((u&v)*ALLH)):diff[h]^=c
                rhs=sum(((x&z).bit_count()&1)<<(31*j+i)for j,z in enumerate(checks)for i,x in enumerate(res))
                changes=[sum((v*((z>>h)&1))<<(31*j)for j,z in enumerate(checks))for h,v in enumerate(diff)]
                solution=solve(span(changes),rhs)
                if solution is None:continue
                for j in bits(dep):T[j]^=solution
                assert len(span(FREE+T))==153-len(checks)
                assert all(not ((z&v).bit_count()&1)for v in T for z in checks)
                for j,h in enumerate(rows[:-1],1):
                    assert mul(sum(((x>>j)&1)<<i for i,x in enumerate(T)),cols)==h
                for bit,x in enumerate(small):
                    for j,(_,_,c)in enumerate(used):
                        if c>>bit&1:x^=T[2*j]&T[2*j+1]
                    assert all(not (x&z).bit_count()%2 for z in checks)
                terms=[(a<<1,b<<1,T[2*j+1],T[2*j],c)for j,(a,b,c)in enumerate(used)]
                info=dict(k=k,trial=it,phi=hex(phi),checks=[hex(z)for z in checks],rank=len(S),terms=len(terms),high=len(span(FREE+T))-9,linear_rank=len(span(changes)))
                return terms,info
    raise RuntimeError('No lifting solution')
def attempt(k,w,Z,root,alt):
    terms,info=paired(k,w,Z,532+83*alt)
    print('lift',k,info['high'],info['linear_rank'],flush=True)
    dump(f'paired{k}.json',[terms,info])
    p=build(k,27,1000,1300,136+100*k+alt)
    if not p:return
    r=json.loads(p.read_text());r[2].update(phi=info['phi'],checks=info['checks']);dump(p,r)
    for seed in range(913,916):
        f=narrow(p,4,7,seed,1100000)
        if f:break
    else:return
    for z in range(3):
        finish(f,root,1,testps=(6,5,4),startseed=711+z)
        path=root/f'report{k}.json'
        if path.is_file() and json.loads(path.read_text())['high']==143-len(Z):break
    dest=root/f'angle_k_{k}.plan'
    if not dest.exists():return
    from emit import emit,prove
    from kmb import Circuit
    obj=dest.with_suffix('.kmb');obj.write_bytes(emit(dest))
    report=prove(Circuit.from_file(obj),w[:,5*k:5*k+5]^w[:,5*k-5:5*k])
    dump(root/f'proof{k}.json',report);print('PROVED',k,report,flush=True)
    return report
def run(source,name,k,r,both,rounds):
    src=dict(np.load(source));w=src['angle_words'];dead=deadmask(w,src['tree_edges'])
    root=Path(name).resolve();root.mkdir(exist_ok=True)
    rec,solution=geometry(w,dead,k,r,2500,bool(both));print(rec,flush=True)
    if not solution:return
    Z,changed=solution;assert np.array_equal(deadmask(changed,src['tree_edges']),dead)
    assert not np.any((changed!=w)&~dead)
    src['angle_words']=changed;np.savez(root/'factor.npz',**src);dump(root/'test.json',rec)
    os.environ.update(LOAD_NPZ=str(root/'factor.npz'),USE_PAD='0')
    for f in 'wide38.exe cuts.so libfinish.so libnarrow.so subalgebra.so'.split():shutil.copyfile(f,root/f)
    os.chdir(root)
    for alt in range(rounds):
        p=attempt(k,changed,Z,root,alt)
        if p and p['ccx']==244-r:return
if __name__=='__main__':run(*sys.argv[1:3],*map(int,sys.argv[3:]))