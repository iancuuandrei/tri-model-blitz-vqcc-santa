# SPDX-License-Identifier: Apache-2.0
from support38 import *
from ctypes import byref
def finish(path,root,seeds=10,testps=(5,4),startseed=711):
    root=Path(root);root.mkdir(exist_ok=True)
    pp,terms,q,meta,initial=footprint(path);g=meta['goal'];k=meta['k']
    phi=int(meta.get('phi','0'),16)
    rng=Random(startseed+73*k)
    raw=np.load(os.environ['LOAD_NPZ'])['angle_words']
    free=terms[:g];rest=terms[g:]
    print('start',k,initial,len(q),len(free),len(rest),flush=True)
    lib=CDLL(str(Path('libfinish.so').resolve()))
    fn=lib.suffix
    best=999;bestinfo=None;bestextra=None
    maps=(c_uint64*(3*245))()
    for it in range(seeds):
        rng.shuffle(rest)
        order,features=right_kernel(list(q.values()),rest,rng.getrandbits(30),25000,32+it%3)
        H=[h for _,_,x,y,_ in order for h in (x,y)]
        for p in testps:
            thresh=best-initial-1
            if thresh<features['quotient']:break
            if best<999 and p>4:continue
            if best<999 and p==4 and best<=initial+features['quotient']+1 and it>0:break
            stats={}
            for trial in range(3 if p>4 else 900):
                B=span(FREE);A=[]
                if k in (1,5):
                    A.append(SHEAR)
                    assert not (SHEAR&phi).bit_count()%2
                    assert add(B,SHEAR,1) is None
                while len(A)<p:
                    v=mul(rng.getrandbits(len(quad)),quad)
                    if not (v&phi).bit_count()%2 and all(not (v&int(h,16)).bit_count()%2 for h in meta.get('checks',[])) and add(B,v,1) is None:A.append(v)
                tower=c_int(0)
                c=fn(array(list(q.values())),len(q),array(H+A),len(H)+p,array(A),p,maps,thresh,byref(tower))
                stats[(c,tower.value)]=stats.get((c,tower.value),0)+1
                if tower.value!=77 or c>thresh:continue
                best=initial+c;thresh=c-1
                traj=[vector(maps,i) for i in range(c)]
                fake=A+([0] if p%2 else [])
                stub=[(170,204,x,y,0) for x,y in zip(fake[::2],fake[1::2])]
                bestinfo=(free+order+stub,A,traj,p)
                bestextra=dict(initial=initial,additional=c,stats=features,iteration=it,trial=trial,protected=p,goal=g,seed=startseed,prefix=Path(path).name)
                print('new',k,best,bestextra,flush=True)
                if c<=features['quotient']+1:break
            print('tail',k,it,p,stats,flush=True)
        if best<=initial+features['quotient']:break
    if bestinfo:
        terms,A,traj,p=bestinfo
        dest=root/f'angle_k_{k}.plan'
        winner=dict(prefix=Path(path).name,terms=terms,choices=A,trajectory=traj,protect=p,stats=bestextra)
        (root/f'search{k}.json').write_text(json.dumps(winner)+'\n')
        cost,rep=compile38(k,terms,raw,root/f'temp{k}.plan',Random(3119*k+172),g,0,p,77,pp,A,iter(traj))
        assert cost and rep['high']==best
        rep.update(extra=bestextra)
        if not dest.exists() or sum(l.startswith('s ') for l in dest.read_text().splitlines())>cost:
            dest.write_bytes((root/f'temp{k}.plan').read_bytes())
            (root/f'report{k}.json').write_text(json.dumps(rep,indent=2)+'\n')
            (root/f'winner{k}.json').write_text(json.dumps(winner)+'\n')
            print('saved',k,cost,best,flush=True)

if __name__=='__main__':
    from ctypes import byref
    for s in sys.argv[3:]:finish(s,sys.argv[1],int(sys.argv[2]))


