# SPDX-License-Identifier: Apache-2.0
from helpers import *
import csv, collections
def compile38():
    sources={'legacy':old/'chair/bounded.cpp','plane':chair/'plane.cpp','pipeline':chair/'pipeline.cpp','bench':chair/'bench.cpp'}
    for t in ('fast','bound','choose','deep'):sources[t]=root/t/(t+'.cpp')
    out=tmp/'bench.exe'
    deps=[*sources.values(),*com.glob('*.hpp'),*chair.glob('*.hpp'),chair/'extension.inc']
    hashes={str(p.relative_to(root))if p.is_relative_to(root)else 'R37/'+p.name:sha(p) for p in deps}
    for t,file in sources.items():
        if not (tmp/(t+'.o')).exists() or (tmp/(t+'.o')).stat().st_mtime<max(p.stat().st_mtime for p in (file,*com.glob('*.hpp'),*chair.glob('*.hpp'),chair/'extension.inc')):
            compile_obj(file,t)
    run(*flags,*[tmp/(t+'.o')for t in sources],'-o',out)
    assert all(sha(p)==hashes[str(p.relative_to(root))if p.is_relative_to(root)else 'R37/'+p.name] for p in deps)
    save(res/'bench_build.json',{'files':hashes,'exe':sha(out)})
def summary(name):
    total=collections.Counter();stats=collections.Counter();lane=collections.Counter();time=collections.Counter()
    oldname='baseline_'+name.split('_')[-1]+'.tsv';comp=(res/oldname).exists()
    oldrows=csv.DictReader((res/oldname).open(),delimiter=' ') if comp else None
    with (res/(name+'.tsv')).open()as f:
        for x in csv.DictReader(f,delimiter=' '):
            s=int(x['result']);o=next(oldrows) if comp else None
            if o:assert all(o[t]==x[t]for t in ('i','pid','rep','k'))
            a='win' if s>=0 else 'no' if s==-2 else 'unk'
            b='wide'if int(x['ab'])>13 else 'near'
            stats[b,a]+=1;lane[int(x['lane']),a]+=1
            time[int(x['lane'])]+=int(x['elapsed_ns'])
            if o and name.startswith('same') and b=='wide' and s>=0:total['wide_new_windows']+=int(int(o['result'])<0)
            if o and name.startswith('old'):
                assert int(o['result'])==s,(x,o)
            if o and name.startswith('same'):
                assert x['d']==o['dmax'] and x['ab']==o['ab']
                if s==-2 and int(o['result'])>=0 or s>=0 and int(o['result'])==-2:raise ValueError((x,o))
                if s<0 and int(o['result'])>=0:total['missed']+=1
                if s>=0 and int(o['result'])<0:total['new']+=1
                if s>=0 and int(o['result'])>=0:total['overlap']+=1
    print(name,stats,total,lane,{k:round(v/1e6,1)for k,v in time.items()},flush=True)
if __name__=='__main__':
    if 'compile'in sys.argv:compile38()
    for arg in sys.argv[1:]:
        if arg=='compile':continue
        name,sel,policy,key=arg.split(':')
        dest=name+'_'+key
        path=com/('newparents.txt' if int(key)>=38600 else 'parents.txt')
        cost=run(tmp/'bench.exe',sel,policy,key,dest,path,timeout=240)
        print(cost)
        summary(dest)
