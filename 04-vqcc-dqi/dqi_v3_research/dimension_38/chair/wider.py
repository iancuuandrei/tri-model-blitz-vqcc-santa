# SPDX-License-Identifier: Apache-2.0
"""Isolated widened copy for mul12 only. Never change the delegated sources."""
from helpers import *
if psutil.cpu_count()>6:psutil.Process().cpu_affinity([6])
from witnesses import *
from qualify import verify_deps
import itertools,math
verify_deps()
objs=[];costs=[]
for name in ['bound','deep']:
    src=(root/name/(name+'.cpp')).read_text()
    assert src.count('constexpr int K = 14;')==1
    s=src.replace('constexpr int K = 14;','constexpr int K = 18;').replace(name+'38(',name+'18(')
    if name=='bound':
        s=s.replace('constexpr int N = 1 << (K - 1);  // a full mode exits before enumerating slices','constexpr int N = 1 << 12;  // 12-bit factors only')
        s=s.replace('if (!x) return Proof::none;', 'if (!x || x>=4096) return Proof::none;')
        assert 'x>=4096' in s
    else:
        s=s.replace('Small = uint16_t','Small = uint32_t').replace('d <= k-4 <= 10','d <= 12 for mul12').replace('a << 10','a << 12').replace('p >> 10','p >> 12').replace('p & 1023','p & 4095').replace('diff[10][10]','diff[12][12]')
        s=s.replace('    Axis axis[3];','    for(int i=0;i<k;++i)for(auto x:input[i].m)if(!x||x>=4096)return UNKNOWN;\n    Axis axis[3];')
        assert 'x>=4096' in s and 'diff[12][12]' in s
    srcpath=tmp/(name+'18.cpp');srcpath.write_text(s,encoding='utf-8',newline='\n')
    objs.append(compile_obj(srcpath,name+'18'))
exe=tmp/'wider.exe'
costs.append(run(*flags,*objs,tmp/'legacy.o',chair/'wider.cpp','-o',exe,timeout=420))
bank=[a for t,a in read('38100') if t=='mul12'][:12]
for l in (com/'admitted.txt').read_text().splitlines():
    t,step,f,n,*vals=l.split()
    if t=='mul12':bank.append(terms(vals))
assert len(bank)==len({digest('mul12',a)for a in bank})==68
for a in bank:assert len(a)==42 and values('mul12',a)==refbits['mul12']
file=com/'widebank.txt'
file.write_text(''.join(f'mul12 {int(i>=12)} {i} 42 '+' '.join(str(v)for triple in a for v in triple)+'\n' for i,a in enumerate(bank)),encoding='utf-8',newline='\n')
dest=res/'wider.tsv'
assert not dest.exists()
s=run(exe,file,dest,timeout=900,capture=True)
print(s,flush=True)
lines=dest.read_text().splitlines()[1:]
assert len(lines)==68*24
stats=collections.Counter();union=collections.defaultdict(set);cover=collections.defaultdict(set);groups=collections.defaultdict(collections.Counter)
for l in lines:
    pid,k,rep,mask,n,*data=map(int,l.split())
    assert mask.bit_count()==k and mask<1<<42
    st='proved'if n==-2 else 'unknown'if n==-1 else 'win'
    stats[st]+=1;groups[str(k)][st]+=1;groups['cluster'if rep<3 else 'uniform'][st]+=1
    cols=[i for i in range(42)if mask>>i&1]
    if n>=0:
        body=[a for i,a in enumerate(bank[pid])if i not in cols]+terms(data)
        assert len(body)<42 and values('mul12',body)==refbits['mul12']
        gates('mul12',body,refbits['mul12'])
    if st=='proved':
        cover[pid].add(mask)
        for omit in itertools.combinations(cols,k-14):
            union[pid].add(mask^sum(1<<j for j in omit))
n_sub=sum(len(x)for x in union.values())
doc=dict(VERIFIED=dict(header=s,counts=stats,groups=groups,distinct_supersets=sum(map(len,cover.values())),subsets_14=n_sub,index_universe_14=len(bank)*math.comb(42,14),
    parents=len(bank),observed_at_least_once=len(union),bank=sha(file),tsv=sha(dest),generated={p:sha(tmp/(p+'18.cpp'))for p in ('bound','deep')},costs=costs),
    scope='Each count of subsets is deduplicated by parent ID and index mask. Subsets are implications of supersets. Not an exhaustive enumeration of all index sets.')
print(doc)
save(res/'wider.json',doc)
