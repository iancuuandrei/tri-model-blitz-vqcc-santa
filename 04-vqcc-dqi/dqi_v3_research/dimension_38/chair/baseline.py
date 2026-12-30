# SPDX-License-Identifier: Apache-2.0
from helpers import *
from collections import Counter
import csv
assert sha(com/'parents.txt')=='ee4e27486bf4c8bfe3898fc6a1f31ba1b9bfeb28f01d1369f489b819b70cd984'
assert sha(old/'chair/bounded.cpp')=='619835faa16f1c7c932f834e7e3ed17ed8c529e51551602826e928eed589dbf0'
legacy=compile_obj(old/'chair/bounded.cpp','legacy')
exe=tmp/'baseline.exe'
run(*flags,chair/'baseline.cpp',legacy,'-o',exe)
for key in [38100,38101]:
    path=res/f'baseline_{key}.tsv'
    t=run(exe,key,path)
    rows=list(csv.DictReader(path.open(),delimiter=' '))
    print(key,len(rows),sha(path),t)
    for name in ['*','wr12','mul12','mul24','lift']:
        subset=[r for r in rows if name=='*' or r['target']==name]
        skip=[r for r in subset if r['first']=='-3']
        print(name,len(subset),'skip',len(skip),'delta',sorted(Counter(int(r['k'])-int(r['dmax']) for r in skip).items()),'legacy',Counter('yes'if int(r['result'])>=0 else r['result']for r in subset),'stats',sum(int(r['skips'])for r in subset),sum(int(r['attempts'])for r in subset),flush=True)
