# SPDX-License-Identifier: Apache-2.0
from helpers import *
import collections as co,csv
def check(name):
    src=[(r[0],int(r[1]),int(r[3])) for r in (s.split()for s in (com/'parents.txt').read_text().splitlines())]
    rank={'wr12':62,'mul12':42,'mul24':99,'lift':166}
    stats=co.defaultdict(co.Counter);h=co.defaultdict(co.Counter)
    flags=co.Counter()
    for line in csv.DictReader((res/(name+'.tsv')).open(),delimiter=' '):
        q={k:int(v)for k,v in line.items()}; t,step,b=src[q['pid']];gap=b-rank[t]
        tag='seed' if not step else 'pool'
        s=stats[t]
        k=q['k']
        if q['result']>=0:
            s['win']+=1;s['to_base']+=gap+q['result']==k;s['new_record']+=gap+q['result']<k
            s['seed']+=not step;s['wide']+=q['ab']>13
        elif q['result']==-2:s['proof']+=1
        else:
            s['unk']+=1;s['unk_at_base']+=gap==0
            h[t][(q['h'],k-q['peeled'])]+=1
        if gap==0:s['at_base']+=1
        if gap>0:s['raised']+=1
    print(name)
    for t,s in stats.items():print(t,s,h[t].most_common(10))
for arg in sys.argv[1:]:check(arg)
