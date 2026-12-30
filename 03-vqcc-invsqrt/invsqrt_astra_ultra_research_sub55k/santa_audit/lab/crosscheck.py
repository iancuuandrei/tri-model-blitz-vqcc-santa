"""Offline diagnostic only. Reads the two-track summary from the research directory.
Never use the summary for candidate generation or clean-room pilot selection.
"""
import csv,sys
from collections import Counter
from paired import read_cones

def run(cones,source):
    with open(source,encoding='utf-8-sig',newline='') as f:
        data={r['id']:r for r in csv.DictReader(f) if r['family'] in ('independent','mixed')}
    ops=Counter()
    deep=set()
    for r in read_cones(cones):
        n=int(r['size'])
        ops[r['id']]+=n
        if n>=6 and int(r['mul_depth'])>=3: deep.add(r['id'])
    if set(ops)!=set(data) or any(ops[i]!=int(data[i]['B_L']) for i in data):
        raise ValueError('B length mismatch')
    for name,ids in [('all',set(data)),('depth3',deep),('other',set(data)-deep)]:
        print(name,len(ids),'rows with higher private count in B',
              sum(int(data[i]['B_private'])>int(data[i]['A_private']) for i in ids))
        for key in ('L','m','mul','private','one_target','one_shared','upperhalf2','high2','readers','R','shared'):
            a,b=(sum(int(data[i][p+'_'+key]) for i in ids) for p in 'AB')
            print(key,a,b,b-a)
if __name__=='__main__': run(*sys.argv[1:])
