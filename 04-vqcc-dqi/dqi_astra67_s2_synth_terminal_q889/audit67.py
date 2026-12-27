# SPDX-License-Identifier: Apache-2.0
"""Fold the streamed builder trace into per-slot and per-line inventories."""
import csv,json
from pathlib import Path
from collections import Counter,defaultdict
W=Path(__file__).resolve().parent
def table(path,fields,rows):
    with path.open('w',newline='')as f:
        csv.writer(f).writerows([fields,*rows])
def compare(folder):
    st=defaultdict(Counter)
    q=defaultdict(set)
    guard=Counter()
    nps=Counter()
    for x in csv.DictReader((folder/'paths.csv').open()):
        stage=x['stage']
        path=x['call_path']
        site=path.split(' > ')[0]
        if stage=='synthesis_return' and 'npclose.py' in path:
            site=next(y for y in path.split(' > ') if y.endswith('/_body'))
            nps[int(x['slot'])]+=int(x['raw_T'])
        qq=int(x['live_q'])
        st[stage][site]+=int(x['raw_T'])
        q[(stage,site)].add(qq)
        if int(x['condition_depth']):guard[(stage,site)]+=int(x['raw_T'])
    assert nps==Counter({i:338 for i in range(33)})
    order=json.loads((W/'src/stack/placement.json').read_text())['order']
    rows=[]
    for s in st:
        for loc in st[s]:
            rows.append([s,loc,st[s][loc],guard[s,loc],' '.join(map(str,sorted(q[s,loc])))])
    table(folder/'lines.csv',['stage','source','raw_T','guarded_subset','live_Q_at_charged_gates'],rows)
    segments=list(csv.DictReader((folder/'segments.csv').open()))
    rows=[]
    for i in range(33):
        r=34-i
        pair=[x for x in segments if int(x['slot'])==i and int(x['raw_T'])!=0]
        a,b=pair
        assert (a['stage'],b['stage'])==('synthesis','synthesis_return')
        for x in pair:assert (int(x['q_in']),int(x['q_peak']),int(x['q_out']))==(865,889,865)
        assert int(a['raw_T'])==42*(r+2) and int(b['raw_T'])==42*r+338
        rows.append([i,order[(i+1)//2],r,42*r,84,42*r+84,338,42*r+338,254,253.9375,24,0,0])
    table(folder/'slots.csv',['slot','node','r','body_each_T','forward_extra','forward_T','npclose','return_T',
                              'premium_static','premium_expected','spare_at_entry','spare_at_forward_peak',
                              'spare_at_return_peak'],rows)
    out={s:dict(total=sum(v.values()),conditional=sum(guard[s,u]for u in v))for s,v in st.items()}
    for s,v in out.items():assert v['total']==sum(int(x['raw_T'])for x in segments if x['stage']==s)
    print(folder.name,out)
    return out
if __name__=='__main__':
    a,b=map(compare,[W/'control',W/'final67'])
    assert a['synthesis']==b['synthesis'] and a['synthesis_return']==b['synthesis_return']
    assert (a['terminal']['total'],a['terminal_return']['total'])==(6389,7453)
    assert (b['terminal']['total'],b['terminal_return']['total'])==(6377,7268)
