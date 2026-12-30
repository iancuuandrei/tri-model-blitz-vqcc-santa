# SPDX-License-Identifier: Apache-2.0
"""Retrospective checks. No A-derived feature is used to choose a window."""
from independent import *
from extras import verify
def main():
    raw=keyed(S/'B0.csv');b=keyed(IN['B']);p=keyed(DATA);family=json.loads(F.read_text())
    assert set(raw)==set(b)==set(p)==set(family)
    changes=[];cnt=defaultdict(Counter)
    for i in sorted(raw):
        g=graph(p[i],raw[i]['program']);after=json.loads(b[i]['program'])
        gain=len(g[0])-len(after);assert gain>=0
        row=dict(id=i,family=family[i],gain=gain)
        for tag in ('raw','pinned'):
            z,m=zones(g,tag=='pinned');f=metrics(g,z,m)
            deep=[j for j,t in z.items() if t[2]>=6 and t[6]>=3]
            assert len(deep)==f['deep']
            row[tag]=deep
            if family[i] in ('mixed','independent'):
                cnt[tag+'_'+('with' if deep else 'without')].update(dict(rows=1,improved=int(gain>0),savings=gain,ops=len(g[0])))
        if gain:
            now=graph(p[i],b[i]['program'])
            row['removed_values']=len(set(g[4])-set(now[4]))
            changed=[i for i,v in enumerate(g[4]) if v not in set(now[4])]
            for tag in ('raw','pinned'):
                part=zones(g,tag=='pinned')[1]
                row[tag+'_direct_overlap']=len({j for k in row[tag]for j in part[k]}&set(changed))
            changes.append(row)
    data=dict(input_pre_B73=sha(S/'B0.csv'),verified=verify(S/'B0.csv'),changes=changes,cohort=cnt,peak=check_rss())
    print(dict(cnt))
    for r in changes:print(r['id'],r['family'],len(r['raw']),len(r['pinned']),r['raw_direct_overlap'],r['pinned_direct_overlap'])
    (ROOT/'retrospective.json').write_text(json.dumps(data,indent=2)+'\n')
if __name__=='__main__':main()
