"""Recompute the aggregate register and search measurements from local logs."""
from portfolio import *
import re
def parse_campaign(name):
    lines=(here/name).read_text().splitlines()
    out=[]
    for line in lines:
        if not line.startswith('scored_'):continue
        w=line.split()
        assert len(w)==27, (len(w),w)
        coarse,cold=map(int,w[14].split('/'))
        lo,middle,high=map(int,w[16].split('/'))
        out.append(dict(id=w[0],baseline=int(w[1]),best=int(w[2]),raw=int(w[4]),probes=int(w[8]),proposals=int(w[10]),accept=int(w[12]),
                        pair_proposals=coarse,pair_accepted=cold,at_most_48=lo,at_49=middle,at_50=high,cooled=int(w[18]),cpu_seconds=float(w[-1])))
    return out
def compute():
    P,B=read()
    A={r['id']:json.loads(r['program']) for r in rows(dest)}
    assert len(A)==1000 and P.keys()==A.keys()
    q={k:replay(P[k],B[k]) for k in P};t={k:replay(P[k],A[k]) for k in P}
    prof=list(rows(here/'profile.csv'))
    target=[r['id'] for r in prof[:250]]
    c={}
    for name in ('first.log','final.log','refined.log','released.log','control.log'):
        if not (here/name).exists():continue
        a=parse_campaign(name)
        if name in ('released.log','control.log'):assert [r['id'] for r in a]==[r['id'] for r in rows(here/'release_inputs.csv')]
        elif name!='refined.log':assert [r['id'] for r in a]==target
        else:assert len(a)==177
        assert all(r['accept']==r['at_most_48']+r['at_49']+r['at_50'] for r in a)
        c[name]={'puzzles':len(a),**{k:sum(r[k] for r in a) for k in list(a[0])[4:]}}
    def pressure(data,ids):
        return dict(n=len(ids),ops=sum(data[k]['ops'] for k in ids),peak=max(data[k]['peak_write'] for k in ids),
                    programs_at_48=sum(data[k]['peak_write']==48 for k in ids),
                    live_programs_at_48=sum(data[k]['peak_live']==48 for k in ids),
                    steps_at_48=sum(data[k]['steps48'] for k in ids),
                    writes_at_48=sum(data[k]['writes48'] for k in ids))
    stats={}
    for label,ids in [('all',list(P)),('top250',target),('at_least_200',[k for k in P if q[k]['ops']>=200])]:
        stats[label]={'before':pressure(q,ids),'after':pressure(t,ids)}
    counts={}
    for f in ['priority.log','broad.log','joins.log','forks.log']:
        if not (here/f).exists():continue
        s=(here/f).read_text()
        counts[f]={'rows':len(re.findall(r'^scored_\d+ \d+ \d+ (?:bank|cuts)',s,re.M)),
                   'shorter_unpacked':sum(map(int,re.findall(r'rawhits (\d+)',s)))}
    selected=list(rows(here/'allocation_audit.csv'))
    assert all(t[k]['ops']<=q[k]['ops'] for k in P)
    assert all(r['id'] in P and int(r['new'])==t[r['id']]['ops'] and int(r['wall_after'])==t[r['id']]['writes48'] for r in selected)
    wins=[r for r in selected if int(r['new'])<int(r['old'])]
    schedule=[r for r in selected if r['source'].endswith('.schedule')]
    verified=(here/'verification.txt').read_text()
    assert f'score={sum(len(a) for a in A.values())} ' in verified and 'submission_sha256='+sha(dest) in verified
    rep=dict(shortened=len(wins),from_local_alternative=sum('yeshenyue' in r['source'] for r in wins),
             equal_size_reschedules=len(schedule),equal_peak_reduced=sum(int(r['peak_after'])<int(r['peak_before']) for r in schedule),
             baseline_sha256=sha(bfile),submission_sha256=sha(dest),puzzles_sha256=sha(pfile),pressure=stats,campaigns=c,paired_searches=counts)
    if (here/'union_report.csv').exists():
        u=list(rows(here/'union_report.csv'))
        rep['union']={'n':len(u),'exhausted':sum(int(r['complete']) for r in u),'better':sum(int(r['raw_best'])<int(r['best_input']) for r in u)}
    print(json.dumps(rep,indent=2))
    (here/'summary.json').write_text(json.dumps(rep,indent=2)+'\n',encoding='utf8')
if __name__=='__main__':compute()