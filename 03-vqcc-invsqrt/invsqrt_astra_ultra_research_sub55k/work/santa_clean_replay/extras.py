# SPDX-License-Identifier: Apache-2.0
"""Replay source claims and test the proposed physical rewrite without modifying any input."""
from independent import *
import subprocess,os
def verify(f):
    r=subprocess.run([str(P/'target/release/elf-calc.exe'),'verify','--input',str(DATA),'--submission',str(f)],
                     cwd=ROOT,env={**os.environ,'RAYON_NUM_THREADS':'1'},capture_output=True,encoding='utf-8')
    assert r.returncode==0,r.stderr
    return r.stdout
def compact(v):return json.dumps(v,separators=(',',':'))
def sample0744(puz,B):
    uid='scored_0744';program=json.loads(B[uid]['program'])
    original=graph(puz[uid],compact(program))
    changes={143:['*',23,25,23],144:['*',23,37,23],146:['*',7,1,37]}
    pre={k:program[k] for k in changes}
    for k,item in changes.items():program[k]=item
    blob=compact(program);g=graph(puz[uid],blob)
    assert g[3]==original[3] and g[4][150]==original[4][150]
    r=zones(g)[0][150];o=zones(original)[0][150]
    assert (o[-1],r[-1])==(4,3) and o[2]==r[2]==6
    tmp=ROOT/'audit_schedule_temp.csv'
    with open(tmp,'x',encoding='utf-8',newline='')as f:
        out=csv.writer(f,lineterminator='\n');out.writerow(['id','program'])
        for i,v in B.items():out.writerow([i,blob if i==uid else v['program']])
    try:log=verify(tmp);s=sha(tmp)
    finally:tmp.unlink()
    assert 'score=134048' in log
    return dict(id=uid,before=pre,after=changes,raw_cone_before=o,raw_cone_after=r,len_after=len(program),len_before=len(original[0]),
        first_hits_unchanged=True,hash=s,official_local=log)
def tiers(puz,body):
    op,pa,uses,ts,v,L,h=graph(puz,body)
    start=json.loads(puz['starting_values'])
    def size(z):return 0 if z**3<L else 1 if z**3<L*L else 2
    count=Counter()
    for i,(a,b) in enumerate(pa):
        if op[i]!='*' or size(v[i])!=2:continue
        l,r=sorted(size(v[z] if z>=0 else start[-1-z]) for z in (a,b))
        count['SMH'[l]+'SMH'[r]]+=1
    return dict(count)
def ledger():
    data={}
    for name in ('B3','B17'):
        with (S/(name+'.csv.tsv')).open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f,delimiter='\t'))
        assert len(rows)==len(set(y['id']for y in rows))==1000
        data[name]={k:sum(int(a[k]) for a in rows) for k in ('initial','final','gain','groups','trees')}
        data[name]['wins']={r['id']:int(r['gain']) for r in rows if int(r['gain'])}
    return data
def additional_states(puz,old):
    agg={}
    for tag in ('A','B'):
        z=S.parent/'santa_evo_milp_engine'/IN[tag].name
        d=keyed(z);assert set(d)==set(puz)
        diff={i:len(json.loads(d[i]['program']))-len(json.loads(old[tag][i]['program'])) for i in d if json.loads(d[i]['program'])!=json.loads(old[tag][i]['program'])}
        agg[tag]=dict(sha256=sha(z),different_programs=len(diff),differences=diff,verified=verify(z))
    return agg
def cohort(puz,programs):
    src=S.parent/'santa_astra_ultra_research_118k'/'neon/exp_cohort.jsonl'
    entries=[json.loads(line)for line in src.read_text().splitlines() if line.strip()]
    summary={}
    for tag in ('C2_per_target_mitm','J3_jimps_hybrid'):
        rows=[z for z in entries if z['method']==tag]
        ids=sorted(r['id']for r in rows)
        assert len(ids)==len(set(ids))==12
        for z in rows:assert len(graph(puz[z['id']],compact(z['prog']))[0])==z['len']
        summary[tag]=dict(total=sum(z['len']for z in rows),secs_in_archive=sum(z['cpu_sec']for z in rows),ids=ids,seed=sorted(set(z['seed']for z in rows)),replayed=len(rows))
    assert summary['C2_per_target_mitm']['ids']==summary['J3_jimps_hybrid']['ids']
    for k,vals in programs.items():summary[k]=sum(len(json.loads(vals[i]['program']))for i in ids)
    return summary
def pilot_detail(puz,B):
    # Keep every original ID, role and split. Replace obsolete root indices
    # only in additional columns. This file is computed using B alone.
    rows=[];distribution=Counter();seen=set()
    for r in get(LAB/'pilot_B.csv'):
        uid=r['id'];g=graph(puz[uid],B[uid]['program'])
        z,grp=zones(g,True)
        priority=sorted([(t[2],i) for i,t in z.items() if t[2]>=6 and t[6]>=3],reverse=True)
        old={int(x)for x in r['candidate_root_pc'].split()};new={i for _,i in priority}
        assert uid not in seen;seen.add(uid)
        rows.append(dict(**r,pinned_ops=sum(n for n,i in priority),pinned_count=len(priority),pinned_roots=' '.join(str(i)for _,i in priority),
           newly_exposed_roots=' '.join(map(str,sorted(new-old))),lost_roots=' '.join(map(str,sorted(old-new))),still_has_signal=int(bool(new))))
        distribution.update(dict(old=len(old),new=len(new),stay=len(new&old),gained=len(new-old),lost=len(old-new)))
    write_csv('pilot_pinned_B.csv',rows)
    return dict(distribution)
def main():
    puz=keyed(DATA);d={k:keyed(f)for k,f in IN.items()}
    prior=keyed(S/'priority_independent.csv');family=json.loads(F.read_text())
    pid={i for i,f in family.items()if f=='independent'}
    z=dict(source_claims=ledger(),cohort=cohort(puz,d),real0744=sample0744(puz,d['B']),alternative_archive=additional_states(puz,d),
       pilot_overlay=pilot_detail(puz,d['B']),priors=dict(ids=len(prior),missing=sorted(pid-prior.keys()),extra=sorted(prior.keys()-pid)),
       scored0098={tr:tiers(puz['scored_0098'],v['scored_0098']['program'])for tr,v in d.items()},peak=check_rss())
    (ROOT/'source_checks.json').write_text(json.dumps(z,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print(z['source_claims'],z['priors'],z['pilot_overlay'],z['scored0098'])
    print(z['cohort']);print({t:v['different_programs']for t,v in z['alternative_archive'].items()})
    print(z['real0744']['official_local'])
if __name__=='__main__':main()
