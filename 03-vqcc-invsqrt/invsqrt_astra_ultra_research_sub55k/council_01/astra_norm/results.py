# SPDX-License-Identifier: Apache-2.0
"""Validate and join the search, local proof, complete build and native receipts."""
from limited import *
import re
def load(file):
    return json.loads(Path(file).read_text(encoding='utf8'))
def log(file):
    return Path(file).read_text().strip().splitlines()
def search(n):
    k={6:7,10:13,11:14}[n]
    lines=log(f'perm{n}.log')
    num,p=map(int,re.match(r'tested (\d+) peak (\d+)',lines[0]).groups())
    anchors=sum(int(s.split()[2]) for s in lines[1:] if int(s.split()[0])==k)
    assert min(int(s.split()[0])for s in lines[1:])==k
    final=log(f'forest{n}.log')[-1]
    rows,peak0,states,blocked=map(int,re.match(r'rows (\d+) seconds \S+ peak (\d+) dp (\d+) pruned (\d+)',final).groups())
    good=list(map(int,final.split(' passes ')[1].split()))
    assert not Path(f'hits{n}.txt').stat().st_size if n!=6 else good[-1]==716
    assert (anchors,rows,good[:3])=={6:(15,160,[5096,858,716]),10:(168,116802,[15213823,224,0]),11:(42,23753,[2539368,0,0])}[n]
    return dict(lane=n,switches=k,permutations=num,median_permutations=anchors,
                forest_triples=rows,dp_states=states,dead_prefixes=blocked,individual_paths=good[0],
                order_counts_after_shift={str(k):x for k,x in enumerate(good[1:min(n,10)-2],3)},
                complete=good[-1],data_sha256=digest(f'forest{n}.dat'),peak_rss_bytes=max(peak0,p))
def near(line):
    n=int(line.split('trials ')[1].split()[0])
    tests=list(map(int,line.split(' thresholds ')[1].split(' wins')[0].split()))
    peak0=int(line.split(' peak ')[1].split()[0])
    assert len(tests)==11 and tests[-1]==0
    return dict(placements=n,single_token_pass=tests[0],unordered_pair_pass=tests[1],
                simultaneous_pass_through_k=tests[2:],peak_rss_bytes=peak0)
def circuit(tag):
    doc=load(tag+'.json')
    patch='support.patch' if tag=='release' else tag+'.patch'
    assert doc['patch_sha256']==digest(patch)
    if tag!='release':
        assert doc['build_log_sha256']==digest(tag+'.log')
        native=load(tag+'.native.json')
        assert native['circuit_sha256']==doc['kmb_sha256'] and native['verified_shots']==N and not native['failed_shots']
        assert native['run']['salt']=='' and native['run']['threads']==1
        doc['native']=native
        doc['native_rss_bytes']=1024*int(next(s for s in log(tag+'.time.log') if 'Maximum resident' in s).split()[-1])
        doc.pop('network',None)
    assert doc['norm']['pass_rows']==N and doc['stage']['forward']==52
    return doc
if __name__=='__main__':
    frozen()
    searches=[search(j) for j in (6,10,11)]
    trials=[near(s)for s in log('repair.log')+log('sweep.log')]
    assert sum(t['placements'] for t in trials)==1608013440
    circuits={t:circuit(t)for t in ('release','core28','joint')}
    assert circuits['release']['kmb_sha256']==digest(KEY/'output/invsqrt.kmb')
    assert all(circuits[t]['removed']==-2.25 for t in ('core28','joint'))
    paths=sorted(p for p in HERE.iterdir() if p.suffix in ('.cpp','.py','.sh','.log','.patch','.json') and p.name!='RESULTS.json')
    receipts={p.name:digest(p) for p in paths}
    peak_search=max(d['peak_rss_bytes'] for d in searches+trials)
    peak_expt=max(peak_search,*(d.get('native_rss_bytes',0) for d in circuits.values()),
                  *(load(p).get('peak_rss_bytes',0) for p in paths if p.suffix=='.json'))
    assert peak_expt<500000000
    save('RESULTS.json',dict(round=1,goal='F-INV-11',verdict='keep frozen key12',products_saved=0,
        separate_lane_cswap_lower_bound=dict(forward=29,inverse=30,scope='fixed supported shifts, arbitrary class masks, no inter-lane transforms'),
        open_question='15 or 16 switches at L11. Joint lead substitution with P1 and key12 measurement records.',
        exact_search=searches,positive=load('positive.json'),trials16=trials,bank=load('bank.json'),
        near_misses=load('witness.json')['near_misses'],lead_rank=load('rank.json'),circuits=circuits,
        peak_observed_experiment_rss_bytes=peak_expt,threads=1,official_runs=0,uploads=0,artifact_sha256=receipts))

