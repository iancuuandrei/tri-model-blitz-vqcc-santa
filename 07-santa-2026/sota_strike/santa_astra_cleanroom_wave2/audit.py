"""Reference-only process. Outputs IDs, lengths, SHA-256 digests and aggregate matches only."""
from prepare import *
import sys
repo=b.parent/'00-alphaevolve-arena/research/sota_repos'
sources={'zikuanqi':(repo/'zikuanqi-santa/submission.csv','134d6ed94898cc8fd5ca9b981e6e05d1310aab9ab5b0eeacfb49c2d12d605a18'),
         'yeshenyue':(repo/'yeshenyue-santa/data/best_verified.csv','4aff10af9abe1d5c46ca966996ae4d697d29c1fa1d8b62c2eb039fa5b9b18bfe')}
def summary(f):
    metadata={}
    for r in rows(f):
        i=r['id']
        p=json.loads(r['program'])
        if type(p)!=list or i not in cases or i in metadata:raise ValueError('malformed submission')
        metadata[i]=(len(p),digest(p))
    if len(metadata)!=1000:raise ValueError('incomplete')
    return metadata
def refs():
    out={}
    for name,(f,h) in sources.items():
        assert sha(f)==h
        q=summary(f)
        if name=='zikuanqi':assert all(target[i]==q[i][0] for i in rank)
        out[name]=(q,{t[1] for t in q.values()})
    return out
def compare(f,ref,label=None):
    before=sha(f)
    q=summary(f)
    assert sha(f)==before
    audit=dict(file=str(f),sha256=before,rows=len(q),operations=sum(x[0] for x in q.values()),canonical='json.loads then compact UTF-8 JSON, no id, original order of operations, operands and register numbers',references={})
    for name,(refrows,digests) in ref.items():
        audit['references'][name]=dict(reference_file_sha256=sources[name][1],reference_rows=len(refrows),
             same_id=sum(h==refrows[i][1] for i,(n,h) in q.items()),any_id=sum(h in digests for n,h in q.values()))
    audit['zero_overlap']=all(r['any_id']==0 for r in audit['references'].values())
    if label:
        Path(label+'_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
        table(label+'_sha256.csv','id length program_sha256',[(i,*q[i]) for i in sorted(q)])
    return audit
def siblings(ref):
    folder_names=['cleanroom_grandmaster','new_lineage_hub','forensic_pt_lll','egraph_steiner']
    prev=Path('siblings.json')
    cache={s.get('sha256'):s for a in json.loads(prev.read_text()).values() for s in a if s.get('sha256')} if prev.exists() else {}
    results={}
    for folder in folder_names:
        d=w.parent/('santa_neon_'+folder)
        ll=results[d.name]=[]
        for f in sorted(d.rglob('*.csv')):
            if d not in f.resolve().parents:continue
            with f.open('rb') as z:
                if 'program' not in z.readline(1000).decode('utf-8-sig',errors='ignore').lower():continue
            try:
                h=sha(f)
                if h in cache and cache[h]['file']==str(f):
                    ll.append(cache[h])
                    continue
                a=compare(f,ref)
                if a['zero_overlap']:
                    a['verified']=verify(f,a['operations'],'sibling_'+a['sha256'][:16]+'.log').splitlines()[0]
                    q=summary(f)
                    wins=[i for i in rank if q[i][0]<len(seed[i])]
                    a.update(strict_wins=len(wins),potential_savings=sum(len(seed[i])-q[i][0] for i in wins),newer=f.stat().st_mtime>seedfile.stat().st_mtime)
                print(d.name,f.name,a['operations'],[r['any_id'] for r in a['references'].values()],a.get('strict_wins'),a.get('potential_savings'),a.get('newer'),flush=True)
                ll.append(a)
            except Exception as e:
                ll.append({'file':str(f),'failed':type(e).__name__})
        if not ll:print(d.name,'no full CSV')
    summary_text=json.dumps(results,indent=2)+'\n'
    if prev.exists() and prev.read_text()!=summary_text:
        Path('siblings_'+sha(prev)[:16]+'.json').write_text(prev.read_text())
    prev.write_text(summary_text)
if __name__=='__main__':
    ref=refs()
    if sys.argv[1]=='prepare':
        a=compare(seedfile,ref,'seed')
        print('seed',a['operations'],a['zero_overlap'])
        assert a['zero_overlap']
        Path('excluded_hashes.txt').write_text('\n'.join(sorted(set.union(*(h for _,h in ref.values()))))+'\n')
        siblings(ref)
    elif sys.argv[1]=='siblings':siblings(ref)
    elif sys.argv[1]=='final':
        assert set(Path('excluded_hashes.txt').read_text().split())==set.union(*(h for _,h in ref.values()))
        a=compare(w/'submission_cleanroom_wave2.csv',ref,'final')
        print(json.dumps(a,indent=2))
        assert a['zero_overlap']
    else:raise ValueError()
