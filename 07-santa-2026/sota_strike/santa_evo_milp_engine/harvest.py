# SPDX-License-Identifier: Apache-2.0
"""Checkpointed, verifier-gated seed import. Public references are audit-only."""
import sqlite3, zlib
from collections import Counter
from common import *

def approval():
    a={PIN['B']:'designated Astra73 B final, RESULTS.md and reproduce.py',
       'fc6de3552ab91e02f6b3c01e20c49ddae19202e2687795f0d81e3d92ad732cae':'Opus56 B final and Astra73 B0, Opus56 dossier',
       'd34dfaa6b69310fde2075e113aa453978261cbf9d1d8ba908f339b4d7d72e5cb':'Astra cleanroom grandmaster README and Wave 2 seed',
       'b6632c45eb3682d6a1009545317f016f1ceddc7bf7aa46c9bb81dbdd87b26a04':'Wave 2 lineage and reproduced submission',
       'ee6b400ff57d8f2852e6d4019904df788a6ab745008a03054d9bc0fa7aa4c589':'Opus55 cleanroom README and certify.json',
       '8085a1d13c2d6fbb4f932a7a5009d92dfa0368680dc60e3a679ad6dcf731eda6':'Astra latent bilinear clean-room README'}
    a['4227dc2235bc47270325be769e4bb058d3664d87fb1686e955a330b0ec9af04e']='Neon new lineage, build_clean_submission.py and build_verified_warm.py'
    a['0bacea85725af40cce3f24bea41b5845d9ebd6e58c72479c7be0c815a050dbe4']='Astra fresh synthesis README and audit.json'
    for r in rows(W2/'checkpoints.csv'):
        a[r['sha256']]='Wave 2 lineage revision '+r['revision']
    families={'santa_neon_cleanroom_grandmaster','santa_neon_egraph_steiner',
              'santa_neon_forensic_pt_lll','santa_neon_new_lineage_hub','santa_opus55_cleanroom_construct'}
    for r in rows(W2/'screening.csv'):
        if r['folder'].split('\\')[0] in families and r['zero_overlap']==r['official_pass']=='1':
            a.setdefault(r['file_sha256'],'Wave 2 screened sibling '+r['folder']+'/'+r['name'])
    return a

def ref_hashes():
    rd=ROOT.parent/'00-alphaevolve-arena/research/sota_repos'
    files=[rd/'zikuanqi-santa/submission.csv',rd/'yeshenyue-santa/data/best_verified.csv',
           STRIKE/BASE/NAMES['A'],STRIKE/'santa_opus55_crosscone_22_lns/out/submission_crosscone_22_plus_sibling.csv']
    avoid=set()
    audit={}
    for path in files:
        entries=[sha(compact(json.loads(r['program'])).encode()) for r in rows(path)]
        if len(entries)!=1000: raise ValueError('incomplete reference')
        avoid.update(entries)
        audit[str(path)]=sha(path.read_bytes())
    dump('audit_references.json',audit)
    atomic('blocked.sha256','\n'.join(sorted(avoid))+'\n')
    return avoid

def database():
    db=sqlite3.connect('harvest.sqlite')
    db.executescript("""
    PRAGMA cache_size=-3000;
    PRAGMA temp_store=FILE;
    CREATE TABLE IF NOT EXISTS src(hash TEXT PRIMARY KEY, detail TEXT);
    CREATE TABLE IF NOT EXISTS dag(track TEXT, pid TEXT, raw TEXT, source TEXT, program BLOB,
        PRIMARY KEY(track,pid,raw)) WITHOUT ROWID;
    """)
    return db

def harvest():
    pz=puzzles()
    db=database()
    avoid=ref_hashes()
    allow=approval()
    paths=[STRIKE/BASE/NAMES[t] for t in 'BA']
    for t in 'BA':
        if sha((STRIKE/BASE/NAMES[t]).read_bytes())!=PIN[t]: raise ValueError('pinned seed changed')
    fallback={r['id']:r['program'] for r in rows(STRIKE/BASE/NAMES['A'])}
    for d in sorted(STRIKE.iterdir()):
        if d.is_dir() and d!=HERE:
            for path in sorted(d.rglob('*.csv')):
                with path.open('rb') as f: header=f.readline(150).strip().lstrip(b'\xef\xbb\xbf')
                if header==b'id,program' and path not in paths: paths.append(path)
    summary=[]
    for i,path in enumerate(paths):
        name=path.relative_to(STRIKE).as_posix()
        data=path.read_bytes()
        digest=sha(data)
        prior=db.execute('SELECT detail FROM src WHERE hash=?',(digest,)).fetchone()
        if prior and not (digest in allow and not json.loads(prior[0]).get('B') and 'quarantined' not in json.loads(prior[0])):
            info=json.loads(prior[0])
            summary.append(dict(info,path=name,alias_of=info['path'] if name!=info['path'] else None))
            continue
        info=dict(path=name,sha256=digest)
        try:
            records=list(csv.DictReader(io.StringIO(data.decode('utf-8-sig'))))
            programs={r['id']:r['program'] for r in records}
            if len(records)!=len(programs) or not programs or not programs.keys()<=pz.keys():
                raise ValueError('empty, duplicate, or foreign IDs')
            info['rows']=len(programs)
            # Never complete a B seed using any reference. Partial files only compete in A.
            full=len(programs)==1000
            test=path
            if not full:
                test=HERE/'verify_overlay.csv'
                atomic(test,csvbytes({**fallback,**programs}))
            check=verify(test)
            if full and check['sha256']!=digest: raise ValueError('file changed while verifying')
            info.update(score=check['score'],verified_sha256=check['sha256'],mode='full' if full else 'overlay')
            reason=allow.get(digest) if full else None
            if reason:
                bad=[k for k,s in programs.items() if sha(compact(json.loads(s)).encode()) in avoid]
                info['any_id_overlap']=len(bad)
                info['quarantined']=bad
                if any(len(json.loads(programs[k]))>4 for k in bad): reason=None
            info['B']=reason
            for t in ('BA' if reason else 'A'):
                new=0
                for k,s in programs.items():
                    if t=='B' and k in bad: continue
                    raw=sha(s.encode())
                    if db.execute('SELECT 1 FROM dag WHERE track=? AND pid=? AND raw=?',(t,k,raw)).fetchone():
                        continue
                    replay(pz[k],json.loads(s))
                    db.execute('INSERT INTO dag VALUES(?,?,?,?,?)',(t,k,raw,digest,zlib.compress(s.encode(),1)))
                    new+=1
                info['unique_'+t]=new
        except (ValueError,TypeError,KeyError,IndexError) as err:
            db.rollback()
            info['reject']=str(err)[:300]
            info['B']=None
            if digest in PIN.values(): raise
        db.execute('INSERT OR REPLACE INTO src VALUES (?,?)',(digest,compact(info)))
        db.commit()
        summary.append(info)
        if i%10==0 or i<4: print(i,len(paths),name,info.get('score'),info.get('unique_A'),bool(info.get('B')),memory(),flush=True)
    dump('sources.json',summary)
    print('sources',len(paths),'files',len(set(s['sha256'] for s in summary)),
          'approved',sum(bool(s.get('B')) for s in summary),'rejected',sum('reject' in s for s in summary),memory(),flush=True)
    for t in 'BA':
        folder=HERE/('pop_'+t)
        folder.mkdir(exist_ok=True)
        scores,counts=[],[]
        lens={r['id']:len(json.loads(r['program'])) for r in rows(STRIKE/BASE/NAMES[t])}
        for k,p in pz.items():
            f=folder/(k+'.json')
            if f.exists():
                old=json.loads(f.read_text())
                if old['events']: raise ValueError('sealed populations already evolved')
                pop=old['pool']
            else:
                candidates=[]
                q='SELECT source,program FROM dag WHERE track=? AND pid=? ORDER BY source!=?,source,raw'
                for source,z in db.execute(q,(t,k,PIN[t])):
                    candidates.append(member(p,json.loads(zlib.decompress(z)),source))
                if not candidates or min(c['length'] for c in candidates)>lens[k]: raise ValueError('no eligible baseline or equal substitute for '+k)
                pop=persist(select(candidates))
                row=dict(track=t,id=k,base=lens[k],harvest=pop[0]['length'],
                         initial_count=len(pop),pool=pop,events=[])
                atomic(f,compact(row))
            scores.append(pop[0]['length'])
            counts.append(len(pop))
        print(t,sum(scores),sum(counts),Counter(counts),memory(),flush=True)
    db.close()
    dump('harvest.done.json',dict(memory=memory(),manifest=sha(Path('sources.json').read_bytes()),input=INPUT_HASH))
if __name__=='__main__':
    limit()
    harvest()
