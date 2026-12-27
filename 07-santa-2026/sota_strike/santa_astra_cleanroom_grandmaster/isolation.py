"""The ONLY routine given paths to the reference CSV files.
Search receives gap.csv. No public tuples are printed or exported.
"""
import csv, json, hashlib, sys, collections
from pathlib import Path
base=Path(__file__).resolve().parents[2]
repo=base.parent/'00-alphaevolve-arena/research/sota_repos'
sources={'zikuanqi':repo/'zikuanqi-santa/submission.csv','yeshenyue':repo/'yeshenyue-santa/data/best_verified.csv'}
seed=base/'official_arena/sub_official_superfusion_v8.csv'
official=base/'data/official/puzzles.csv'
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:
        yield from csv.DictReader(f)
def file_sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def program_sha(p):
    return hashlib.sha256(json.dumps(p,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()
def data(p,hashed=True):
    out={}
    for r in rows(p):
        key=r['id']
        if key in out: raise ValueError(key)
        prog=json.loads(r['program'])
        if type(prog)!=list: raise ValueError(key)
        out[key]=(len(prog),program_sha(prog)) if hashed else len(prog)
    assert len(out)==1000
    return out
def dump(p,fields,lines):
    with open(p,'w',encoding='utf8',newline='') as f:
        w=csv.writer(f,lineterminator='\n'); w.writerow(fields); w.writerows(lines)
def gaps():
    assert file_sha(seed)=='613057a7cc5dc1f9b61758d47afcb2527d06acf7d53c76b929a370d07931a6f5'
    assert file_sha(official)=='b0c70d849eca078a0e1cf9a4f7b47fd40b7435663f6f84de6725f84724500428'
    ours=data(seed,False); target=data(sources['zikuanqi'],False)
    p={r['id']:r for r in rows(official)}
    assert ours.keys()==target.keys()==p.keys()
    a=sorted([(i,ours[i],target[i],ours[i]-target[i],len(json.loads(p[i]['targets'])),max(json.loads(p[i]['targets'])).bit_length()) for i in p],key=lambda t:(-t[3],t[0]))
    dump('gap.csv',['id','seed','numeric_target','gap','targets','max_bits'],a)
    print('Totals',sum(ours.values()),sum(target.values()),sum(t[3] for t in a))
    print('Top',a[:8])
    print('Distribution',collections.Counter(t[3]//10 for t in a))
    print('Below,at,above',[sum(1 for t in a if (t[3]>0)-(t[3]<0)==s) for s in (-1,0,1)])
    print('Groups by bits')
    for n in range(0,61,5):
        g=[t for t in a if n<=t[5]<n+5]
        if g: print(n,len(g),*[sum(t[j] for t in g) for j in [1,2,3,4]])
def check(p,prefix):
    final=data(p)
    reports={}; coincidences=[]
    for label,path in sources.items():
        ref=data(path)
        assert ref.keys()==final.keys()
        index=collections.defaultdict(list)
        for key,(n,h) in ref.items(): index[h].append(key)
        same=any_id=trivial=0
        for key,(n,h) in final.items():
            if h in index:
                hits=index[h]; any_id+=1; same+=key in hits; trivial+=n<=3
                coincidences.append([label,key,n,h,'|'.join(hits)])
        reports[label]=dict(reference_file_sha256=file_sha(path),reference_rows=len(ref),same_id=same,any_id=any_id,nontrivial=any_id-trivial,trivial=trivial)
    fields=['reference','id','length','digest','matched_ids']
    dump(prefix+'_matches.csv',fields,[c for c in coincidences if c[2]>3])
    dump(prefix+'_trivial.csv',fields,[c for c in coincidences if c[2]<=3])
    dump(prefix+'_sha256.csv',['id','length','program_sha256'],[[i,*s] for i,s in final.items()])
    obj=dict(file=str(p),sha256=file_sha(p),rows=len(final),operations=sum(n for n,h in final.values()),canonical='json.loads(program) -> compact UTF-8 JSON, original instruction and operand order, no id, SHA-256',references=reports)
    print(json.dumps(obj,indent=2));Path(prefix+'_audit.json').write_text(json.dumps(obj,indent=2)+'\n')
    if coincidences: raise SystemExit(1)
if __name__=='__main__':
    if sys.argv[1]=='prepare':gaps();check(seed,'seed')
    elif sys.argv[1]=='final':check(Path('submission_cleanroom_astra.csv'),'final')
    elif sys.argv[1]=='trial':
        import re
        label=sys.argv[2];assert re.fullmatch(r'epoch\d+_trial',label)
        check(Path(label+'.csv'),label)
    else: raise ValueError()