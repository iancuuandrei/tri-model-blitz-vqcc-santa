"""Strict append-only candidate ledger with atomic, official-verifier-gated publication."""
from protocol import *
import os,sys,collections,shutil,time
FINAL=Path('submission_cleanroom_wave2.csv')
excluded=set(Path('excluded_hashes.txt').read_text().split())
assert len(excluded)>=1000
def emit(path,pr):
    table(path,'id program',((i,json.dumps(pr[i],separators=(',',':'))) for i in cases))
def record_stream(path):
    if path.suffix=='.json':
        j=json.loads(path.read_text())
        yield j['id'],j['program'],0
        return
    with path.open('rb') as f:
        while True:
            pos=f.tell();line=f.readline()
            if not line.endswith(b'\n'):return
            field=line.decode('ascii').split()
            if field and field[0]=='V' and len(field)==4:
                for _ in range(int(field[3])): f.readline()
                continue
            if not field or field[0] in ('U','S','V','T','E'):continue
            if field[0] not in ('R','O'):raise ValueError((path,field[:2]))
            kind,i,old,n=field[:4]
            if kind=='O':
                while True:
                    line=f.readline()
                    if not line.endswith(b'\n'):return
                    if line.strip()==b'E':break
                    assert line[:1] in (b'S',b'T')
            p=[]
            for j in range(int(n)):
                line=f.readline()
                if not line.endswith(b'\n'):return
                op,a,b,d=line.decode('ascii').split()
                p.append([op,int(a),int(b),int(d)])
            yield i,p,pos
def from_sibling():
    manifest=json.loads(Path('siblings.json').read_text())
    folder='santa_neon_egraph_steiner'
    for a in manifest[folder]:
        f=Path(a['file'])
        if f.name not in ('submission_steiner_polished.csv','submission_remat_test.csv'):continue
        if not (a.get('zero_overlap') and a.get('verified') and a.get('newer')):continue
        assert f.resolve().parent==w.parent/folder
        if sha(f)!=a['sha256']:continue
        q=programs(f)
        assert sha(f)==a['sha256'] and not any(digest(t) in excluded for t in q.values())
        for i in rank:
            if len(q[i])<len(seed[i]):
                yield i,q[i],folder+'/'+f.name+'@'+a['sha256']
def status(pr):
    d=[len(pr[i])-target[i] for i in rank]
    return dict(puzzles=len(pr),score=sum(map(len,pr.values())),saved=138930-sum(map(len,pr.values())),improved=sum(len(pr[i])<len(seed[i]) for i in rank),beat=sum(x<0 for x in d),tied=d.count(0),behind=sum(x>0 for x in d),gap=sum(d),top200_saved=sum(len(seed[i])-len(pr[i]) for i in top),regressions=sum(len(pr[i])>len(seed[i]) for i in rank))
def restore():
    checkpoint=Path('checkpoints')
    checkpoint.mkdir(exist_ok=True)
    state=Path('head.json')
    if not state.exists():return seed.copy(),{},[],0
    j=json.loads(state.read_text())
    path=checkpoint/j['checkpoint']
    assert sha(path/'best.csv')==j['sha256'] and sha(path/'ledger.jsonl')==j['ledger_sha256']
    hist=[json.loads(line) for line in (path/'ledger.jsonl').read_text().splitlines()]
    pr=programs(path/'best.csv');src={e['id']:e['source'] for e in hist}
    if not FINAL.exists() or sha(FINAL)!=j['sha256']:
        shutil.copyfile(path/'best.csv','restore.next')
        os.replace('restore.next',FINAL)
    return pr,src,hist,int(j['checkpoint'])
def merge(paths,initial=False):
    pr,src,hist,rev=restore()
    before=len(hist)
    def consider(i,p,origin,pos):
        if len(p)>=len(pr[i]):return
        replay(i,p)
        h=digest(p)
        if h in excluded:raise ValueError('public collision '+i)
        event=dict(id=i,source=origin,offset=pos,previous_source=src.get(i,'seed'),before=len(pr[i]),after=len(p),saved=len(pr[i])-len(p),program_sha256=h,previous_sha256=digest(pr[i]),revision=rev+1)
        pr[i]=p;src[i]=origin;hist.append(event)
    if initial:
        for i,t,f in from_sibling():consider(i,t,f,-1)
    for path in paths:
        path=Path(path).resolve()
        assert w in path.parents
        for i,p,pos in record_stream(path):consider(i,p,path.relative_to(w).as_posix(),pos)
    if before==len(hist) and rev>0:return pr
    s=status(pr)
    for i,p in pr.items():
        replay(i,p);assert digest(p) not in excluded
    assert s['regressions']==0 and s['puzzles']==1000 and sum(e['saved'] for e in hist)==s['saved']
    parent=Path('checkpoints');num=f'{rev+1:04}'
    work=parent/('trial_'+str(time.time_ns()));work.mkdir()
    emit(work/'best.csv',pr)
    msg=verify(work/'best.csv',s['score'],work/'verify.log')
    (work/'ledger.jsonl').write_text(''.join(json.dumps(e,separators=(',',':'))+'\n' for e in hist),encoding='utf8')
    head=dict(**s,sha256=sha(work/'best.csv'),checkpoint=num,ledger_sha256=sha(work/'ledger.jsonl'),zero_overlap=True)
    (work/'receipt.json').write_text(json.dumps(head,indent=2)+'\n')
    path=parent/num
    if path.exists():path.rename(parent/('orphan_'+str(time.time_ns())))
    os.replace(work,path)
    shutil.copyfile(path/'best.csv','publish.next')
    shutil.copyfile(path/'receipt.json','head.next')
    os.replace('head.next','head.json')
    os.replace('publish.next',FINAL)
    print('admit',num,'changes',len(hist)-before,'score',s['score'],'saved',s['saved'],'rows',s['improved'],flush=True)
    return pr
if __name__=='__main__':
    args=sys.argv[1:]
    paths=[]
    for arg in args:
        if arg!='init':paths.extend(sorted(Path().glob(arg)))
    merge(paths,initial='init' in args)
