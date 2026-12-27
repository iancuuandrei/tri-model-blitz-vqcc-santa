"""Stateless per-ID admission from the explicitly allowed clean jobs."""
from inputs import *
import subprocess,os,collections,shutil,re
from contextlib import contextmanager
BINARY=B/'target/release/elf-calc.exe'
env={**os.environ,'RAYON_NUM_THREADS':'1','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','TEMP':str(D/'tmp'),'TMP':str(D/'tmp')}
def records(path):
    if path.suffix=='.json':
        o=json.loads(path.read_text())
        yield o['id'],o['program'],o['method']
        return
    with path.open(encoding='ascii') as f:
        while line:=f.readline():
            if not line.endswith('\n'):break
            tag,*a=line.split()
            if tag in ('U','S','V'): 
                if tag=='V' and len(a)==3:
                    for _ in range(int(a[2])): f.readline()
                continue
            assert tag=='R',(path,tag)
            i,src,n=a
            p=[]
            for _ in range(int(n)):
                line=f.readline()
                if not line.endswith('\n'):return
                op,a,b,d=line.split()
                p.append([op,int(a),int(b),int(d)])
            yield i,p,''
def verify(p,score,log):
    args=[str(BINARY),'verify','--input',str(official),'--submission',str(p)]
    pr=subprocess.run(args,capture_output=True,text=True,env=env)
    msg=pr.stdout+pr.stderr
    Path(log).write_text(msg,encoding='utf8')
    assert pr.returncode==0 and f'VERIFIED puzzles=1000 score={score} ' in msg and 'submission_sha256='+sha(p) in msg,(pr.returncode,msg)
    return msg.strip()
def emit(path,progs):
    with path.open('w',encoding='utf8',newline='') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow(['id','program'])
        for i in cases:w.writerow([i,json.dumps(progs[i],separators=(',',':'))])
def comparisons(best):
    dif=[len(p)-target[i] for i,p in best.items()]
    return dict(puzzles=len(best),score=sum(map(len,best.values())),saved=142558-sum(map(len,best.values())),improved=sum(len(p)<len(seed[i]) for i,p in best.items()),beat=sum(d<0 for d in dif),tied=dif.count(0),behind=sum(d>0 for d in dif),gap=sum(dif),biggest_gap=max(dif))
def merge(sources,label,final=False):
    best=seed.copy()
    lineage={i:'seed' for i in best}
    history=[]
    for src in sources:
        assert re.fullmatch('[a-z0-9_]+',src)
        paths=[Path(src+'.raw')]
        if src in ('press','release','repair','unlock'): paths=sorted(Path().glob(src+'_scored_*.win'))
        elif src.startswith('cuda') or src.startswith('cpu') or src=='wins':paths=sorted((Path(src) if src=='wins' else Path(src)/'wins').glob('scored_*.json'))
        if not paths and src.startswith(('cpu','cuda')) and Path(src+'.log').exists():continue
        if not paths or not paths[0].exists():raise FileNotFoundError(src)
        accepted=saved=checked=0
        for path in paths:
            assert D in path.resolve().parents
            for i,p,method in records(path):
                checked+=1
                if len(p)>=len(best[i]): continue
                replay(i,p)
                before=len(best[i]); diff=before-len(p); saved+=diff;accepted+=1
                history.append((i,src,str(path),method,lineage[i],before,len(p),diff,digest(p)))
                lineage[i]=src
                best[i]=p
        print(src,checked,'accepted',accepted,'saved',saved,flush=True)
    stats=comparisons(best)
    print(json.dumps(stats))
    assert len(best)==1000 and sum(len(best[i])>len(seed[i]) for i in cases)==0
    assert sum(h[-2] for h in history)==stats['saved']
    for i,p in best.items():replay(i,p)
    rows=sorted(best,key=lambda i:(target[i]-len(best[i]),-gap[i],i))
    path=Path(label+'.csv'); tmp=Path(label+'.next.csv')
    emit(tmp,best)
    verify(tmp,stats['score'],label+'.verify.log')
    os.replace(tmp,path)
    if final:
        print(verify(path,stats['score'],'verify_final.log'))
        subprocess.run([sys.executable,'-B','isolation.py','final'],check=True,env=env)
    for name,header,data in [
        ('admissions',['id','source','artifact','method','previous_source','before','after','saved','program_sha256'],history),
        ('lengths',['id','seed','numeric_target','gap','length','saved','remaining','source','program_sha256'],[(i,len(seed[i]),target[i],gap[i],len(best[i]),len(seed[i])-len(best[i]),len(best[i])-target[i],lineage[i],digest(best[i])) for i in rows])]:
        with open(label+'_'+name+'.csv','w',encoding='utf8',newline='') as f:
            w=csv.writer(f,lineterminator='\n');w.writerow(header);w.writerows(data)
    stats.update(winners=dict(collections.Counter(lineage.values())),sha256=sha(path),sources=sources)
    Path(label+'.stats.json').write_text(json.dumps(stats,indent=2)+'\n')
    return best
if __name__=='__main__':
    if not __debug__:raise ValueError('Run without -O')
    label=sys.argv[1]
    assert re.fullmatch('[a-z0-9_]+',label)
    merge(sys.argv[2:],label,label=='submission_cleanroom_astra')