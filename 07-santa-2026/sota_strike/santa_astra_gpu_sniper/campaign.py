"""Build reproducible search cases and admit only independently verified improvements."""
from pathlib import Path
import csv, json, os, re, subprocess, sys, hashlib
root = Path(__file__).resolve().parent
os.chdir(root)
base = root.parents[1]
repos = base.parent/'00-alphaevolve-arena/research/sota_repos'
official = base/'data/official/puzzles.csv'
exe = base/'target/release/elf-calc.exe'
env = dict(os.environ, RAYON_NUM_THREADS='1', TMP=str(root), TEMP=str(root))
primary = repos/'zikuanqi-santa/submission.csv'
second = repos/'yeshenyue-santa/data/best_verified.csv'
aux = repos/'yeshenyue-santa/data/merged_best_v1.csv'
out = Path('submission_gpu_sniper.csv')
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def load(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==len(set(r['id'] for r in rows))==1000
    return {r['id']:r for r in rows}
def programs(path):
    return {k:json.loads(r['program']) for k,r in load(path).items()}
def gate(path,score):
    proc=subprocess.run([exe,'verify','--input',official,'--submission',path.resolve()],capture_output=True,env=env,text=True,check=True)
    s=proc.stdout+proc.stderr
    assert f'VERIFIED puzzles=1000 score={score} ' in s and 'submission_sha256='+sha(path) in s,s
    return s
def replay(k,program):
    start,targets,limit,nreg=cases[k]
    r=start+[0]*(nreg-len(start))
    seen=set(start)
    seq=[]
    for op,a,b,c in program:
        assert all(type(u)==int and 0<=u<nreg for u in (a,b,c))
        x,y=r[a],r[b]
        assert x>0 and y>0 and (op!='/' or x%y==0)
        z={'+':x+y,'-':x-y,'*':x*y,'/':x//y}[op]
        assert 0<z<=limit
        r[c]=z
        seq.append((op,x,y,z))
        seen.add(z)
    assert set(targets)<=seen
    return seq
def publish(d):
    tmp=Path('admission.tmp.csv')
    with tmp.open('w',encoding='utf-8',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(('id','program'))
        for k in cases: w.writerow((k,json.dumps(d[k],separators=(',',':'))))
    s=gate(tmp,sum(map(len,d.values())))
    os.replace(tmp,out)
    Path('verify.txt').write_text(s,encoding='utf8')
    return s
def accept(k,p,source):
    if len(p)>=len(best[k]):return
    replay(k,p)
    old=len(best[k])
    best[k]=p
    s=publish(best)
    note={'id':k,'from':old,'to':len(p),'source':source,'verify':s.strip(),'program':p}
    with Path('admissions.jsonl').open('a',encoding='utf8') as f: print(json.dumps(note,separators=(',',':')),file=f)
    print(k,old,'->',len(p),source,s.splitlines()[0],flush=True)
def write_cases():
    # The gap is relative to the trivial lower bound. Priority uses the unmodified public baseline.
    def gap(k):return len(ref[k])-len(set(cases[k][1])-set(cases[k][0]))
    order=sorted(cases,key=lambda k:(-gap(k),k))
    with open('cases.txt','w',encoding='ascii') as f,open('rank.csv','w',newline='') as g:
        w=csv.writer(g,lineterminator='\n')
        w.writerow(['rank','id','original','missing_targets','headroom','seed'])
        for i,k in enumerate(order):
            a,t,L,r=cases[k]
            ops=replay(k,best[k])
            w.writerow([i+1,k,len(ref[k]),len(ref[k])-gap(k),gap(k),len(ops)])
            print(k,L,r,len(a),len(t),len(ops),*a,*t,file=f)
            for op,x,y,z in ops:print(op,x,y,z,file=f)
def report():
    s=gate(out,sum(map(len,best.values())))
    print(s)
    Path('verify.txt').write_text(s,encoding='utf8')
    rows=sorted(((k,len(ref[k]),len(best[k]),len(ref[k])-len(best[k]),'yeshenyue' if best[k] in (sec[k],other[k]) else 'sniper') for k in ref if len(best[k])<len(ref[k])),key=lambda r:(-r[3],r[0]))
    with open('wins.csv','w',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['id','original','final','saved','final_source'])
        w.writerows(rows)
    print('wins',len(rows),'saved',sum(r[3] for r in rows))
    for row in rows[:25]:print(*row)
    assert all(len(best[k])<=len(ref[k]) for k in cases)
    assert sum(map(len,best.values()))<123788
if __name__=='__main__':
    cases={k:(json.loads(r['starting_values']),json.loads(r['targets']),int(r['value_limit']),int(r['registers'])) for k,r in load(official).items()}
    ref,sec,other=map(programs,(primary,second,aux))
    assert sha(primary)=='134d6ed94898cc8fd5ca9b981e6e05d1310aab9ab5b0eeacfb49c2d12d605a18'
    best=programs(out) if out.exists() else ref.copy()
    if sys.argv[1]=='prepare':
        meta={}
        for path,d in ((primary,ref),(second,sec),(aux,other)):
            s=gate(path,sum(map(len,d.values())))
            print(path.name,s)
            meta[path.name]=s
        Path('seeds.json').write_text(json.dumps(meta,indent=2))
        for d,path in ((sec,second),(other,aux)):
            for k,p in d.items():accept(k,p,'yeshenyue/'+path.name)
        write_cases()
    elif sys.argv[1]=='admit':
        for path in sorted(Path('wins').glob('*.json')):
            o=json.loads(path.read_text())
            accept(o['id'],o['program'],'sniper/'+o['method'])
    elif sys.argv[1]=='refresh':
        write_cases()
    else: assert sys.argv[1]=='report'
    report()
