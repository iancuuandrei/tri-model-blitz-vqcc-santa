import csv, json, hashlib, subprocess
from pathlib import Path
w=Path(__file__).resolve().parent
assert Path.cwd().resolve()==w and __debug__
g=w.parent/'santa_astra_cleanroom_grandmaster'
b=w.parents[1]
puzzles=b/'data/official/puzzles.csv'
seedfile=g/'submission_cleanroom_astra.csv'
verifier=b/'target/release/elf-calc.exe'
def rows(f):
    with open(f,encoding='utf-8-sig',newline='') as fp:
        yield from csv.DictReader(fp)
def sha(f):
    return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def digest(p):
    return hashlib.sha256(json.dumps(p,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()
def programs(f):
    d={}
    for r in rows(f):
        i=r['id']
        assert i not in d and i in cases
        d[i]=json.loads(r['program'])
    assert len(d)==1000
    return d
def table(path,cols,rr):
    with open(path,'w',encoding='utf-8',newline='') as f:
        out=csv.writer(f,lineterminator='\n')
        out.writerow(cols.split());out.writerows(rr)
def verify(f,score,log):
    proc=subprocess.run([str(verifier),'verify','--input',str(puzzles),'--submission',str(f)],capture_output=True,text=True)
    msg=proc.stdout+proc.stderr
    Path(log).write_text(msg,encoding='utf8')
    assert proc.returncode==0 and f'VERIFIED puzzles=1000 score={score} ' in msg and 'submission_sha256='+sha(f) in msg and 'input_sha256='+sha(puzzles) in msg,msg
    return msg.strip()
assert sha(seedfile)=='d34dfaa6b69310fde2075e113aa453978261cbf9d1d8ba908f339b4d7d72e5cb'
assert sha(puzzles)=='b0c70d849eca078a0e1cf9a4f7b47fd40b7435663f6f84de6725f84724500428'
cases={r['id']:(json.loads(r['starting_values']),json.loads(r['targets']),int(r['value_limit']),int(r['registers'])) for r in rows(puzzles)}
seed=programs(seedfile)
target={r['id']:int(r['numeric_target']) for r in rows(g/'gap.csv')}
assert len(cases)==1000 and set(cases)==set(target) and sum(target.values())==123788 and sum(map(len,seed.values()))==138930
gap={i:len(seed[i])-target[i] for i in cases}
rank=sorted(gap,key=lambda i:(-gap[i],i))
top=[i for i in rank if len(seed[i])>=150][:200]
def writejobs(path,ids,pr,rand=284601):
    with open(path,'w',encoding='ascii',newline='\n') as f:
        for i in ids:
            print('J',i,1,rand+7919*int(i[-4:]),len(pr[i]),file=f)
            for x in pr[i]:print(*x,file=f)
if __name__=='__main__':
    print(verify(seedfile,138930,'verify_seed.log'))
    table('rank.csv','rank id seed public_numeric gap top200',[(r,i,len(seed[i]),target[i],gap[i],int(i in top)) for r,i in enumerate(rank,1)])
    print(len(rank),sum(gap.values()),'large',sum(gap[i] for i in rank if len(seed[i])>=150),'top',sum(gap[i] for i in top),top[:5],flush=True)
    for k in range(2): writejobs(f'deep{k}.jobs',top[k:16:2],seed)
    writejobs('pilot.jobs',top[16:19],seed)
