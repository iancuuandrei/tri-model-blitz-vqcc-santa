# SPDX-License-Identifier: Apache-2.0
"""Replay and publish two independent lineages. No network or import from another submission."""
import csv, hashlib, importlib.util, json, math, os, shutil, subprocess, sys
from pathlib import Path
from collections import Counter

HERE=Path(__file__).resolve().parent
os.chdir(HERE)
sys.dont_write_bytecode=True
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',RAYON_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
ROOT=HERE.parents[1]
P=ROOT/'data/official/puzzles.csv'
EXE=ROOT/'target/release/elf-calc.exe'
REF=ROOT/'sota_strike/research_fable52_santa_math/elflib.py'
SEED=ROOT/'sota_strike/santa_opus56_numtheory_sub119k'
def sha(f): return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def fail(cond,msg):
    if not cond: raise ValueError(msg)
def get_csv(path):
    with open(path,encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
puzzles={r['id']:(json.loads(r['starting_values']),set(json.loads(r['targets'])),int(r['value_limit']),int(r['registers'])) for r in get_csv(P)}
fail(len(puzzles)==1000 and sha(P)=='b0c70d849eca078a0e1cf9a4f7b47fd40b7435663f6f84de6725f84724500428','official input')
fam=json.loads(Path('family.json').read_text())
priority={r['id']:n for n,r in enumerate(get_csv('priority_independent.csv'),1)}
spec=importlib.util.spec_from_file_location('dossier_referee',REF)
ref=importlib.util.module_from_spec(spec);spec.loader.exec_module(ref)
def read_programs(path):
    rows=get_csv(path);fail(len(rows)==1000 and {r['id'] for r in rows}==puzzles.keys(),str(path))
    return {r['id']:json.loads(r['program']) for r in rows}
def analyze(key,prog):
    starts,targets,L,k=puzzles[key]
    fail(len(prog)<=4096 and k==48,key)
    S=set(starts); reg=starts+[None]*(k-len(starts));graph={};fan=Counter()
    for ins in prog:
        op,i,j,d=ins
        fail(op in ['+','-','*','/'] and all(type(a)==int and 0<=a<k for a in [i,j,d]),key)
        a,b=reg[i],reg[j]
        fail(a and b and (op!='/' or a%b==0),key)
        v=a+b if op=='+' else a-b if op=='-' else a*b if op=='*' else a//b
        fail(0<v<=L,key)
        reg[d]=v
        if v not in S and v not in graph:graph[v]=(a,b);fan.update((a,b))
    fail(targets<=S|graph.keys(),key)
    reads=Counter();slots=0;private=0
    for target in targets-S:
        todo=[target];leaves=set()
        while todo:
            u=todo.pop();private+=1
            for v in graph[u]:
                if v in graph and fan[v]==1 and v not in targets:todo.append(v)
                else:
                    slots+=1
                    if v not in S:leaves.add(v)
        reads.update(leaves)
    live=set();peak=0
    for op,i,j,d in reversed(prog):
        peak=max(peak,len(live|{d}))
        live.discard(d);live.update((i,j));peak=max(peak,len(live))
    return dict(ops=len(prog),targets=len(targets-S),R=len(reads),reads=sum(reads.values()),slots=slots,private=private,peak=peak,
                rematerialized=len(prog)-len(graph))
def ratio(n,d):return round(n/d,6) if d else None
def group(rows,keys):
    c=Counter()
    for k in keys:c.update(rows[k])
    return dict(count=len(keys),ops=c['ops'],computed_targets=c['targets'],R=c['R'],reads=c['reads'],
        readers_per_R=ratio(c['reads'],c['R']),borrowed_per_target=ratio(c['reads']-c['R'],c['targets']),
        private_per_target=ratio(c['private'],c['targets']),max_peak=max(rows[k]['peak'] for k in keys))
def official(path):
    args=list(map(str,[EXE,'verify','--input',P,'--submission',Path(path).resolve()]))
    r=subprocess.run(args,capture_output=True,encoding='utf-8',check=True)
    fail('VERIFIED puzzles=1000 ' in r.stdout and sha(path) in r.stdout,path)
    Path(str(path)+'.verify.log').write_text(r.stdout+r.stderr,encoding='utf-8',newline='\n')
    return dict(command=args,stdout=r.stdout,stderr=r.stderr,exit_code=r.returncode,errors=0)
def python_referee(path):
    # External replay is used unchanged with both input paths supplied explicitly.
    puzzles_external=ref.load_puzzles(str(P));sub=ref.load_sub(str(path))
    fail(len(sub)==1000 and puzzles_external.keys()==sub.keys(),path)
    return sum(ref.replay(puzzles_external[key],sub[key]) for key in puzzles_external)
tracks={}
records={k:dict(id=k,family=fam[k],priority=priority.get(k)) for k in puzzles}
groups={'all':list(puzzles)}
for family in sorted(set(fam.values())):groups[family]=[k for k in puzzles if fam[k]==family]
for label in [20,30,40,50,60]:
    groups[f'independent_{label}b']=[k for k in groups['independent'] if label-5<=math.log2(puzzles[k][2])<label+5]
groups['priority_242']=list(priority)
groups['priority_large_215']=[r['id'] for r in get_csv('priority_independent.csv') if int(r['len_ref'])>120]
def track(name,out,chain,expected,goal):
    seed=chain[0]+'.csv'; final=chain[-1]+'.csv'
    fail(sha(seed)==sha(SEED/out),'seed drift '+name)
    base=read_programs(seed);before={k:analyze(k,v) for k,v in base.items()}
    old={k:len(v) for k,v in base.items()};stages=[];changed={}
    fail(sum(old.values())==expected,'unexpected seed')
    for stage in chain[1:]:
        data=read_programs(stage+'.csv')
        new={k:len(v) for k,v in data.items()}
        fail(all(new[k]<=old[k] for k in old),'regression '+stage)
        gains={k:old[k]-new[k] for k in old if old[k]>new[k]}
        for k in gains:changed.setdefault(k,[]).append(stage)
        stages.append(dict(checkpoint=stage+'.csv',score=sum(new.values()),gain=sum(gains.values()),changed=gains,sha256=sha(stage+'.csv')))
        old=new
        del data
    data=read_programs(final)
    after={k:analyze(k,v) for k,v in data.items()}
    fail(all(base[k]==data[k] or after[k]['ops']<before[k]['ops'] for k in puzzles),'tie replaced')
    for k in puzzles:
        records[k][name]=dict(before=before[k],after=after[k],gain=before[k]['ops']-after[k]['ops'],stages=changed.get(k,[]))
    score=sum(old.values())
    shutil.copyfile(final,out)
    result=official(out)
    py=python_referee(out)
    fail('score='+str(score)+' ' in result['stdout'] and score==py,out)
    bcheck=official(seed)
    tracks[name]=dict(seed=str(SEED/out),initial=expected,seed_sha256=sha(seed),seed_verify=bcheck,
        submission=out,sha256=sha(out),score=score,goal=goal,above_goal=score-goal,met_goal=score<=goal,gain=expected-score,
        improved_rows=len(changed),regressions=0,stages=stages,official=result,
        python_referee=dict(puzzles=1000,errors=0,score=py),groups={key:dict(before=group(before,ks),after=group(after,ks)) for key,ks in groups.items()})
    print(name,out,score,len(changed),sha(out))
if __name__=='__main__':
    A=['A0']+sys.argv[1].split(',') if len(sys.argv)>1 and sys.argv[1]!='-' else ['A0']
    B=['B0','B1','B6','B7','B10','B13','B14','B17']
    if len(sys.argv)>2 and sys.argv[2]!='-':B.extend(sys.argv[2].split(','))
    track('A','submission_best_frontier.csv',A,123778,122500)
    track('B','submission_from_scratch.csv',B,134057,129000)
    def summarize(path):
        w=get_csv_tsv(path)
        keys=['cuts','bridges','neutral','proved','unscheduled','groups','trees','shared','linked','gain']
        return dict(rows=len(w),**{k:sum(int(r[k]) for r in w) for k in keys})
    def get_csv_tsv(path):
        with path.open(newline='') as fp:return list(csv.DictReader(fp,delimiter='\t'))
    searches={f.name:summarize(f) for f in sorted(HERE.glob('[AB]*.csv.tsv')) if f.stat().st_size>100}
    result=dict(task='Santa 2026 Elf Calculator, Astra 73',puzzles=str(P),input_sha256=sha(P),
                verifier=str(EXE),verifier_sha256=sha(EXE),python_referee=str(REF),python_referee_sha256=sha(REF),
                tracks=tracks,search_ledgers=searches,
                methodology='First definition per value. Follow each target backwards through non-target single-use values. Count each non-start leaf at most once per target. readers_per_R = reads / R, pooled across puzzle-local distinct values. borrowed_per_target = (reads - R) / computed targets.',
                family_labels='Fable 5.2 dossier family.json, unlabelled official scored input',cpu_threads_per_solver=1,gpu=False,uploads=0,
                per_puzzle=list(records.values()))
    Path('RESULTS.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    with open('gains.csv','w',encoding='utf-8',newline='') as fp:
        w=csv.writer(fp);w.writerow(['id','family','priority']+[n+'_'+v for n in 'AB' for v in ('initial','final','gain','R_before','R_after','reads_before','reads_after','peak_before','peak_after','stages')])
        for k,r in sorted(records.items()):
            fields=[k,fam[k],r['priority']]
            for n in 'AB':
                x=r[n];l=x['before'];h=x['after']
                fields.extend([l['ops'],h['ops'],x['gain'],l['R'],h['R'],l['reads'],h['reads'],l['peak'],h['peak'],' '.join(x['stages'])])
            w.writerow(fields)
    print('Official and Python replays passed')


