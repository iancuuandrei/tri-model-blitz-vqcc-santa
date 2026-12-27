"""One more finite search round from the last certified local submission."""
from certify import *
import argparse,random
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--rows',type=int,default=540)
    parser.add_argument('--seconds',type=float,default=.85)
    parser.add_argument('--workers',type=int,default=3,choices=(1,2,3))
    parser.add_argument('--rng',type=int,default=314159)
    args=parser.parse_args()
    if not __debug__ or not 1<=args.rows<=1000 or not 0<args.seconds<=86400:raise ValueError('check limits')
    state=json.loads(Path('lineage.json').read_text())
    path=Path(FINAL+'.csv')
    if sha(path)!=state['sha256']:raise RuntimeError('checkpoint changed')
    if not all(sha(p)==v for p,v in state['artifacts'].items()):raise RuntimeError('artifact changed')
    best=programs(path)
    verify(path,sum(map(len,best.values())),'advance_input.log')
    rng=random.Random(args.rng)
    index=1
    while list(Path().glob(f'epoch{index}_*')):index+=1
    # Prefer large gaps with schedulable changes, while continuing some high-pressure rows.
    def priority(i):
        n=len(best[i]); gain=len(seed[i])-n; rem=n-target[i]
        density=(1+min(gain,6)/6)*(1 if n<190 else .59 if n<230 else .24)
        return (rem+2)*density*(.62+.76*rng.random())
    active=[i for i in cases if len(best[i])>target[i]]
    chosen=sorted(active,key=priority,reverse=True)[:args.rows]
    new=[]
    for k in range(min(args.workers,len(chosen))):
        name=f'epoch{index}_{k}';new.append(name)
        part=chosen[k::args.workers]
        writeblocks(name+'.jobs',part,best,'j',rng.randrange(10000000))
    if not new:return
    plan=dict(base=state['sha256'],args=vars(args),shards=new)
    instructions=[]
    for j,name in enumerate(new):
        r=rng.randrange(1000000)
        if (j+index)%3==0:binary=f'./bridge "$b/data/official/puzzles.csv" {args.seconds} 1 {r}'
        else:
            pars='3.6 .018 .35' if (j+index)%3==1 else '.85 .015 .665'
            binary=f'./clean_anneal "$b/data/official/puzzles.csv" {args.seconds} 1 {pars} {r} 1'
        instructions.append(f'source env.sh; exec {binary} <{name}.jobs >{name}.raw 2>{name}.log')
    plan['commands']=instructions
    Path(f'epoch{index}_plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    procs=[]
    try:
        for cmd in instructions:
            procs.append(subprocess.Popen(['wsl.exe','-d','Ubuntu','--exec','bash','-c',cmd],env=env))
        codes=[p.wait() for p in procs]
        if any(codes):raise RuntimeError(codes)
    finally:
        for p in procs:
            if p.poll() is None:p.wait()
    for name in new:
        jobs=[row.split()[1] for row in Path(name+'.jobs').read_text().splitlines() if row.startswith('J ')]
        finished=[row.split()[0] for row in Path(name+'.log').read_text().splitlines() if row.startswith('scored_')]
        assert jobs==finished
    # Trial the complete result before replacing a checkpoint.
    seq=state['sequence']+new
    label=f'epoch{index}_trial'
    trial=merge(seq,label)
    assert all(len(trial[i])<=len(best[i]) for i in cases)
    subprocess.run([sys.executable,'-B','isolation.py','trial',label],env=env,check=True)
    if sha(path)!=state['sha256']:raise RuntimeError('concurrent writer')
    assemble(seq,None)
if __name__=='__main__':main()