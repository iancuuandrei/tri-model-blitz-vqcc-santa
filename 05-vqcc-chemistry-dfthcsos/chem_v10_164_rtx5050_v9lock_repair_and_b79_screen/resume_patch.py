# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
p=Path('guard135.py')
s=p.read_text()
s=s.replace('# Adapted #144','# Modified #164: stop on unexpected compute PID. Adapted #144')
s=s.replace('    assert a<=2200',"""    pids={int(v) for v in subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits','-i','0']).decode().split() if v.isdigit()}
    if pids-{os.getpid()}:
        with open('logs/contention.jsonl','a') as f:f.write(json.dumps(dict(time=time.time(),own=os.getpid(),others=sorted(pids-{os.getpid()}),total_mib=a))+'\\n')
        raise RuntimeError('GPU busy. Releasing own worker.')
    assert a<=2200""")
s=s.replace('while not stop.wait(4)','while not stop.wait(3)')
p.write_text(s)
p=Path('v9_lock_repaired.py')
s=p.read_text().replace('def cycle(self,tag,cycle,stages,steps):','def cycle(self,tag,cycle,stages,steps,partial=None):')
s=s.replace('        n=int(self.active.sum())\n        assert n>=stages','''        n=int(self.active.sum()) if not partial else partial[1]
        self.start_free=n
        assert n>=stages''')
s=s.replace('        for j,count in enumerate(counts,1):','''        if partial:self.flips,self.refresh_count=partial[2],partial[0]
        for j,count in enumerate(counts,1):
            if partial and j<=partial[0]:continue''')
s=s.replace('if j%20==0 or j in (1,stages):','if j%10==0 or j in (1,stages):')
s=s.replace('                self.checkpoint(tag,j)','                if j<stages:self.checkpoint(tag,j)')
s=s.replace('beta=self.beta)','beta=self.beta,guide=cpu(self.guide),start_free=self.start_free,flips=self.flips)')
p.write_text(s)
p=Path('campaign164.py')
s=p.read_text(encoding='utf-8-sig')
s=s.replace('        if args.resume and path.is_file():','        partial=None\n        if args.resume and path.is_file():')
s=s.replace('''                if done:
                    job.x=job.join(gpu(z['theta']),gpu(z['w']))
                    job.active.fill_(False)
                    job.residual=gpu(z['residual'])''','''                job.x=job.join(gpu(z['theta']),gpu(z['w']))
                job.active=gpu(z['active'],t.bool)
                job.residual=gpu(z['residual'])
                job.guide=gpu(z['guide'])
                if not done:partial=(int(z['stage']),int(z['start_free']),int(z['flips']))''')
s=s.replace('if j>1:job.reopen','if j>1 and not partial:job.reopen').replace('args.steps if j==1 else args.relock_steps)','args.steps if j==1 else args.relock_steps,partial)')
p.write_text(s)

