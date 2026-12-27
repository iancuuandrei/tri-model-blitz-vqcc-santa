from admit import *
import shlex
WSL=['wsl.exe','-d','Ubuntu','--exec','bash','-c']
def jobspec(name,command,ids,pr,fmt='cases',prefix=''):
    assert all(c.isalnum() or c in '_-' for c in name) and not Path(name+'.raw').exists()
    path=Path(name+'.'+fmt)
    if fmt=='jobs':writejobs(path,ids,pr,781795+len(ids)*23)
    else:blocks(path,ids,pr,prefix,gpu=fmt=='cases')
    obj=dict(name=name,command=command,input=str(path),input_sha256=sha(path),members={i:digest(pr[i]) for i in ids})
    Path(name+'.plan.json').write_text(json.dumps(obj,indent=2)+'\n')
    return obj
def spawn(j):
    name=j['name']
    assert sha(j['input'])==j['input_sha256']
    command='source env.sh; exec '+j['command']+' <'+j['input']+' >'+name+'.raw 2>'+name+'.log'
    return subprocess.Popen(WSL+[command])
def check(j,batchtype='wave'):
    name=j['name']
    lines=Path(name+'.log').read_text().splitlines()
    if batchtype=='wave':done=[t.split()[1] for t in lines if t.startswith('F ')]
    elif batchtype=='other':done=[t.split()[0] for t in lines if t.startswith('scored_')]
    else:raise ValueError(batchtype)
    assert done==list(j['members']),(name,len(done),lines[-1:])
    Path(name+'.done').write_text(sha(name+'.raw')+'\n')
def make_wave(name,ids,pr,sec,rng,rb=.51,cfg='anneal',step=.28,exe='wave',extra=''):
    source='"$src/'+cfg+'.cfg"' if cfg in ('anneal','reheat') else cfg+'.cfg'
    return jobspec(name,f'./{exe} {source} {sec} {rng} {rb} {step} {extra}',ids,pr)
def run(j,typ='wave'):
    print(time.strftime('%H:%M:%S'),j['name'],j['command'],len(j['members']),flush=True)
    t0=time.monotonic()
    p=spawn(j)
    rc=p.wait()
    if rc!=0:raise RuntimeError((j['name'],rc,Path(j['name']+'.log').read_text()[-800:]))
    check(j,typ)
    print(time.strftime('%H:%M:%S'),j['name'],'completed',round(time.monotonic()-t0,2),flush=True)
    return merge([Path(j['name']+'.raw')])
if __name__=='__main__':
    pr=merge([Path(t+'.raw') for t in ('deep0','deep1','warm')])
    j=make_wave('pioneer',top[22:25],pr,60,65991,.49,'anneal',.33)
    run(j)
