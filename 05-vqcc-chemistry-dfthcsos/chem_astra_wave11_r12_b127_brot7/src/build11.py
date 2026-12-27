# SPDX-License-Identifier: Apache-2.0
"""End-to-end build. An empty extraction needs the two official chemical files and tools."""
from rebuild import src,base,work,logs,digest,run,stage,os,sys,subprocess,json,time,Path

def compiler(name,opt,log):
    mod=base/'compiler'
    with (logs/(log+'.log')).open('wb') as out:
        print(time.asctime(),name,opt,flush=True)
        subprocess.run([sys.executable,'-B','-u',str(mod/(name+'.py')),*opt.split()],env={**os.environ,'PYTHONPATH':str(mod)},cwd=work,stdout=out,stderr=subprocess.STDOUT,check=True)
def main(part):
    if part=='train':
        stage('inputs')
        run('sweep','13-33','sweep13-33')
        run('boost')
        run('deep13')
    elif part=='coefficients':
        run('normalize','d13c32joint norm32','norm32')
        run('orthant','norm32 owl32 3.25e-6 0.019989','owl32')
    elif part=='compile':
        compiler('native','','native')
        compiler('loader','owl32 full32 6 3 sorted','full32')
        compiler('chain','owl32 best 6 sorted','best')
    elif part=='audit':
        run('verify_inputs','after','after')
        if (work/'before.json').read_bytes()!=(work/'after.json').read_bytes():raise ValueError('input or tool change')
        files=['reference.npz','density.npy','r13-33cone.npz','r13-33loc2.npz','r13-33joint.npz','p13extra1.npz','d13int.npz','d13beam.npz','d13c32joint.npz','norm32.npz','owl32.npz']
        for name in ('full32','best'):
            files+=[name+'.zip',name+'.proof.json',name+'.compile.json',name+'/submission.npz']+[name+'/angle_k_'+str(i)+'.kmb' for i in range(13)]
        d={k:digest(work/k) for k in files}
        (work/'built.json').write_text(json.dumps(d,indent=2))
        if (base/'expected.json').exists():
            expected=json.loads((base/'expected.json').read_text())
            if d!=expected:raise ValueError([k for k in d if d[k]!=expected.get(k)])
        print('Hashed',len(d),'build products',flush=True)
    elif part=='sweep':
        for shape in ['12-36','14-31','15-28','11-39']:
            run('sweep',shape,'sweep'+shape)
        run('copyfit','r12-36joint 38 37 34','copies12')
        run('copyfit','r14-31joint 30 29 28','copies14')
        run('parity','r13-33joint r14-31joint','parity')
        run('codefit','r13-33loc2:p13:2:1:1 r14-31loc2:p14:2:1:0','codefit')
    elif part=='controls':
        run('normalize','r13-33joint norm13','norm13')
        run('orthant','norm13 owl13 2.45e-6','owl13')
        compiler('loader','r13-33joint strict13 6 3 fold','strict13')
        compiler('chain','norm13 chain13 6','chain13')
        compiler('loader','norm13 full13j5 5 3 fold','full13j5')
        for J in (5,6):
            name='pilot13j'+str(J)+'b'
            compiler('loader',f'norm13 {name} {J} 4 fold 2',name)
    else:raise ValueError(part)
if __name__=='__main__':
    if not __debug__:raise SystemExit('Use Python with assertions on.')
    for part in sys.argv[1:] or ['train','coefficients','compile','audit']:main(part)
