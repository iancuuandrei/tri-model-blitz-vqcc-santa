# SPDX-License-Identifier: Apache-2.0
from continuation import *
from campaign import fit,shrink
from seeds import initialize
from topology import WAVE1
class Trigger(Exception):pass
class Challenge(Problem):
    def snap(self,u,w,stage,**extra):
        data=super().snap(u,w,stage,**extra)
        if data['e_c_mHa']<=13.0 and data['lambda_eff']<46.98:
            raise Trigger(self.checkpoint/'9_127_45.npz')
        return data
def run(p,tag,seed,seconds):
    p.checkpoint=ROOT/'checkpoints'/tag
    p.checkpoint.mkdir(exist_ok=True)
    def stash(name):
        np.savez(ROOT/'restart'/f'{tag}_{name}.npz',u=u,w=w)
        log('save',stage=tag+'_'+name,sha256=sha(ROOT/'restart'/f'{tag}_{name}.npz'))
        if Path('halt').exists():raise SystemExit(4)
    if not seed:
        path=WAVE1/'9_127_45.npz'
        assert sha(path)==json.loads(path.with_suffix('.json').read_text())['sha256']
        with np.load(path) as a:u,w=a['U'],a['W']
        log('warm9',sha256=sha(path))
        p.snap(u,w,tag+'_input')
        if len(sys.argv)>4:
            with np.load(ROOT/'restart'/f'{tag}_long.npz') as z:u,w=z['u'],z['w']
        else:
            w=shrink(p,u,w,45,5,.16)
            u,w=continuation(p,u,w,.4*seconds,tag+'_long',beta=6e-7,eps=6e-5)
            stash('long')
        p.snap(u,w,tag+'_long')
        u,w=fit(p,u,w,tag+'_lm',.30*seconds,[(1.,5.2e-7,6e-5,152)])
    else:
        init=ROOT/'restart'/f'cpu_seed_{seed}.npz'
        if init.is_file():
            known=next(x for x in map(json.loads,Path('events.jsonl').read_text().splitlines()) if x['kind']=='cpu_seed' and x['seed']==seed)
            assert sha(init)==known['sha256']
            with np.load(init) as z:u,w=z['u'],z['w']
        else:u,w=initialize(p,9,127,49,seed)
        pos=ROOT/'restart'/f'cpu_pos_{seed}.npz'
        if pos.exists():
            receipt=[a for a in map(json.loads,Path('cpu_positive.jsonl').read_text().splitlines()) if a['seed']==seed][-1]
            assert receipt['sha256']==sha(pos)
            with np.load(pos) as z:
                u,w=z['u'],z['w']
                assert int(z['i'])==receipt['i']
            log('cpu_pos_import',receipt=receipt)
        state=ROOT/'restart'/f'{tag}_position.npz'
        index=0
        spent=0.
        if state.exists():
            with np.load(state) as z:
                u,w,index,spent=z['u'],z['w'],int(z['index']),float(z['spent'])
            log('restore_cold',index=index,spent=spent,sha256=sha(state))
        else:stash('initial')
        def position(i,elapsed):
            tmp=state.with_suffix('.tmp.npz')
            np.savez(tmp,index=i,spent=elapsed,u=u,w=w)
            tmp.replace(state)
            log('position',tag=tag,index=i,spent=elapsed,sha256=sha(state))
        for i,(name,frac) in enumerate([('positive',.20),('over',.14),('shrink',0),('recover',.235),('lm',.195),('signed',.15),('polish',.08)]):
            if i<index:continue
            flush()
            stage=tag+'_'+name
            budget=max(2.,frac*seconds-spent)
            zero=clock()
            if i==0:u,w=continuation(p,u,w,budget,stage,cone=True,limit=9000)
            elif i==1:u,w=continuation(p,u,w,budget,stage,beta=6e-6,eps=1e-4)
            elif i==2:w=shrink(p,u,w,45)
            elif i==3:u,w=continuation(p,u,w,budget,stage,beta=5e-6,eps=1e-4)
            elif i==4:u,w=fit(p,u,w,stage,budget,[(.3,3e-6,1.8e-4,96),(1.,1.e-6,1.e-4,152)])
            elif i==5:u,w=continuation(p,u,w,budget,stage,beta=7e-7,eps=6.e-5)
            elif i==6:u,w=fit(p,u,w,stage,budget,[(1.,6.2e-7,5e-5,192)])
            if i!=2 and Path('halt').exists():
                position(i,spent+clock()-zero)
                raise SystemExit(4)
            if i in (2,3,5):p.snap(u,w,stage)
            spent=0.
            position(i+1,0.)
            stash(name)
        return
    stash('lm')
    flush()
    u,w=continuation(p,u,w,(.15 if seed else .17)*seconds,tag+'_signed',beta=7e-7,eps=6.e-5)
    p.snap(u,w,tag+'_signed')
    stash('signed')
    u,w=fit(p,u,w,tag+'_polish',(.08 if seed else .13)*seconds,[(1.,6.2e-7,5e-5,192)])
    stash('polish')
if __name__=='__main__':
    start()
    try:
        try:run(Challenge(),sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
        except Trigger as trig:
            path=trig.args[0]
            log('lock_trigger',source=str(path),sha256=sha(path))
            from deep import run as lock_run
            flush()
            lock_run(Problem(),'D9_'+sys.argv[1],path)
    finally: finish()






