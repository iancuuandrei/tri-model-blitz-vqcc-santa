# SPDX-License-Identifier: Apache-2.0
import os,sys,json,time,traceback
os.environ['SHAPE144']=shape=sys.argv[1]
import engine144 as eng
from portfolio144 import allarms,runs
def run():
 cpu=os.getenv("CPU_SEARCH144")
 if not cpu:eng.gpu()
 try:
    if not cpu:eng.install()
    from bank98 import checkenv,HERE,project,savejson,digest,loadq,derive,info
    checkenv()
    if not cpu:
        import accel144,coset144,fast144
        accel144.install();coset144.install();fast144.install()
    else:
        import soft144
        soft144.install()
    raw,inp=eng.context()
    for name in (sys.argv[2:] or runs[shape]):
        path=HERE/'work'/shape/name
        path.mkdir(parents=True,exist_ok=True)
        if (path/'done.json').exists():continue
        if (HERE/'stop144').exists():break
        cfg=allarms()[name]
        cfg.update(source_run=shape,design=name,options='imp8,quad7',improve=8,quad=7,rounds=6,tries=1,steps=39)
        base=HERE/json.loads((HERE/'bases.json').read_text())[shape]['chosen']
        info('START',shape,name,time.time())
        if not (path/'config.json').exists():project(raw,path,base,cfg,6,1)
        else:
            cfg=json.loads((path/'config.json').read_text())
            assert cfg['initial']==digest(path/'projected.npz') and cfg['source']==digest(base)
        eng.stats('assigned '+name)
        from fit144 import runarm
        runarm(raw,inp,path,cfg)
        eng.stats('finished '+name)
 finally:
    if cpu:eng.stats('CPU search exited')
    else:eng.finish()
if __name__=='__main__':run()



