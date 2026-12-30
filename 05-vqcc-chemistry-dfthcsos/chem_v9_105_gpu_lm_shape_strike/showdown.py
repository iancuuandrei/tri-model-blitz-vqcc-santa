# SPDX-License-Identifier: Apache-2.0
"""C+4 warmup, PSD shrink, signed continuation, global LM, gated extensions."""
from campaign import fit,shrink,bestfit
from continuation import *
from seeds import initialize
SCOUTS=[(16,79,27),(13,95,33),(24,63,24),(20,63,26)]
def key(shape):return '_'.join(map(str,shape))
def scratch(tag,u,w):
    folder=ROOT/'restart'
    folder.mkdir(exist_ok=True)
    file=folder/(tag+'.npz')
    np.savez(file,u=u,w=w)
    log('restart',tag=tag,sha256=sha(file))
def restart(tag):
    with np.load(ROOT/'restart'/(tag+'.npz')) as z:
        return z['u'],z['w']
def stage(p,shape,seconds=810):
    r,b,c=shape
    name=key(shape)
    begin=clock()
    log('screen',shape=list(shape),budget=seconds)
    def duration(fraction):return max(2,seconds*fraction-(clock()-begin))
    u,w=initialize(p,r,b,c+4)
    flush()
    scratch(name+'_initial',u,w)
    u,w=continuation(p,u,w,duration(.20),name+'_positive',cone=True,limit=9000)
    scratch(name+'_positive',u,w)
    u,w=continuation(p,u,w,duration(.34),name+'_over',beta=6e-6,eps=1.e-4)
    scratch(name+'_over',u,w)
    w=shrink(p,u,w,c,rounds=10)
    p.snap(u,w,name+'_truncate')
    u,w=continuation(p,u,w,duration(.57),name+'_recover',beta=5.e-6,eps=1.e-4)
    p.snap(u,w,name+'_recover')
    u,w=fit(p,u,w,name+'_lm',duration(.79),[(.3,3e-6,1.8e-4,96),(1.,1.e-6,1.e-4,152)],interval=72)
    flush()
    u,w=continuation(p,u,w,duration(.94),name+'_signed',beta=1.e-6,eps=7.e-5)
    p.snap(u,w,name+'_signed')
    u,w=fit(p,u,w,name+'_polish',duration(1.),[(1.,1.e-6,8e-5,196)])
    flush()
    log('screen_end',shape=list(shape),wall=clock()-begin)
def extra22(p):
    u,w=bestfit(24,63,24)
    w=shrink(p,u,w,22,rounds=10)
    p.snap(u,w,'drop22')
    u,w=continuation(p,u,w,118,'recover22',beta=3.e-6)
    p.snap(u,w,'recover22')
    fit(p,u,w,'lm22',98,[(1.,1e-6,1e-4,144)])
def push(p,shape,seconds=1040):
    name=key(shape)
    u,w=bestfit(*shape)
    log('extension',shape=list(shape),budget=seconds)
    w=shrink(p,u,w,w.shape[2],rounds=5,blend=.18)
    u,w=continuation(p,u,w,seconds*.44,name+'_long',beta=1.e-6,eps=8e-5)
    p.snap(u,w,name+'_long')
    u,w=fit(p,u,w,name+'_longlm',seconds*.24,[(1.,1e-6,8e-5,224)])
    flush()
    # Spend the remaining normalization margin. Restore the best within cap.
    for j,beta in enumerate((3e-7,1.e-7)):
        u,w=continuation(p,u,w,seconds*.10,name+'_margin'+str(j),beta=beta,eps=6.e-5)
        v=p.snap(u,w,name+'_margin'+str(j))
        if v['lambda_eff']>=47.:
            beta*=2.0
            u,w=bestfit(*shape)
            break
    fit(p,u,w,name+'_marginLM',seconds*.12,[(1.,beta,5e-5,180)])
def probe(p):
    u,w=bestfit(9,127,48)
    u,w=continuation(p,u,w,10,'positive_probe',cone=True,limit=80)
    u,w=continuation(p,u,w,14,'signed_probe',limit=450)
    u,w=bestfit(9,127,48)
    u,w=fit(p,u,w,'margin48',102,[(.62,3.8e-7,7e-5,190),(1.,2.8e-7,6e-5,208)],interval=35)
    flush()
    u,w=bestfit(9,127,46)
    fit(p,u,w,'margin46',41,[(1.,5.e-7,7e-5,190)])
    for c in (45,44):
        flush()
        name=f'9_127_{c}_high'
        with np.load(Path('checkpoints')/(name+'.fit.npz')) as z:
            u,w=z['u'],z['w']
        fit(p,u,w,'repair'+str(c),60,[(.57,5.e-7,7.e-5,164),(1.,4.e-7,7.e-5,192)],interval=32)
def main():
    p=Problem()
    for arg in sys.argv[1:]:
        if arg=='probe':probe(p)
        elif arg=='tail13':
            u,w=bestfit(13,95,33)
            lm=LM(p,u,w)
            lm.test()
            del lm
            flush()
            u,w=continuation(p,u,w,151,'13_95_33_signed',beta=1.e-6,eps=7.e-5)
            p.snap(u,w,'13_95_33_signed')
            fit(p,u,w,'13_95_33_polish',50,[(1.,1.e-6,8e-5,196)])
        elif arg=='22':extra22(p)
        elif arg.startswith('push'):
            shape=tuple(map(int,arg[4:].split('_')))
            push(p,shape)
        else:
            shape=next(z for z in SCOUTS if z[0]==int(arg))
            stage(p,shape)
        flush()
if __name__=='__main__':
    start()
    try:main()
    finally:finish()



