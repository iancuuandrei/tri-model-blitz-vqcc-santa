# SPDX-License-Identifier: Apache-2.0
"""Search a set of terminal and regular tradeoffs under the same gates."""
from campaign111 import *
from audit111 import proof
def compare(p,names,choice=2):
    vals=[]
    for tag in names:
        q,e,w,o,layout,omit,parts=opened(p,tag)
        r=re.rawmodel(e)
        y=co.tensor(co.decode(q[N:],e),w)
        H=r.base-full(o.ravel()@y)
        cost=ev1(q[:N],e,H)[0]
        _,a=improve1(q,e,H,parts,layout,rounds=3)
        m=re.screen(r,q,e,w,o)
        loss=m['e2_mHa']**2+.023*max(0,m['e1_mHa']**2-20**2)
        vals.append((loss,tag))
        log('screen111',name=tag,loss=loss,**m)
        del parts
    log('tradeoff',data=sorted(vals))
    for _,tag in sorted(vals)[:choice]:
        if qualify(p,tag,'fit_'+tag,7,st=3):break
        if Path('halt').exists():return
def series(p,tag,spec,seed,attempts,choice=2):
    term=spec.endswith('14-16')
    data=profile(p,'margin')
    names=[]
    for i in range(attempts):
        name=tag+'_'+str(i)
        s=seed+87*i
        if term:
            remap.run_arm(p,name,spec,s,'margin',6800,[.048,.095,.025,.065][i%4],[.57,.96,.8,1.3][i%4],7,2,6)
        else:
            screen(p,name,data,layout(spec),s,True,5400,[.06,.12,.04,.16][i%4],1.,2,7)
        names.append(name)
        flush()
        if Path('halt').exists():return
    compare(p,names,choice)
def grants(p):
    for tag,spec,seed,times,count in [
        ('one20','12-20+14-16',8416,4,2),
        ('one24','12-24+14-16',7510,4,2),
        ('tail7','4-28+5-28+7-28+8-28+10-28+12-26+14-16',5411,4,2),
        ('mixed7','4-28+5-28+7-26+8-26+10-24+12-24+14-20',8565,5,2),
        ('nested7','4-28+5-28+7-26+8-26+10-24+12-24+14-22',6214,5,2),
        ('pair20','8-20+10-20+12-20+14-20',8129,3,1),
        ('trio20','10-20+12-20+14-20',9837,4,2)
    ]:
        series(p,tag,spec,seed,times,count)
        if Path('halt').exists():return
if __name__=='__main__':
    os.environ['COUPLED_GPU']='1'
    os.environ['BRANCH111']='1'
    start()
    try:remap.initialize();grants(Problem())
    finally:finish()
