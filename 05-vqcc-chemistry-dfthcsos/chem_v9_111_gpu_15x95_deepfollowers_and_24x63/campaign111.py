# SPDX-License-Identifier: Apache-2.0
"""Bounded attempts on a saved projection. Verify every nonlinear endpoint."""
from descent import *
import remap
def qualify(p,source,name,n=6,suffix='projection',base='',eta=2.7e-6,st=3):
    q,e,w,o,layout,omit,parts=opened(p,source,suffix)
    if base:q,e,w,o=read(base)
    x=re.rawmodel(e)
    check(q,layout,omit)
    log('run111',source=source,name=name,n=n,suffix=suffix,base=base,eta=eta,st=st)
    for it in range(n):
        H,err=coerror(p,q,w,o,e)
        b,a=improve1(q,e,H,parts,layout,seed=821+it,rounds=5 if it else 8)
        alpha=.095 if a>.028 else .045 if a>.023 else .017 if a>.0203 else .004 if a>.0197 else .0012
        if it%4==2:alpha*=.2
        q,num,d=block(p,q,e,w,o,layout,parts,alpha,it)
        check(q,layout,omit)
        if it in (2,6) and a>.020:
            y=co.tensor(co.decode(q[N:],e),w)
            o=co.absorb_one(x,y,w,o,co.decode(q[:N],e),cut=.0196)
            w,o=co.gap_retract(x,y,w,o)
        if it%3==2:
            log('jedit',name=name,i=it,n=num,d=d,alpha=alpha,prev=b*1000,one=a*1000,**re.screen(x,q,e,w,o))
        if Path('halt').exists():return
    y=co.tensor(co.decode(q[N:],e),w)
    w,o=co.gap_retract(x,y,w,o)
    w,o=rotate(w,o,120)
    last=None
    for j in range(st+1):
        H,err=coerror(p,q,w,o,e)
        improve1(q,e,H,parts,layout,seed=1904+11*j,rounds=7)
        H,err=coerror(p,q,w,o,e)
        q[:N],a=anneal(q[:N],e,H,mask(layout),991+j,n=90)
        m=audit_trial(name,x,q,w,o,layout,omit,str(j))
        if passed(m):return True
        if j==st or (j and m['e2_mHa']>21.0):break
        if j and m['lambda_eff']>46.94:eta*=1.6
        if j and m['lambda_eff']<46.927:eta*=.54
        if j and m['e1_mHa']>20.2:
            y=co.tensor(co.decode(q[N:],e),w)
            o=co.absorb_one(x,y,w,o,co.decode(q[:N],e),cut=.0197)
            w,o=co.gap_retract(x,y,w,o)
        w,o,st0=co.fit(x,q,w,o,[420,520,510,490][j],(14.,25.,30.,36.)[j],eta,.01985 if j else .01977)
        log('inner',name=name,j=j,**st0)
    return False
def main(p,args):
    for arg in args:
        items=arg.split(',')
        if items[0]=='project':
            remap.run_arm(p,items[1],items[2],int(items[3]),*[fn(x) for fn,x in zip([str,int,float,float,int,int,int],items[4:])])
        elif items[0]=='screen':
            tag,spec,seed=items[1:4]
            screen(p,tag,profile(p,'margin'),layout(spec),int(seed),steps=5500,one=.095,tries=3)
        else:
            qualify(p,*[fn(x) for fn,x in zip([str,str,int,str,str,float,int],items)])
        flush()
        assert peak()<850000000
        if Path('halt').exists():break
if __name__=='__main__':
    os.environ['COUPLED_GPU']='1'
    os.environ['BRANCH111']='1'
    start()
    try:remap.initialize();main(Problem(),sys.argv[1:])
    finally:finish()
