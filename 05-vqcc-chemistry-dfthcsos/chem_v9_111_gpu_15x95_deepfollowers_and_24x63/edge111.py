# SPDX-License-Identifier: Apache-2.0
"""Spend remaining normalization margin along the W and offset Pareto front."""
from high111 import *
def polish(p,source,base,name):
    q,e,w,o,layout,omit,parts=opened(p,source)
    q,e,w,o=read(base)
    x=re.rawmodel(e)
    check(q,layout,omit)
    old=re.screen(x,q,e,w,o)
    log('polish',source=source,base=base,name=name,**old)
    for it in range(4):
        if it:
            q,num,gain=block(p,q,e,w,o,layout,parts,.0004,it)
            for c in parts:q,_=retag(p,q,e,w,o,c,1.14,7311+it)
            check(q,layout,omit)
            H,_=coerror(p,q,w,o,e)
            improve1(q,e,H,parts,layout,rounds=5)
        y=co.tensor(co.decode(q[N:],e),w)
        w,o=co.gap_retract(x,y,w,o)
        rec=re.screen(x,q,e,w,o)
        w0,o0=w,o
        w,o,st=co.fit(x,q,w,o,[460,340,355,440][it],22.,[1.65e-6,1.3e-6,2.1e-6,1.9e-6][it],.01990)
        H,err=coerror(p,q,w,o,e)
        if err>.01991:improve1(q,e,H,parts,layout,rounds=7)
        m=audit_trial(name,x,q,w,o,layout,omit,str(it))
        if passed(m):return True
        if m['lambda_eff']>46.94 and rec['lambda_eff']<=46.94 and min(m['e2_mHa'],rec['e2_mHa'])<19.964:
            step=0.;hi=1.;state=None
            for _ in range(9):
                f=.5*(step+hi)
                ww=w0+f*(w-w0);oo=o0+f*(o-o0)
                yy=co.tensor(co.decode(q[N:],e),ww)
                ww,oo=co.gap_retract(x,yy,ww,oo)
                r=re.screen(x,q,e,ww,oo)
                if r['lambda_eff']<=46.93998:step=f;state=ww,oo
                else:hi=f
            if state:
                w,o=state
                H,err=coerror(p,q,w,o,e)
                improve1(q,e,H,parts,layout,rounds=4)
                m=audit_trial(name,x,q,w,o,layout,omit,'edge'+str(it))
                if passed(m):return True
    return False
def main(p,args):
    for arg in args:
        polish(p,*arg.split(','))
        flush()
        if Path('halt').exists():return
if __name__=='__main__':
    os.environ['COUPLED_GPU']='1'
    os.environ['BRANCH111']='1'
    start()
    try:compiled();main(Problem(),sys.argv[1:])
    finally:finish()
