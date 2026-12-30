"""Folded parity models. No KMB is inferred from this screen."""
import fit
from fit import *
def fold(p,style):
    h,b,alpha=map(int,style)
    s=19-h
    a=2*(p>>s)+1
    v=2*((p>>b)&((1<<(s-b))-1))+1-(1<<(s-b))
    # A=a*2^(s-1), B=v*2^(b-1). Exact integer numerator over 2^19.
    t=(1<<19)+(3*a*a<<(2*s-9))+(5*a*a*a<<(3*s-36))+(3*a*v<<(s+b-8))
    # Constant shift alpha/4 in place of omitted quadratic residual.
    t+=alpha<<17
    r=(p>>b)&1
    return 2*p+2*((t+(1<<19)-(r<<19))>>20)+r
def care(p,u,b):
    C=(u>>(b+1))-(p>>b)
    folded=(u^(u>>20))
    z=np.zeros((1<<16,),np.int64)
    results={}
    for bits in (4,5,6,7,8,9):
        for lo in (1,2,3):
            sig=(((folded>>(19-bits))<<lo)|((u>>(b+1-lo))&((1<<lo)-1)))*2+(C&1)
            z.fill(0);np.bitwise_or.at(z,sig,1<<C)
            results['%s_%s'%(bits,lo)]=int(np.count_nonzero(z&(z-1)))
    return dict(cmin=int(C.min()),cmax=int(C.max()),care=results)
def run():
    import fit as ft; ft.corr=fold
    db=stored();out=[]
    for st in ['661','651','751','671','562','561','662','660']:
        w,e,bad,unique=evaluate(db,5,st)
        a=ft.fit(w,e,db['tol'])
        b=int(st[1]);p=np.arange(-262144,262144)
        u=fold(p,st)
        a.update(duplicate_u_all_codes=int(len(p)-len(np.unique(u))),**care(p,u,b))
        print(st,len(bad),unique,a['min_slack'],a['actual_failed'],a['charge'],a['duplicate_u_all_codes'],a['care']['6_1'],flush=True)
        out.append(dict(style=st,invalid_count=len(bad),invalid=bad[:8],**unique,**a))
        (ROOT/'fold.json').write_text(json.dumps(out,indent=2)+'\n')
        del w,e
if __name__=='__main__':run()

