# SPDX-License-Identifier: Apache-2.0
"""Transcribe the actual arithmetic pipeline independently of gate scheduling."""
from arithmetic import *
from router import observable
from polynomial_dd import derive,values
from functools import lru_cache

def setup(m):
    if m==6:
        return dict(m=6,L=7,g=1,cb=8,off=6,neg=0,rule=0,f1=5,f2=2,off2=0,main=9,pre=0,code=[0,1,3,2],mid=10,change=[1,-1])
    if m==7:
        return dict(m=7,L=8,g=1,cb=6,off=-3,neg=1,rule=0,f1=5,f2=2,off2=0,main=9,pre=0,code=[0,1,3,2],mid=11,parity=1255)
    if m==71:
        return dict(m=7,L=7,g=2,cb=6,off=-1,neg=1,rule=0,f1=5,f2=1,off2=0,main=9,pre=0,code=[0,1,3,2],mid=10)
    if m==60:
        return dict(m=6,L=6,g=1,cb=8,off=1,neg=1,rule=0,f1=5,f2=2,off2=0,main=9,pre=0,code=[0,1,3,2],mid=10)
    raise ValueError(m)

@lru_cache(None)
def correction(m):
    row=setup(m)
    m=row['m']
    cfg=derive(m,row['L'],row['g'],row['cb'])
    cfg['bias']+=row['off']
    if 'change' in row:
        key,diff=row['change'];cfg['terms'][key]=cfg['terms'].get(key,0)+diff
    tab=values(cfg)
    if m==7:assert tab.min()>=-1024
    return cfg,tab

def words(x,tag):
    row=setup(tag)
    m=row["m"]
    k,d,a,p=front(x,m,row['f1'],row['f2'],inv=not row['neg'],off2=row['off2'],rule=row['rule'])
    cfg,table=correction(tag)
    code=np.array(row['code'])[np.maximum(0,k-7)]
    if row['pre']:p=p^code
    u=2*p+table[(p>>(cfg['L']-1))+len(table)//2]
    if 'parity' in row:u^=(np.bitwise_count((u>>cfg['L'])&row['parity'])&1).astype(np.int64)
    if not row['pre']:u=u^code
    assert u.max()<1<<(26-m) and u.min()>=-(1<<(26-m))
    y,r=main(d,m,u,row['main'])
    assert y.min()>=1<<25 and y.max()<1<<26
    return k,d>>1,p,u,y,r

def calibrate(m,path):
    from angles import lp
    path.parent.mkdir(parents=True,exist_ok=True)
    x=np.arange(1,N+1)
    target,tol=reference(x)
    k,q,p,u,y,r=words(x,m)
    w=observable(y,k)
    out=dict(design=setup(m),rows=len(x),implicit=top_check(2*q+1,y,setup(m)["m"]),fits={},
        ranges={name:[int(v.min()),int(v.max())] for name,v in zip(['P','U','Y'],[p,u,y])})
    print(m,out,flush=True)
    for bits in (33,32):
        fit=lp(w if bits==33 else w&~1,target,tol,bits)
        print(bits,fit['margin'],fit['charge'],flush=True)
        out['fits'][str(bits)]=fit
    out['choice']=str(min((v['charge'],v['bits']) for v in out['fits'].values() if v['margin']>0)[1])
    path.write_text(json.dumps(out,indent=2)+'\n')
    return out

@lru_cache(None)
def config(m):
    p=Path(f'tmp/calibrationB{m}.json')
    if not p.exists():o=calibrate(m,p)
    else:o=json.loads(p.read_text())
    assert o['design']==setup(m)
    return o['fits'][o['choice']]

if __name__=='__main__':
    import sys
    for m in map(int,sys.argv[1:]):calibrate(m,Path(f'tmp/calibrationB{m}.json'))
