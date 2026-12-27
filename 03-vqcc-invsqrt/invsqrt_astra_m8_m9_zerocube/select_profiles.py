# SPDX-License-Identifier: Apache-2.0
from sweep import *
def select(m,cr,rows,f1=None,f2=2,variant='',threshold=0):
    name=('cr' if cr else 'dd')+str(m)+variant
    start=time.time()
    print(name,'begin',flush=True)
    ch=Chart(m,cr,f1 or 5+cr,f2,4)
    best=None;key=threshold
    for L,g,off,mo,code in rows:
        code=[int(x) for x in code]
        ch.code(code)
        sp,H=poly(m,cr,L,g,off)
        ch.prepare(H,L,mode=mo)
        if ch.bady or ch.range[1]>=(1<<(26-m)) or ch.range[0]<-(1<<(26-m)):
            print('wrap',L,g,off,mo,code,ch.bady,ch.range,flush=True)
            continue
        r,ix=ch.fit(33,free=True)
        print(name,L,g,off,mo,code,sp['H'],quick(r),round(time.time()-start,1),flush=True)
        if r.get('margin',-1)<=key:continue
        results=[ch.opt(33),ch.opt(32,False)]
        good=[a for a in results if a.get('margin',-1)>0]
        if not good: continue
        a=min(good,key=lambda r:r['charge']);a['mode']=4
        sp.update(s=ch.spec,mode=mo,code=ch.codes,angles=a,lp=results,fields=census(ch),tag=name)
        print('fit',name,L,g,off,mo,sp['H'],[quick(r) for r in results],[r['conflicts'] for r in sp['fields'].values()],round(time.time()-start,2),flush=True)
        Path('analysis/'+name+'.json').write_text(json.dumps(sp,indent=2)+'\n')
        return True
    return False

primary={
(8,1):[(9,0,2,4,'0312'),(9,0,2,4,'0132'),(9,1,3,0,'0312'),(9,1,3,4,'0123'),(9,0,1,4,'0123'),(9,0,0,4,'0132'),(8,1,2,4,'0312')],
(8,0):[(9,0,-3,4,'0123'),(9,1,-6,4,'0123'),(9,1,-7,4,'0132'),(8,1,-9,4,'0132'),(8,1,-6,4,'0123'),(7,1,-6,4,'0123'),(7,1,-7,4,'0132')],
(9,0):[(8,1,3,0,'0132'),(9,1,3,0,'0132'),(8,1,4,4,'0123'),(8,0,1,4,'0123'),(8,0,2,0,'0123'),(8,1,3,4,'0123')],
(9,1):[(8,1,4,4,'0123'),(8,0,2,4,'0132'),(8,0,2,4,'0123'),(8,1,4,0,'0123'),(8,0,1,4,'0132')],
(10,0):[(8,0,2,0,'0132'),(9,0,2,0,'0132'),(8,0,2,0,'0123'),(8,1,3,0,'0123'),(8,0,2,4,'0132')],
(10,1):[(8,0,2,0,'0123'),(8,1,2,4,'0123'),(9,0,2,0,'0123'),(8,0,2,4,'0132'),(8,0,1,0,'0123')]
}
if __name__=='__main__':
    for s,rows in primary.items():
        try:select(*s,rows,variant='p')
        except Exception:
            import traceback; traceback.print_exc()
