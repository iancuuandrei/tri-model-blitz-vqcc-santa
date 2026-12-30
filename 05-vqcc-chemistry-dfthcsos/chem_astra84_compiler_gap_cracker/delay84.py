# SPDX-License-Identifier: Apache-2.0
from join84 import *
def try_delay(case,k,x,y,base,tag):
    p=read('runs/'+base+'_planes.json')
    A,idx,fan=coeffs(x,y);m=len(idx)
    toggle=case=='f10';want=91 if toggle else 81
    C=G555[-1]
    for trial in range(300):
        if trial:
            pairs,info=solve84(A[:,C],[12 if m==24 else 13,10 if m==24 else 11],trial+8477,8,2)
            if info['codim']!=(12 if m==24 else 13):continue
            p[2]=dict(info,cols=C,pairs=[(xor(fan,v),a,b,f,g) for v,a,b,f,g in pairs],basis_weights=[v.bit_count() for v,_,_,_,_ in pairs])
        pp=p[2]['pairs']
        for j in range(5):
            n=sum(bool(((q[1]|q[2])>>j)&1) for q in pp)
            if 2*n+13+5*toggle>90:continue
            p[2]['late']=j
            for seed in range(84,101):
                raw,st=assemble(x,y,p,k,seed,'toggle' if toggle else True,label='late_fifth')
                if st['hi']>=want:continue
                print('chosen',case,k,j,n,trial,seed,flush=True)
                save('runs/'+tag+'_planes.json',p)
                return record(tag,raw,st,x,y,dict(m=m,mixed_converted=5*toggle,trial=trial))
    raise ValueError((case,k))
def run():
    for case in ['77','f10']:
        y,r=table(case);ks=[14,12] if case=='77' else r['followers']
        for k in ks:
            base=f'three_77_{k}' if case=='77' else f'join_f10_{k}'
            tag=f'late_{case}_{k}'
            if Path('runs/'+tag+'.json').exists():continue
            try_delay(case,k,*ends(y,k),base,tag)
    print(rss())
if __name__=='__main__':run()

