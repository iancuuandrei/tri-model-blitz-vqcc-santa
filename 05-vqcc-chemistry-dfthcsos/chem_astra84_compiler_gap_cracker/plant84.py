# SPDX-License-Identifier: Apache-2.0
"""Training fixture API. P is represented by 30-bit row masks in physical payload order."""
from campaign84 import *
from join84 import joint
def validate_training(x,y,rows,expected):
    """Check post-sign physical endpoints, including address 1472."""
    assert x.shape==y.shape==(1473,5) and np.max(x)<128 and np.max(y)<128
    assert np.array_equal(gd(x),gd(y))
    gg=gauge(x);assert len(lead._span(rows))==len(rows)==len(expected)
    h=np.arange(1473)//16
    for z in [x,y]:
        p=payload(z)
        for mask,v in zip(rows,expected):
            assert 0<mask<1<<30 and v<1<<93
            assert np.array_equal(np.bitwise_count(p&mask)&1,unpack(v,93)[h])
    cols=[(1<<93)-1]+[pack((np.arange(93)>>i)&1) for i in range(7)]+gg+list(expected)
    assert len(lead._span([v&((1<<92)-1) for v in cols]))==13+len(rows)
    return dict(high_rank=len(cols),quadratic_rank=len(lead._span(cols+[v&w for v,w in itertools.combinations(cols,2)])),
        m=invariants(x,y)['m'],checks=rows,truth=expected)
def run():
    data={}
    for m in (16,18,20,22,24):
        x,y,c=planted(m)
        u=[mask for _,mask in c];high=[pack((np.bitwise_count(payload(x)[::16]&mask)&1)) for mask in u]
        data[m]=validate_training(x,y,u,high)
        assert data[m]['m']==m
        if m<20:continue
        path=f'runs/plant_{m}_final_planes.json'
        if m==24:p=joint(x,y)
        else:p=read(f'runs/plant_{m}_555_planes.json')
        C=G555[-1]
        A,idx,fan=coeffs(x,y)
        for trial in range(250):
            if trial:
                dt=12 if m>20 else 8
                pairs,info=solve84(A[:,C],[dt,dt-2],trial+8477,8,2)
                if info['codim']!=dt:continue
                p[2]=dict(info,cols=C,pairs=[(xor(fan,v),a,b,f,g) for v,a,b,f,g in pairs])
            cand=[(sum(bool(((q[1]|q[2])>>j)&1) for q in p[2]['pairs']),j) for j in range(5)]
            n,j=min(cand)
            if n<=38:break
        else:raise ValueError(m)
        p[2]['late']=j;save(path,p)
        for checks in [[],c]:
            tag=f'plant_{m}_final_{len(checks)}'
            for seed in range(84,101):
                raw,st=assemble(x,y,p,1,seed,True,checks,label='M16_matched_delayed')
                if st['hi']==80-len(checks):break
            record(tag,raw,st,x,y,dict(m=m,r=30-m,source='synthetic',enabled=len(checks)))
    save('training_contract.json',data);print(rss())
if __name__=='__main__':run()
