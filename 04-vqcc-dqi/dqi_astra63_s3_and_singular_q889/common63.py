# SPDX-License-Identifier: Apache-2.0
"""Exact finite-field minor test for both classes of singularities, independent of the simulator."""
from minor63 import home,sys,read,json,M,v,d
import panels63 as pnl
import isolation63 as checker
def trailing(p):return M.trim(p)
def add(a,b):return trailing(M.padd(a,b))
def mul(a,b):return trailing(M.pmul(a,b))
def red(a,m):return trailing(M.pmod(a,m)) if a else []
def rank(cols):
    piv={}
    for c in cols:
        for i in sorted(piv):
            if c[i]: c=[x^M.mul(c[i],y) for x,y in zip(c,piv[i])]
        if any(c):
            j=next(j for j,x in enumerate(c)if x)
            piv[j]=[M.div(x,c[j]) for x in c]
    return len(piv)
def pencil(A,B,F,t):
    # Map (U,V) with deg U<t, deg V<=t to U A + V B mod F.
    cols=[];size=2*t+2
    for g,length in ((A,t),(B,t+1)):
        h=red(g,F)
        for k in range(length):
            cols.append(h+[0]*(size-len(h)))
            h=red([0]+h,F)
    return dict(shape=[size,2*t+1],rank=rank(cols))
def chain(A,B,mods,t):
    assert len(v.C.pgcd(A,B))==1
    before,now=A,B
    u0,v0=[1],[];u,vv=[],[1];H=[1]
    result=dict(A=A,B=B,steps=[])
    for j in range(t+1):
        m=mods[j]
        assert len(u)<=j and len(vv)<=j+1 and (u or vv)
        if j:
            assert mul(mods[j-1],add(mul(u,v0),mul(vv,u0)))==H
            assert len(u)==j or len(vv)==j+1
        assert mul(H,now)==add(mul(A,u),mul(B,vv))
        F=mul(H,m); num,den=red(before,m),red(now,m)
        info=pencil(A,B,F,j)
        assert info['rank']==2*j+int(bool(den)),(j,info,den)
        current=dict(j=j,delta=m[0],numerator=num,denominator=den,**info)
        result["steps"].append(current)
        if j==t or not den:
            assert j==t,(t,j)
            result.update(U=u,V=vv,M=F,pivot=den,rank=info['rank'],t=j)
            if not den:
                assert num and not red(add(mul(A,u),mul(B,vv)),F)
            break
        q=pnl.rat(before,now,m)
        z=pnl.div(add(before,mul(now,q)),m)
        if j==0:
            up,vp=[1],trailing(q)
        else:
            up=add(mul(mods[j-1],u0),mul(q,u))
            vp=add(mul(mods[j-1],v0),mul(q,vv))
        u0,u=u,up;v0,vv=vv,vp;before,now=now,z;H=F
    return result
def inputs(row,plan,chart,s3):
    d.order=plan
    if not s3:
        G=v.data8([None]+row['shifted'])[0]
        return [1],G,[v.C.q(a) for a in v.SLOT_NODE]
    D=checker.checked(row,chart)['Df']
    A=[M.sqrt(x) for x in D[1::2]]
    B=[M.sqrt(x) for x in D[::2]]
    B=add(B,M.pscale(A,M.div(B[-1],A[-1])))
    return A,B,[[m,1,1]for m in chart for _ in range(2)]
def main():
    ctrl=read('src/receipts/isolation63.json')
    b=read('sparse/receipts/isolation63.json')
    hd=read('hoist/receipts/isolation63.json')
    cs=read('src/tmp/controls.json')
    ex=read('chart/receipts/extra63.json')
    pd=read('pencil/receipts/isolation63.json')
    cd=read('chart/receipts/isolation63.json')
    ords=dict(old=(ctrl["control_order"],ctrl["control_places"]))
    for label,q in zip(['first','sparse','hoist','chart','pencil'],[ctrl,b,hd,cd,pd]):ords[label]=(q['proposed_order'],q['proposed_places'])
    rows=[]
    for r,t,s3,origin in ([(c,t,k,'old')for c,t,k in zip(cs,(14,28,6,9,18),(1,0,0,1,0))]+
                   [(c['case'],t,k,label)for c,t,k,label in zip(ex,(5,19,5,2,21,5),(1,0,0,1,0,0),('first','first','sparse','sparse','hoist','chart'))]):
        rec=dict(batch=r['batch'],lane=r['lane'],w=r['weight'],stage='S3' if s3 else 'S1',j=t,origin=origin)
        for tag in dict.fromkeys((origin,'hoist','chart','pencil')):
            rec[tag]=chain(*inputs(r,*ords[tag],s3),t)
            print(r['batch'],r['lane'],rec["stage"],tag,t,rec[tag]['rank'],'/',2*t+1,rec[tag]['pivot'])
        assert not rec[origin]['pivot'] and rec['pencil']['pivot']
        rows.append(rec)
    (home/'common63.json').write_text(json.dumps(rows,indent=2))
    more=[]
    for e,t,s3 in zip(read('pencil/receipts/extra63.json')[6:],(13,4,0),(0,1,1),strict=True):
        row=e['case']
        z=chain(*inputs(row,*ords['pencil'],s3),t)
        assert not z['pivot']
        more.append(dict(batch=row['batch'],lane=row['lane'],w=row['weight'],stage='S3' if s3 else 'S1',j=t,failure=z))
        print(row['batch'],row['lane'],more[-1]['stage'],'Pencil',t,z['rank'],'/',2*t+1)
    (home/'pencil_failures63.json').write_text(json.dumps(more,indent=2))
if __name__=="__main__":main()
