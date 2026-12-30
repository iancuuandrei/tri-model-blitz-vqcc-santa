# SPDX-License-Identifier: Apache-2.0
"""Exact SpinFreeData_V1 at J=5 and legal-row mixed ranks for two address splits."""
from resources import np,cp,COST_PIN,VERIFY_PIN,digest,math,sys,HERE,csv_file,json
from pathlib import Path
from readback import check,load,encode
from working_set import limit_rss,peak_rss

def cost(shape,lam):
    r,b,c=shape
    A=76+r*b
    assert 1024<A<=1473
    model=cp.SpinFreeData_V1(R=r,B=b,C=c,N=76,chi=10,beta=7)
    o=model.outer_state_prep_qubit_cost(); i=model.inner_state_prep_qubit_cost()
    outer,inner,givens=map(int,(model.outer_state_prep(), model.inner_state_prep(),model.givens_rotations()))
    persistent=int(o['persistent']+i['persistent'])
    temp=max(int(o['temporary']),int(i['temporary']))
    T=outer+inner+givens
    Q=persistent+35+max(temp,128-11-35)
    row=dict(R=r,B=b,C=c,A=A,X_o=76+r*c,H8=(A+6)//8,H16=(A+14)//16,
        RB2=r*b*b,J=5,brot=7,chi=10,Q=Q,T_outer=outer,T_inner=inner,T_givens=givens,T_nonloader=T,
        lambda_eff=lam,model_hash=COST_PIN,verifier_hash=VERIFY_PIN)
    for target in (277.67778449685115,250,240,220):
        row['ccx_max_sub_'+str(target)]=math.ceil((target*1e6/(lam*Q)-T)/2)-1
    return row

def pivots(bits):
    # Pack each column as an arbitrarily large integer, reducing over GF(2).
    base={}; chosen=[]; expand=[]
    for j,c in enumerate(np.packbits(bits,axis=0,bitorder='little').T):
        v=int.from_bytes(c.tobytes(),'little');tag=0
        while v:
            lead=v.bit_length()
            if lead in base:
                val,t=base[lead];v^=val;tag^=t
            else:
                bit=1<<len(chosen)
                base[lead]=v,tag^bit;chosen.append(j);tag=bit;break
        expand.append(tag)
    return chosen,expand

def mixed(x,m):
    a=np.arange(len(x))
    return x^x[a//m*m]^x[a%m]^x[:1]

def payload(q):
    assert q.ndim==2 and q.shape[1]==75 and np.all(q>>6==(q>>5)&1)
    return ((q.reshape(len(q),15,5,1)>>np.arange(6,dtype=np.uint8))&1).reshape(len(q),15,30)

def batches(q,m):
    x=payload(q)
    d=x.copy();d[:,1:]^=x[:,:-1]
    result=[]
    for k in range(15):
        delta=mixed(d[:,k],m)
        kept,fan=pivots(delta)
        predicted=np.zeros_like(d[:,k])
        for j,mask in enumerate(fan):
            for i,col in enumerate(kept):
                if mask>>i&1: predicted[:,j]^=d[:,k,col]
        pure=d[:,k]^predicted
        assert not mixed(pure,m).any()
        a=np.arange(len(q))
        G=pure[::m]
        L=pure[:m]^pure[0]
        pred=predicted^G[a//m]^L[a%m]
        prev=x[:,k-1] if k else np.zeros_like(pred)
        assert np.array_equal(prev^pred,x[:,k]) and np.array_equal(x[:,k]^pred,prev)
        pad=np.zeros((((len(d)+m-1)//m)*m,30),dtype='u1')
        pad[:len(d)]=delta
        high=pivots(pad.reshape(-1,m*30).T)[0]
        result.append(dict(k=k,m=len(kept),checks=30-len(kept),high_rank=len(high),
            follower=bool(k>0 and len(kept)<=24),kept=kept,fan=fan,
            G=[int(x) for x in G.astype('u4')@(1<<np.arange(30))],
            L=[int(x) for x in L.astype('u4')@(1<<np.arange(30))]))
    return result

def physical_mixed(q,m):
    bits=((q.reshape(len(q),15,5,1)>>np.arange(7,dtype=np.uint8))&1).reshape(len(q),15,35)
    d=bits.copy()
    d[:,1:]^=bits[:,:-1]
    return [len(pivots(mixed(d[:,k],m))[0]) for k in range(15)]

def analyze(path,audit,schedule=None):
    assert digest(path)==audit['archive_sha256']
    with np.load(path,allow_pickle=False) as z:
        q=z['angle_words'];shape=z['W'].shape;edges=z['tree_edges']
        if not audit['canonical']:
            from gauge import gauge
            q=gauge(q,z['tree_edges'])[0]
    lam=audit['official']['lambda_eff']
    row=cost(shape,lam)
    row.update(sha256=digest(path),strict=audit['gate'],canonicalized_for_ranks=not audit['canonical'])
    maps={}
    for m in (8,16):
        out=batches(q,m)
        maps[str(m)]=out
        row[f'm{m}']=[v['m'] for v in out]
        if m==16:
            row['followers']=[v['k'] for v in out if v['follower']]
    if schedule:
        assert schedule['sha256']==digest(path) and schedule['complete'] and len(schedule['batches'])==15
        ccx=schedule['total']
        row['ccx_3plus8']=ccx
        row['score_3plus8']=lam*row['Q']*(row['T_nonloader']+2*ccx)
        row['qualified_score']=False
        from schedule import plant_sign_gauge
        transplanted,_=plant_sign_gauge(q,edges,5,schedule['gauge'])
        row['planted_m16']=physical_mixed(transplanted,16)
        row['planted_m8']=physical_mixed(transplanted,8)
        row['surviving_followers']=[k for k in row['followers'] if row['planted_m16'][k]<=24]
        row['replacement_count_range']={}
        # These are the supplied per-follower price hypotheses. The schedule for
        # the remaining batches remains fixed in this sensitivity calculation.
        for price in (185,205):
            projected=ccx+sum(price-schedule['batches'][k]['ccx'] for k in row['surviving_followers'])
            row['replacement_count_range'][str(price)]=dict(ccx=projected,
                conditional_score=lam*row['Q']*(row['T_nonloader']+2*projected))
    # During a re-audit, verify existing projections without replacing them.
    for suffix,data in [('.fans.json',maps),('.cost.json',row)]:
        out=path.with_suffix(suffix)
        if out.exists():
            assert json.loads(out.read_text())==data, (path,suffix)
        else:
            body=json.dumps(data,indent=2) if data is row else json.dumps(data,separators=(',',':'))
            with out.open('x') as stream: stream.write(body+'\n')
    return row

def screen():
    rows=[cost(v,46.935) for v in [(14,95,31),(11,111,37),(13,95,32),(22,63,24),(11,127,37)]]
    assert [(r['Q'],r['T_nonloader']) for r in rows]==[(405,5744),(405,6000),(405,5621),(390,5245),(405,6439)]
    csv_file(HERE/'shapes.csv',rows)
    return rows

if __name__=='__main__':
    limit_rss(560)
    screen()
    if sys.argv[1:]:
        data=load()
        for arg in sys.argv[1:]:
            path=Path(arg).resolve()
            assert path.is_relative_to(HERE)
            rec=check(data,path)
            if path.name.startswith('submission_'): assert rec['gate'] and rec['canonical']
            path.with_suffix('.official.json').write_text(encode(rec)+'\n')
            sch=path.with_suffix('.schedule.json')
            print(analyze(path,rec,json.loads(sch.read_text()) if sch.exists() else None))
    assert "torch" not in sys.modules
    print('peak RSS',peak_rss())
