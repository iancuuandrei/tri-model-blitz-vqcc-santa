# SPDX-License-Identifier: Apache-2.0
"""Independent end-to-end audit. Recompute the primal, dual and native phase stream.
Neither saved coefficient arrays nor LP solver calls are used for certificate checks."""
from common import *
from fractions import Fraction as F
from bus import express
from cube_base import variant
from words import main,offset,adjust_pre_div2
from dlast import route
from angles import solve
from angle_lp import subset_sum
import zipfile,itertools,statistics
R=BASE/'receipts'
def rd(f):return json.loads(Path(f).read_text(encoding='utf-8-sig'))
def receipt(s):return rd(R/(s+'.json'))
def features(x,h,taps,shorter=False,j16=False,alias=False):
    k,q,p,old_d,_=adjust_pre_div2(x)
    if j16:
        from numeric import M
        from norm_root import SMALL_N
        xx=x.copy()
        for i,z in enumerate(SMALL_N,1):xx[x==i]=z
        _,_,q0,delta=M.norm_root(xx)
        signs,v=M.div1(q0,delta,6)
        root=(q0<<7)+sum((1-signs[j])<<(7-j) for j in range(1,8))
        D=-((root>>6)&1)*64+(~root&63)
        v+=((signs[6]^signs[4])<<1)+(signs[6]^signs[5])
        for j in range(7,18):
            pos=j-4
            s=(v<0).astype(I)
            r1=(root>>(pos-1))&1
            r2=(root>>(pos-2))&1
            c=r1 if j>=16 else np.where(s==signs[6],r2,r1)
            v=M._wrap(v+(s*2-1)*((root>>pos)+c),20-j)
            D=2*D+(v<0)
        D^=np.maximum(k-7,0)
        if alias:q=q0
        else:D[x==4]=old_d[x==4]
        p=M.quotient(M.div2(q,D)[0])[1]
    u=2*p+h[(p>>7)+2048]
    s=express(np.rec.fromarrays([q,u,k],names='q,U,k'),taps)
    if shorter:
        from mux4lp import main4
        y,_=main4(q,u^s)
    else:
        y,_=main(q,u^s)
    w=route(y,k).astype(U)
    eighth=offset(x)
    if alias:
        # Independent check uses the exact address list instead of the two router expressions.
        eighth[x==4]=0
        w[((x==4)|(x==7)|(x==10))]^=np.uint64(2048)
    e=((w<<28)+(eighth.astype(U)<<61)-refs()[x-1,0]).view(I)
    return w,e,refs()[x-1,1].view(I)
def basis(name):
    settings=receipt(name+'_basis')
    model=settings['model'];shorter=settings.get('round4',False)
    fit=model['fit'];h=variant(6);taps=model['taps']
    def data(rows):
        x=np.array([xx for xx,_ in rows],I)
        sign=np.array([i for _,i in rows],I)
        assert np.all(abs(sign)==1)
        w,e,tol=features(x,h,taps,shorter,settings.get('div1_j16',False),bool(settings.get('alias11')))
        a=((w[:,None]>>np.arange(33,dtype=U))&1).astype(I)
        return np.column_stack((sign[:,None]*a,np.ones(len(x),I))),tol-sign*e
    A,b=data(fit['support'])
    v=solve(A,b)
    bound=F(fit['bound'])
    assert bound==v[-1] and [round(z) for z in v[:-1]]==fit['mods']
    A,b=data([(x,s) for x,s,_ in fit['dual']])
    lam=[F(a) for x,s,a in fit['dual']]
    assert all(z>0 for z in lam) and sum(lam)==1
    assert [sum(p*int(a) for a,p in zip(c,lam)) for c in A.T]==[0]*33+[1]
    assert sum(x*int(y) for x,y in zip(lam,b))==bound
    d=np.array(fit['mods'],I)
    dev=[x-int(y) for x,y in zip(v,d)]
    rad=sum(map(abs,dev))
    reach=math.ceil(bound+rad)
    check=Check();n_exact=0;worst=bound+100
    def phase(x):
        w,e,tol=features(x,h,taps,shorter,settings.get('div1_j16',False),bool(settings.get('alias11')))
        e=e+subset_sum(w,d)
        return refs()[x-1,0]+e.astype(U)
    for x in chunks():
        w,e,tol=features(x,h,taps,shorter,settings.get('div1_j16',False),bool(settings.get('alias11')))
        ec=e+subset_sum(w,d)
        check.update(x,refs()[x-1,0]+ec.astype(U))
        # All rows beyond this threshold satisfy the rational primal by the triangle inequality.
        for j in np.flatnonzero(tol-np.abs(ec)<=reach):
            exact=F(int(ec[j]))+sum(v for b,v in enumerate(dev) if int(w[j])>>b&1)
            worst=min(worst,int(tol[j])-abs(exact));n_exact+=1
    assert worst==bound,(worst,bound)
    c=check.result(33,1)
    assert c['min_margin']==fit['min_margin'] and not c['failures']
    audit=dict(support_rows=len(fit['support']),positive_dual_rows=len(lam),basis=name+'_basis.json',
               rational_optimum=str(bound),optimal_dual=True,feasible_primal=True,all_x=N,
               rounding_l1=str(rad),integer_margin=c['min_margin'],rational_rows=n_exact,
               integer_optimality_gap_upper=math.floor(bound)-c['min_margin'],phase=c,number_of_taps=len(taps))
    return audit,phase
def run():
    pub=receipt('published');name=pub['name'];K=BASE/'invsqrt.kmb';Z=BASE/'source.zip'
    digest=sha(K);assert sha(Z)==pub['source_sha256'] and digest==pub['binary_sha256']==pub['clean_output_sha256']
    with zipfile.ZipFile(Z) as z:
        assert z.testzip() is None
        assert not any(n.lower().endswith(('.kmx','.kmb','.pyd','.so','.pyc','.exe')) for n in z.namelist())
    works=BASE/'work';out=works/name/'output'
    parts={s:rd(out/(s+'.json')) for s in ('build','cost_proof','stages','measurement_proof','domain','affine_proof','edges')}
    kmx=parts['build']['kmx_sha256']
    for p in parts.values():
        assert p.get('kmb_sha256',digest)==digest and p.get('kmx_sha256',kmx)==kmx
    for p in ('clean_','cleanlinux_'):
        f=works/(p+name)/'output'/'invsqrt.kmb'
        if f.exists():assert sha(f)==digest
    log=works/('cleanlinux_'+name)/'linux_roundtrip.log'
    a,b=log.read_text().split('\n',1);lin=json.loads(a)
    assert lin['kmb_sha256']==digest and lin['bytes']==K.stat().st_size
    q=receipt('vqk_'+name)
    assert q['status']=='PASS' and q['verified_shots']==N and q['failed_shots']==0 and q['circuit_sha256']==digest
    assert all(v==q[k] for k,v in json.loads(b).items() if k!='run')
    assert sha(OFF)==receipt('reference')['verifier']
    assert sha(BASE/'scratch/targets.u64')==receipt('reference')['targets']
    samples=[]
    for salt in ('default','astra_sub55k_A','astra_sub55k_B'):
        s=f'official_{name}_{salt}'
        hashes=[v.split()[0] for v in (R/(s+'_sha256.txt')).read_text().splitlines() if v]
        assert hashes==[digest,sha(OFF)]
        a=receipt(s)
        assert a['verified_shots']==64*N and a['status']=='PASS' and a['circuit_sha256']==digest
        assert all(q[k]==a[k] for k in ('rotation_count','t_count','reaction_depth','num_ops','rotation_eps','max_toffoli_count','num_qubits','worst_error_over_tolerance','worst_x'))
        timing=(R/(s+'_time.txt')).read_text()
        assert '--max-workers 2' in timing and 'Exit status: 0' in timing
        rss=int(timing.split('Maximum resident set size (kbytes):')[1].split()[0])*1024
        assert rss<500000000
        samples.append(dict(salt=salt,score=a['score'],mean_products=a['toffoli_count'],shots=a['verified_shots'],peak_bytes=rss))
    d=parts['domain'];assert d['input_restored'] and d['scratch_clean'] and d['rows']==N
    assert d['mask_mismatches']==d['phase_mismatches']==d['carry_mismatches']==0
    p=parts['measurement_proof'];assert len(p['scenarios'])==8
    assert {tuple(v['forced'].values()) for v in p['scenarios']}==set(itertools.product([0,1],repeat=3))
    for y in p['scenarios']:
        g=y['proof'];assert g['residual_signs']==0 and g['input_restored'] and g['scratch_clean'] and g['domain']==N
    c=parts['cost_proof'];raw=c['products_by_probability']
    amt=sum(F(a)*b for a,b in raw.items());assert amt==c['expected'] and sum(raw.values())==c['static']
    assert sum(x['expected'] for x in parts['stages']['stages'])==amt
    assert abs((float(amt)+price(d['margin'],33,1))*36-c['analytical_score'])<1e-8
    audit,expected=basis(name)
    print('Primal and dual',audit,flush=True)
    nat=native(K.read_bytes(),seed=2131305,n=16384,expected=expected)
    assert nat['phase_sha256']==audit['phase']['phase_sha256'] and nat['status']=='PASS'
    assert nat['min_margin']==q['min_margin_units']==d['margin'] and nat['sha256']==digest
    write('audit_'+name,dict(published=pub,source_bytes=Z.stat().st_size,linux=lin,official=samples,
          mean_score=statistics.mean(r['score'] for r in samples),official_shots=3*64*N,
          windows_native=nat,lp=audit,proof_sha256={k:sha(out/(k+'.json')) for k in parts},
          stage_sum=str(amt),all_assertions='PASS'))
if __name__=='__main__':run()
