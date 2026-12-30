# SPDX-License-Identifier: Apache-2.0
"""Only public stage receipts and clean-room #76 sources. CPU only."""
from pathlib import Path
from collections import Counter,defaultdict
import zipfile,json,hashlib,io,csv,sys
ROOT=Path(__file__).resolve().parents[1]
LAB=ROOT.parent
OLD=LAB.parent/'dqi_astra76_grandfusion_q889'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def save(tag,body,**limits):
    f=ROOT/'receipts'/(tag+'.json')
    doc=dict(VERIFIED=body,PROJECTED=dict(build=False,net_saving=None,new_score=None,
        full_T=None,full_Q=None,official_run=False,upload=False,**limits))
    b=json.dumps(doc,ensure_ascii=False,indent=2,allow_nan=False)
    if '--fast' in sys.argv:return
    if '--replay' in sys.argv:assert read(f)==json.loads(b)
    else:f.write_text(b+'\n',encoding='utf8')
    print('VERIFIED',tag,sha(f),flush=True)
def ledger():
    h=OLD/'evidence.zip'
    chk={s.split()[1]:s.split()[0].lower() for s in (OLD/'SHA256SUMS.txt').read_text(encoding='utf-8-sig').splitlines()}
    assert sha(h)==chk[h.name]
    with zipfile.ZipFile(h) as z:
        def pull(k):return z.read('isolated/receipts/accounting/'+k+'.csv').decode().splitlines()
        lines=list(csv.DictReader(pull('charge_paths')))
        return [(v['stage'],int(v['charged_static']),v['source_path'].split(' > '),v['attribution']) for v in lines]
def raw():
    _=ledger()
    with zipfile.ZipFile(OLD/'evidence.zip') as z:
        def pull(k):return json.loads(z.read('isolated/stack/'+k+'.json'))
        return tuple(pull(k) for k in ('multipliers','terms_used','fusion_counts','jet','google_terms','path_order','stages'))
def mul(a,b,n=12):
    v=0
    for _ in range(n):
        if b&1:v^=a
        a=(a<<1)^(0x1053 if a&2048 else 0)
        b>>=1
    return v
def count():
    m,d,c,j,g,p,s=raw()
    doc=read(OLD/'RESULTS.json')
    assert all(v['peak']<=889 for v in s) and len(p)==doc['raw_T']
    assert doc['Q']==889 and doc['official']['verified_shots']==307200
    assert len(g)==42 and all(u==v for u,v,w in g)
    for i in range(12):
        for k in range(12):
            z=0
            for u,v,w in g:
                if u>>i&v>>k&1:z^=w
            assert z==mul(1<<i,1<<k)
    rows=ledger()
    raw12=Counter();consumer=Counter()
    for k,n in m.items():
        w=k.split()
        assert w[1:5]==['active','12','12','12']
        raw12[w[0]]+=n
        consumer[w[5]]+=n
    assert raw12.total()==sum(m.values())==d['google_products']==2946
    assert sum(t for _,t,_,_ in rows)==doc['static_T']==325796
    m24=Counter();s3=Counter()
    for stage,t,path,attr in rows:
        if stage in ('converter','converter_return'):s3[stage]+=t
        if len(path)>=3 and path[-3]=='modular_quadratic_direct.py:47/product':
            assert t%99==0
            m24[stage]+=t//99
    assert m24.total()==509
    # The seven lower trace calls are raw two-word products billed to 42.
    removed=sum(n for k,n in m.items() if k.startswith('converter ') and '/top_trace' in k)
    assert removed==14
    assert j['savings']=={'terminal':42,'converter':273}
    assert [int(r[2]) for r in j['bindings']]==[-1,1,2,3,4,5,6,7]
    assert 7*(2*42+153+99-3*99)==273
    adj=raw12.copy()
    adj['terminal']-=1;adj['converter']-=removed
    adj24=m24.copy();adj24['converter']+=14
    assert adj.total()==2931 and adj24.total()==523
    assert [s3['converter'],s3['converter_return']]==[41921,47038]
    price=doc['official_mean_score']/doc['official_mean_T']
    def estimate(a,b):
        saved=(42-a)*adj.total()+(99-b)*adj24.total()
        return dict(rank12=a,rank24=b,static_difference=saved,score_B_if_all_charged=(doc['official_mean_score']-price*saved)/1e9)
    pin=['instrumentation.py','jet_macros.py','apply_jet.py','s1_dual.py','polarized_gf16_kernels.py']
    return dict(raw12=raw12,raw24=m24,records=len(m),native=consumer,
        after_jets12=adj,after_jets24=adj24,active_before_jet12=raw12.total(),active_after_jet12=adj.total(),
        active_before_jet24=m24.total(),active_after_jet24=adj24.total(),basis_pairs=144,stage_totals=s3,savings=j['savings'],
        SHA256={q:sha(LAB/'source76'/q) for q in pin}|{'evidence.zip':sha(OLD/'evidence.zip')}),dict(
         hypotheses=[estimate(t,99) for t in (42,41,40,39,38,37,36,35,34,33,32)]+[estimate(42,98),estimate(40,98),estimate(40,97)],
         scope='Isolated call-site census. Only default GF4096 products and ordinary GF24 products. Each substitution assumed one charged T per saved gate. Fixed masks, width and cache reuse. Compiler rematching or new random samples can change this.')
if __name__=='__main__':
    data,hyp=count()
    print('VERIFIED',data)
    print('PROJECTED',hyp['hypotheses'][:4])
    save('census',data,**hyp)
