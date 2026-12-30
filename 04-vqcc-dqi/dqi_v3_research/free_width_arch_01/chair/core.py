# SPDX-License-Identifier: Apache-2.0
"""Read only prior evidence and the native-scale interface, never the challenge binary."""
from pathlib import Path
import math, sys, os, json, hashlib, collections, csv, io, psutil, zipfile
import numpy as np
assert sys.flags.isolated and sys.dont_write_bytecode and os.getenv('CUDA_VISIBLE_DEVICES')==''
ROOT=Path(__file__).resolve().parents[1]
LAB=ROOT.parent;C1=LAB/'s3_chien_s2_council_01';R7=LAB/'pair_council_07'
ARC=LAB.parent/'dqi_astra76_grandfusion_q889'
R1=LAB/'council'/'chair'
sys.path[:0]=[str(R1),str(C1/'chair')]
import projective as p, stress
from projective import M,mul,S,I,L,E,places,divmod2
from stress import prod,plus,lift,poly
def read(path):return json.loads(Path(path).read_text(encoding="utf-8-sig"))
def sha(a):return hashlib.sha256(memoryview(np.ascontiguousarray(a))).hexdigest()
def digest(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def store(name,data):
    if '--fast' in sys.argv:return
    assert name.isidentifier()
    expected=ROOT/'receipts'/(name+'.json')
    assert all(x in data for x in ('VERIFIED','PROJECTED'))
    data['VERIFIED']['peak_RSS_bytes']=psutil.Process().memory_info().peak_wset
    txt=json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+'\n'
    if '--replay' in sys.argv:
        before=read(expected);after=json.loads(txt)
        for t in (before,after):assert 0<t['VERIFIED'].pop('peak_RSS_bytes')<400_000_000
        assert before==after,expected
        print("VERIFIED reproducible",name)
    else:expected.write_text(txt,encoding='utf-8')
def aux():
    table=read(C1/'RESULTS.json')
    cert=table['CERTIFIED']
    assert cert['Q']==889 and cert['static_T']==325796
    stages=table['VERIFIED']['reconstructed_means']
    assert abs(sum(stages.values())-cert['charged_T'])<1e-8
    return table,cert,stages
old,cert,stages=aux()
R0=old['PROJECTED']['R0']
S3=stages['converter']+stages['converter_return']
COST=stages['chien'];FRONT=cert['charged_T']-S3-COST
def cap(q):return 300e9/R0/q**2
def score(q,t):return R0*q*q*t/1e9
def limits(q):
    z=cap(q)
    return dict(total=z,S3=z-FRONT-COST,DN=z-S3-COST,DK=z-COST)
def data():
    x=np.load(C1/'tmp'/'native.npy',allow_pickle=False,mmap_mode='r')
    assert x.shape==(102414,71) and x.dtype==np.uint16
    assert sha(x)==old['VERIFIED']['local_sample']['native_scale_sha256']
    if '--fast' in sys.argv:return np.vstack((x[::101][:1000],x[-14:]))
    return x
def batches(x,k=2048):
    n=len(x)-14
    for i in range(0,n,k):yield i,x[i:min(i+k,n)]
    yield n,x[n:]
def sq(x):return mul(x,x)
def reshape_pol(x):return np.array(x,dtype=np.int32).reshape(-1,1)
def K76():
    a=[1]
    for d in places():a=M.pmul(a,[d,1,1])
    return reshape_pol(a)
def pop(x):return int(np.count_nonzero(x))
def degree(x):return np.max(np.where(x!=0,np.arange(len(x))[:,None],-1),axis=0)
def muladd(A,B):return prod(A,B)
def verify_zero(ctx,ref):assert not np.any(ctx),ref
def history():
    with zipfile.ZipFile(ARC/'evidence.zip') as z:
        cases=json.loads(z.read('audit/controls.json'))+json.loads(z.read('audit/extra.json'))
    assert len(cases)==14
    return cases
def audit():
    history76=read(ARC/'RESULTS.json')
    assert history76['official']['charged_total']==99921998959
    assert history76['official']['phase_errors']==history76['official']['value_errors']==0
    assert abs(history76['official_mean_score']-score(889,cert['charged_T'])*1e9)<0.001
    assert digest(C1/'RESEARCH.sha256')=='04e2da5696763e37d6b8e6861ce0e67aff57f7eeacd34adcaa68369553b55e57'
    manifests=[(C1,'RESEARCH.sha256'),(LAB/'source76','SOURCES.sha256')]
    counts=[]
    for parent,rel in manifests:
        files=(parent/rel).read_text().splitlines();counts.append(len(files))
        for row in files:
            h,path=row.split(maxsplit=1);file=(parent/path).resolve(strict=True)
            assert file.is_relative_to(parent) and file.suffix.lower() not in ('.kmx','.kmb')
            assert digest(file)==h
    assert counts==[68,559]
    hist=read(C1/'receipts'/'fixtures.json')['VERIFIED']
    assert np.array_equal(hist['weight_hist'],np.bincount(np.random.default_rng(hist['seed']).choice(36,size=102400,p=p.weights()),minlength=36))
    assert hist['places']==list(places()) and len(hist['historical'])==14
    x=data()
    grid=[]
    for q in range(889,1151):
        a=limits(q)
        grow=lambda n:math.ceil(n)-1
        grid.append([q,q-865,(q-865)//12,q-840,(q-840)//12,*(grow(a[k]) for k in ('total','S3','DN','DK'))])
    body=io.StringIO()
    w=csv.writer(body,lineterminator='\n')
    w.writerow(['Q','S3_spare_bits','S3_spare_full_words','fresh_spare_bits','fresh_spare_full_words','max_total_integer_T','max_S3_integer_T','max_DN_integer_T','max_DK_integer_T'])
    w.writerows(grid)
    if '--fast' not in sys.argv:
        path=ROOT/'receipts'/'width.csv'
        if '--replay' in sys.argv:assert path.read_text()==body.getvalue()
        else:path.write_text(body.getvalue(),encoding='utf-8')
    qs=(889,900,901,913,924,925,936,940,949,960,980,1008,1050,1090,1150)
    print("VERIFIED archive",counts,'F, S3, C',FRONT,S3,COST)
    print('PROJECTED thresholds',[(q,grid[q-889][5:]) for q in qs])
    store("budget",dict(CERTIFIED=cert,
        VERIFIED=dict(old_round_manifest=counts[0],source_manifest=counts[1],sha_input=sha(x),weighted=102400,historical=len(history()),
                  seed=hist['seed'],weights=hist['weight_hist'],R0=R0,stage_charged_means=stages,front=FRONT,converter=S3,scan=COST,
                  public_Px=K76().ravel().tolist(),threshold="strict <300e9 on the entire circuit assuming zero errors and unchanged archived means outside replacement"),
        PROJECTED=dict(cap_exclusive={q:limits(q) for q in qs},last_q_even_if_free_S3=max(r[0] for r in grid if r[6]>=0),
            last_q_if_35k_S3=max(r[0] for r in grid if r[6]>=35000),last_q_if_50k_S3=max(r[0] for r in grid if r[6]>=50000),
            last_q_if_92400_DN=max(r[0] for r in grid if r[7]>=92400),
            examples_B={q:{f"S3_{s}":score(q,FRONT+COST+s) for s in (35000,50000)} for q in (913,924,940,960)},build=False)))
if __name__=='__main__':audit()
