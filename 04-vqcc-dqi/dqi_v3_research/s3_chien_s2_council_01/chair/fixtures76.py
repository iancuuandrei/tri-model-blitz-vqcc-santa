# SPDX-License-Identifier: Apache-2.0
"""Replay the normalized #76 algebra from R1 but retain the R1 terminal scale at the S2/S3 cut.
The retained words are never read from a competition circuit. See local NOTICE."""
from pathlib import Path
import hashlib,sys,ast,inspect,json,zipfile,io,csv,math,psutil,os,collections
import numpy as np
HOME=Path(__file__).resolve().parents[1]
BASE=HOME.parent
SRC=BASE/'source76';REF=BASE.parent/'dqi_astra76_grandfusion_q889'
sys.path.insert(0,str(BASE/'council'/'chair'))
import front,projective as p,stress
from projective import M,mul,I,S,places,pencil,divmod2,ratio
def read(path):return json.loads(Path(path).read_text(encoding="utf-8-sig"))
def sha(a):return hashlib.sha256(memoryview(np.ascontiguousarray(a))).hexdigest()
def digest(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(name,o):
    assert name.isidentifier()
    expected=HOME/'receipts'/(name+'.json')
    o['VERIFIED']['peak_RSS_bytes']=psutil.Process().memory_info().peak_wset
    txt=json.dumps(o,indent=2,ensure_ascii=False)+'\n'
    if os.environ.get("DQI_SC1_REPLAY")=='1':
        dest=HOME/'tmp'/'replayed';dest.mkdir(exist_ok=True)
        (dest/expected.name).write_text(txt,encoding='utf-8')
        before=read(expected);after=json.loads(txt)
        for t in (before,after):assert 0<t['VERIFIED'].pop('peak_RSS_bytes')<400_000_000
        assert before==after,expected
        print("VERIFIED reproducible",name)
    else:expected.write_text(txt,encoding='utf-8')
def hist_cases():
    with zipfile.ZipFile(REF/'evidence.zip') as z:
        cases=json.loads(z.read('audit/controls.json'))+json.loads(z.read('audit/extra.json'))
        ranks=json.loads(z.read('audit/ranks76.json'))['cases']
    assert len(cases)==len(ranks)==14
    return cases,ranks
def audit():
    history=read(REF/'RESULTS.json')
    assert history['status']=='PASS' and history['Q']==889 and history['static_T']==325796 and history['B']==97517
    assert history['official']['verified_shots']==307200 and history['official']['phase_errors']==history['official']['value_errors']==0
    assert history['sha256']=='cb87bbce768c4f85efbb8a13e436e7e2335ae5a43db02ac3b266165dee8053e6'
    assert history['official']['passes']==3 and history['native']['verified_shots']==512000
    assert history['official']['charged_total']==99921998959
    srcfile=SRC/'SOURCES.sha256'
    assert digest(srcfile)=='7434b7a947420ea64d72f472010163553632f1d377d68d56b4e68bb10bae2896'
    assert p.d.order==tuple(history['extract_order'])
    for line in (REF/'SHA256SUMS.txt').read_text().splitlines():
        h,rel=line.split(maxsplit=1)
        if rel in ('RESULTS.json','RESULTS.md','source.zip','evidence.zip'):assert digest(REF/rel)==h
    rows=srcfile.read_text().splitlines()
    with zipfile.ZipFile(REF/'source.zip') as z:
        assert len(rows)==559 and len(z.infolist())==560 and z.read('SOURCES.sha256')==srcfile.read_bytes()
        for row in rows:
            h,rel=row.split(maxsplit=1);f=(SRC/rel).resolve()
            assert f.is_relative_to(SRC) and f.suffix not in ('.kmx','.kmb')
            assert digest(f)==h
            with z.open(rel) as fp:assert hashlib.file_digest(fp,'sha256').hexdigest()==h
    with zipfile.ZipFile(REF/'evidence.zip') as z:
        def lookup(n):return list(csv.DictReader(io.StringIO(z.read('isolated/receipts/accounting/'+n+'.csv').decode())))
        calls=lookup('charge_paths');s2=lookup('synthesis_slots')
    assert len(s2)==33
    paths=collections.Counter();categories=collections.defaultdict(collections.Counter)
    sys.path.insert(0,str(BASE/'audit'))
    # Only use a local pure classifier, no verifier imports or binary inspection.
    from intake import s3part,mult
    for row in calls:
        cost=int(row['charged_static']);stage=row['stage'];paths[stage]+=cost
        if stage in ('converter','converter_return'):categories[stage][s3part(row['source_path'],stage)]+=cost
    assert paths.total()==325796 and categories==read(BASE/'audit'/'intake.json')['VERIFIED']['S3_static']
    assert all(int(v['extra_static'])==254 and int(v['return_total'])==42*int(v['r'])+338 for v in s2)
    assert sum(int(v['return_total']) for v in s2)==paths['synthesis_return']
    charged=history['official_mean_T']
    assert abs(mult(0)*889**2*charged-history['official_mean_score'])<0.001
    prices={q:{str(score):charged-score*1e9/mult(0)/q**2 for score in [306.231705418,304.332,300,299,290]} for q in (888,889,900)}
    print('VERIFIED sources',len(rows),'charged schedule',dict(paths),'thresholds',prices)
    save('audit',dict(CERTIFIED=dict(archive=76,Q=889,charged_T=charged,official_score=history['official_mean_score'],official_shots=307200,
        native_shots=512000,history_shots=4352,static_T=325796,phase_errors=0,value_errors=0,kmb_digest_archived=history['sha256']),
        VERIFIED=dict(manifest_entries=len(rows),manifest_sha256=digest(srcfile),stages=paths,converter=categories,R0=mult(0),T338_sites=len(s2)),
        PROJECTED=dict(required_mean_saving_strict_T=prices,competition_reference_B=304.332)))
def finish_raw():
    code=inspect.getsource(front.finish)
    line='return mul(D,I[D[-1]]),mul(N,I[D[-1]])'
    assert code.count(line)==1
    ns=dict(vars(front))
    exec(compile(code.replace(line,'return D,N'),'<R1 raw S2 cut>','exec'),ns)
    return ns['finish']
def real_pairs(fast=False):
    rng=np.random.default_rng(0x76D310)
    hist=np.bincount(rng.choice(36,size=102400,p=p.weights()),minlength=36)
    assert len(hist)==36 and not hist[:19].any()
    f=finish_raw()
    rows=[];hets=[];sing=collections.Counter()
    for t,count in enumerate(hist):
        for start in range(0,int(count),4096):
            n=min(4096,int(count)-start)
            if fast:n=min(8,n)
            D,N,xs,es=p.word_sample(t,n,rng)
            H,A,B=front.S1(xs,es)
            d,g=f(H,A,B)
            assert np.array_equal(d,mul(D,d[-1])) and np.array_equal(g,mul(N,d[-1]))
            ref=p.d.trace(dict(shifted=M.syndromes(dict(zip(map(int,xs[:,0]),map(int,es[:,0]))))[1:]),places())
            assert list(d[:,0])==ref['Df'] and M.trim(list(g[:,0]))==M.trim(ref['Nf'])
            assert not p.s3(D,sing).any()
            rows.append(np.vstack([d,g]).T.astype(np.uint16))
            hets.append(np.array(H).reshape((66,n)).T.astype(np.uint16))
            if fast:break
    arr=np.vstack(rows);heads=np.vstack(hets);regular=len(arr)
    cases,ranks=hist_cases()
    slots=[];extra=[];tail=[]
    for i,entry in enumerate(cases):
        # The shifted syndrome is from the exact failing lane, already in the #76 geometry.
        ref=p.d.trace(entry,places());assert ref['place'][0]=='ok' and ref['rt'].startswith('ret_ok'),(i,ref)
        S0=[None]+entry['shifted']
        h=p.v.extractor_old(p.v.data8(S0)[1])[0]
        tail.append([int(x) for pair in h for x in pair])
        extra.append([*ref['Df'],*(ref['Nf']+[0]*(35-len(ref['Nf'])))])
        slots.append(dict(weight=entry['weight'],batch=entry['batch'],lane=entry['lane'],source_failure=[ranks[i]['stage'],ranks[i]['slot']]))
    arr=np.vstack([arr,np.array(extra,np.uint16)]);heads=np.vstack([heads,np.array(tail,np.uint16)])
    assert arr.shape==(regular+14,71) and heads.shape==(regular+14,66)
    print("VERIFIED raw cut",regular,len(slots),sha(arr),sha(heads),flush=True)
    if not fast:
        assert regular==102400
        for key,val in [('dn',arr),('heads',heads)]:np.save(HOME/'tmp'/(key+'.npy'),val,allow_pickle=False)
        save('fixtures',dict(VERIFIED=dict(scope="S2/S3 in the prior algebraic representative. Use native76.py for physical F10 scaling. No gate replay or new qualification.",
            weighted=regular,historical=slots,seed=0x76D310,weight_hist=hist.tolist(),full_hash=sha(arr),heads_hash=sha(heads),
            order=p.d.order,places=places(),S3_zero_pivots=0,monic_consistency_errors=0),PROJECTED=dict(build=False)))
    return arr,heads
def cached(fast=False):
    if fast:return real_pairs(True)
    j=read(HOME/'receipts'/'fixtures.json')['VERIFIED']
    out=[]
    for name,key in [('dn','full_hash'),('heads','heads_hash')]:
        u=np.load(HOME/'tmp'/(name+'.npy'),mmap_mode='r')
        assert len(u)==102414 and sha(u)==j[key]
        out.append(u)
    return tuple(out)
if __name__=="__main__":
    if '--audit' in sys.argv:audit()
    else:real_pairs('--fast' in sys.argv)
