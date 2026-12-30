"""Cross-check the complete circuits and the local Google verification receipts."""
from pathlib import Path
import math, json, statistics, hashlib, zipfile, itertools
here=Path(__file__).resolve().parent
vq=Path(r'D:\tri-model-blitz\04-google-quantum-vqcc')
root=vq/'sota_strike/invsqrt_astra_ultra_research_sub55k'
key=root/'work/key13'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
read=lambda p:json.loads(p.read_bytes())
N=3133452
def circuit(path):
    out=path/'output'
    f=read(out/'stages.json')
    c=read(out/'cost_proof.json')
    d=read(out/'domain.json')
    b=read(out/'measurement_proof.json')
    assert sha(out/'invsqrt.kmb')==f['kmb_sha256']==c['kmb_sha256']
    assert sha(out/'invsqrt.kmx')==d['kmx_sha256']==c['kmx_sha256']==b['kmx_sha256']
    assert N==d['rows']==b['domain'] and d['qubits']==36
    assert b['measurements']==c['measurements'] and c['measurements'] in (1222,1225)
    assert d['input_restored'] and d['scratch_clean'] and d['mask_mismatches']==d['phase_mismatches']==0
    assert len(b['scenarios'])==8 and {tuple(s['forced'].values())for s in b['scenarios']}==set(itertools.product((0,1),repeat=3))
    for j in [b]+[s['proof']for s in b['scenarios']]:
        assert j['domain']==N and j['kmx_sha256']==d['kmx_sha256'] and j['residual_signs']==0
        assert j['input_restored'] and j['scratch_clean']
    assert sum(s['expected']for s in f['stages'])==c['expected']==f['expected_toffolis']
    assert c['phases']['arbitrary']==33 and c['phases']['direct_t']==1
    eq=33/4*(.56*math.log2(2**64*33/(math.pi*d['margin']))+5.3)
    assert abs(eq-c['rotation_equivalents'])<1e-10
    score=36*(c['expected']+eq+.25)
    assert abs(score-c['analytical_score'])<1e-8 and abs(score-f['expected_score'])<1e-8
    return dict(kmb=c['kmb_sha256'],kmx=c['kmx_sha256'],products=c['expected'],rotation_charge=eq,
        margin=d['margin'],max_ratio=d['max_ratio'],expected_score=score,
        domain=N,branches=len(b['scenarios']),residual_signs=b['residual_signs'],scratch_clean=True,input_restored=True,
        stages={s['stage']:s['expected']for s in f['stages']})
def run(fusion=True):
    family='fusion' if fusion else 'joint'
    base=here/(family+'36')
    src=here/(family+'36_source.zip')
    with zipfile.ZipFile(src) as z:
        assert z.testzip() is None
        for f in z.namelist():
            assert z.read(f)==(here/(family+'_replay')/f).read_bytes()
    options={'key13':key,'phase':here.parent/'neon_phase/cand_r0j8','offset':here/'replay36','joint':here/'joint_replay'}
    if fusion:options.update(norm=here.parent/'max_norm/candidate',fusion=here/'fusion_replay')
    data={name:circuit(p)for name,p in options.items()}
    old,j=data['key13'],data[family]
    assert sha(base/'output/invsqrt.kmb')==j['kmb']
    assert data['joint']['kmb']=='9a49f1ca4a76a1c5469da9c57711cd746501a96f554597bf489b99f11c4e7181'
    assert old['kmb']=='27ff6f0e634fc544fa5d6c06cd45815756f70b02a00781f3ab9c1c85e8045737'
    assert {s for s in old['stages']if old['stages'][s]!=j['stages'][s]}==({'FOLD_K','END'}if fusion else {'END'})
    assert data['offset']['stages']==old['stages'] and data['phase']['stages']==data['joint']['stages']
    assert abs(data['phase']['expected_score']+data['offset']['expected_score']-old['expected_score']-data['joint']['expected_score'])<1e-8
    if fusion:
        assert j['kmb']=='117e7a3cf778656e5daae008d2d74ba8dad7240b1767e4f47cc52e5254efbbf2'
        assert abs(data['joint']['expected_score']+data['norm']['expected_score']-old['expected_score']-j['expected_score'])<1e-8
        assert all(j['stages'][s]==data['norm']['stages'][s]+data['phase']['stages'][s]-old['stages'][s] for s in j['stages'])
    public=read(here.parents[1]/'public/compare/audit.json')['2f35']
    vhash=sha(vq/'data/official/verifiers/invsqrt/verify_submission_invsqrt.py')
    assert vhash=='ddef520dec6b68d1cf0a6f328ddd36d79eb84570b9192cf3f7acaf073f06733a'
    pairs=[]
    for name in ('default','A','B'):
        salt='astra_sub55k_'+name if name!='default' else ''
        n=base/('official_'+name+'.json')
        prev=root/'receipts'/('official_key13_'+(salt or 'default')+'.json')
        h=(base/f'official_{name}_sha256.txt').read_text().splitlines()
        assert h[0].split()[0]==vhash and h[1].split()[0]==j['kmb']
        for f,c in [(prev,old),(n,j)]:
            rec=read(f)
            assert rec['circuit_sha256']==c['kmb'] and rec['verified_shots']==64*N
            assert rec['status']=='PASS' and rec['num_qubits']==36 and rec['rotation_count']==33 and rec['t_count']==1
            assert abs(rec['worst_error_over_tolerance']-c['max_ratio'])<1e-13
            cmd=(f.with_name(f.stem+'_time.txt')).read_text().splitlines()[0]
            assert '--shots-per-x 64 --batch-size 5376' in cmd
            assert ('--salt '+salt+'"' in cmd)if salt else ('--salt' not in cmd)
        pairs.append(dict(salt=salt,key13=read(prev)['score'],shots_per_circuit=64*N,status='PASS',**{family:read(n)['score']}))
    means={k:statistics.mean(row[k]for row in pairs)for k in ('key13',family)}
    gap={k:(j['expected_score']-v)/36 for k,v in [('58000',58000),('59600',59600),('public',public['score']),('55000',55000)]}
    out=dict(source_zip=sha(src),verifier=vhash,circuits=data,paired=pairs,means=means,
          sample_gain=means['key13']-means[family],expected_gain=old['expected_score']-j['expected_score'],
          public_reference=dict(kmb=public['sha256'],expected_score=public['score']),net_equivalents_required=gap,
          bound_after_separate_q26=j['expected_score']-36*read(here/'five_bound.json')['max_net_fixed_gain'])
    (here/('fusion_results.json' if fusion else 'results.json')).write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps({k:v for k,v in out.items()if k!='circuits'},indent=2))
if __name__=='__main__':run(False);run(True)

