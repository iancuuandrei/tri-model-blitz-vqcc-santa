# SPDX-License-Identifier: Apache-2.0
"""Check hashes and replay invariants, then build the native Windows release."""
from guard126 import ROOT,DIR_100,DIR_106,sha256_file as sha,peak_rss_bytes,save_json
from dfthcsos import verify as official
from pathlib import Path
import numpy as np
import json,shutil,hashlib,zipfile,math,sys
def read(p):return (ROOT/p).read_text(encoding="utf-8-sig")
def load(p):return json.loads(read(p))
def put(p,d):save_json(ROOT/p,d)
def main():
    records={};raws={};rss=[];pins=None
    for name in ['start','head','fixed','fixed2','lower','m14','waves','retries','odd']:
        path='receipts/'+name+'.json'
        receipt=load(path)
        if pins is None:pins=receipt['pins']
        assert receipt['pins']==pins
        rss.append(receipt['peak_rss_bytes'])
        for m in receipt['checks']:
            tag=Path(m['file']).stem
            assert sha(m['file'])==m['sha256']
            m['receipt']=path
            m['green']=bool(m['passes_accuracy'] and m['gap_in_domain'] and m['E_gap']>=3.914912 and max(m['e1_mHa'],m['e2_mHa'])<=20)
            raws[tag]=m
    events=[json.loads(line) for line in read('events.jsonl').splitlines()]
    names=['start']+[x['name'] for x in events if x['kind']=='endpoint']
    assert len(set(names))==len(names)
    assert set(raws)==set(names)|{'margin_fit1','three_fit2'}
    assert {p.stem for p in (ROOT/'exports').glob('*.npz')}=={n for n in names if raws[n]['green']}
    for x in events:
        if x['kind']=='endpoint':
            z=raws[x['name']]
            assert x['sha256']==z['sha256'] and x['passes']==z['green']
            assert max(abs(z[k]-x[k]) for k in ('e1_mHa','e2_mHa','lambda_eff','E_gap'))<1.e-7
    for d in sorted((ROOT/'compiled').iterdir()):
        tag=d.name
        m=raws[tag.removesuffix('_strict')]
        a=load(d/'audit.json')
        assert len(a['records'])==len(list(d.glob('*.kmb')))==15
        assert m['green'] and m['sha256']==sha(d/'submission.npz')
        with np.load(d/'submission.npz') as data:
            words=data['angle_words'].astype('u1')
            assert np.array_equal(data['tree_edges'],np.load(d/'tree_edges.npy'))
        assert hashlib.sha256(words.tobytes()).hexdigest()==a['word_sha256_u8']
        counts=[];strict=[];mut=0
        prev=np.zeros((len(words),5),'u1')
        for k,r in enumerate(a['records']):
            nxt=words[:,k*5:k*5+5]
            assert r['sha256']==sha(d/f'angle_k_{k}.kmb')
            assert r['delta_sha256']==hashlib.sha256((prev^nxt).tobytes()).hexdigest()
            assert r['qubits']<=128 and r['ccz_if']==0 and len(r['mutations_rejected'])>=8
            counts.append(r['ccx']);strict.append(r['strict_xor']);mut+=len(r['mutations_rejected'])
            prev=nxt
        assert not any(a[k] for k in ['word_errors','phase_errors','scratch_errors','selection_errors','z_pow'])
        assert sum(counts)==a['static_expectation_pass']==a['observed_mean_pass']
        assert a['shots_per_address_per_direction']==sum(b['shots_per_address_per_direction'] for b in a['batches'])==64
        assert len(set(b['seed'] for b in a['batches']))==4
        assert all(b['toffoli_both']==2*sum(counts) for b in a['batches'])
        h=official.heuristic_costs(76,*m['shape'],7)
        Q=h['persistent_qubits']+35+max(h['temporary_qubits'],max(r['qubits'] for r in a['records'])-46)
        assert Q==405
        score=m['lambda_eff']*Q*(h['toffoli']+2*sum(counts))
        nr='receipts/native_'+tag+'.json'
        native=None
        if (ROOT/nr).exists():
            native=load(nr)
            assert native['status']=='PASS' and native['submission_sha256']==a['identity']
            assert native['npz_sha256']==m['sha256'] and abs(native['score']-score)<.00001
            assert native['verified_shots']==64*len(words)
            rss.append(native['peak_rss_bytes'])
        rss.append(a['peak'])
        records[tag]=dict(audit=str(d.relative_to(ROOT).as_posix())+'/audit.json',canonical=a['identity'],npz_sha256=m['sha256'],counts=counts,strict=strict,mutations=mut,shots_per_address_per_direction=64,CCX=sum(counts),Q=Q,T_nl=h['toffoli'],max_loader_Q=max(r['qubits'] for r in a['records']),projected_score=score,native=native)
    winner=min(records,key=lambda k:records[k]['projected_score'])
    assert winner=='lower'
    best=records[winner];native=best['native']
    assert native and all(records['lower_strict']['strict']) and all(records['m14']['strict'])
    nmut=load('receipts/native_mutations.json')
    assert nmut['family']==best['canonical'] and len(nmut['rejected'])==15
    rss.append(nmut['peak_rss'])
    src=ROOT/'compiled'/winner
    b=ROOT/'compiled_best';b.mkdir(exist_ok=True)
    files=['submission.npz','tree_edges.npy']+[f'angle_k_{k}.kmb' for k in range(15)]+['LICENSE','NOTICE']
    for name in files:
        p=(ROOT if name in ['LICENSE','NOTICE'] else src)/name
        shutil.copyfile(p,b/name)
        assert sha(p)==sha(b/name)
    audit=load(src/'audit.json')
    for r in audit['records']:r['path']='compiled_best/'+Path(r['path']).name
    audit.update(raw_replay=raws[winner],native=native,extra_mutations=nmut)
    put('compiled_best/audit.json',audit)
    with zipfile.ZipFile(ROOT/'best.zip','w',compression=zipfile.ZIP_DEFLATED,compresslevel=7) as f:
        for name in files:
            meta=zipfile.ZipInfo(name,(2026,12,29,0,0,0))
            f.writestr(meta,(b/name).read_bytes(),compress_type=zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(ROOT/'best.zip') as f:
        assert len(f.namelist())==19 and f.testzip() is None
        for name in files:assert f.read(name)==(b/name).read_bytes()
    rel=load('receipts/device_waves.json')
    assert rel['allocated']==rel['reserved']==0 and rel['max_reserved']<=2200*1048576
    peak=max(max(rss),max(z['rss_peak'] for z in events),peak_rss_bytes())
    assert peak<300000000
    maxpass=math.ceil((244e6/(405*native['lambda_eff'])-6439)/2)-1
    proj=[dict(ccx=n,lambda_eff=46.94,T_nl=5751,Q=405,score=46.94*405*(5751+2*n)) for n in (3803,3677,3443)]
    result=dict(scope='FeMoCo dfthcsos / Windows / Apache-2.0',status='VERIFIED',certified=False,champion=winner,score=native['score'],gap_to_244M=native['score']-244000000,improvement_over_100=259432880.4229087-native['score'],max_ccx_below_244m_at_winner_lambda=maxpass,zip_sha256=sha('best.zip'),input100_sha256=sha(DIR_100/'release/submission.npz'),matrix_sha256=load('inputs.json')['packed_sha256'],pins=pins,order=names,records=records,raw=raws,events=events,projections=proj,gpu=rel,host_peak_bytes=peak,raw_peak_bytes=max(rss),post_exit_device=read('receipts/device_after.csv').strip())
    if (ROOT/'receipts/recheck.json').is_file():
        fresh=load('receipts/recheck.json')
        assert fresh['canonical']==best['canonical'] and fresh['status']=='PASS'
        assert fresh['zip_sha256']==sha('best.zip') and abs(fresh['score']-native['score'])<1.e-5
        assert fresh['shots']==94272
        result['package_recheck']=fresh
        audit['package_recheck']=fresh
        put('compiled_best/audit.json',audit)
    put('results.json',result)
    print(winner,native['score'],len(names),len(raws),len(records),peak,sha('best.zip'))
if __name__=='__main__':main()
