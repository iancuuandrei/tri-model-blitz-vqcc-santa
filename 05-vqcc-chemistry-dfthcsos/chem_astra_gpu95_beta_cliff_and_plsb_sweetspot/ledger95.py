# SPDX-License-Identifier: Apache-2.0
"""Assemble only from published CPU receipts, source hashes and checked symbolic traces."""
from working_set import limit_rss
limit_rss(1040)
import json,sys,hashlib
from pathlib import Path
import numpy as np
from states import digest
HERE=Path(__file__).parent.resolve()
CERT=267477822.73
def rel(p):return Path(p).relative_to(HERE).as_posix()
def read(p):return json.loads(Path(p).read_text())
def dump(p,z):Path(p).write_text(json.dumps(z,indent=2,allow_nan=False,ensure_ascii=False)+'\n',encoding='utf-8')
def programs():
    out=[]
    for f in sorted((HERE/'runs').glob('*/report.json')):
        r=read(f)
        if 'waves' in r and r['waves']==320 and 'widths' in r:out.append(f.parent)
    return sorted(out,key=lambda a:(not a.name.startswith('S'),a.name))
def results(d):
    m=read(d/'report.json')
    assert digest(d/'grid.npz')==m['grid_sha256']
    trials=[]
    for x in sorted(d.glob('patch*/config.json')):
        row=read(x)
        for f in sorted(x.parent.rglob('*.cpu.json')):
            rec=read(f);path=HERE/rec['path']
            assert rec['sha256']==digest(path)
            z=rec['official']
            assert rec['process']['CUDA_VISIBLE_DEVICES']=='-1' and not rec['process']['torch_imported']
            q=np.load(path,allow_pickle=False)['angle_words']
            assert np.array_equal(q[76:],np.load(d/'grid.npz',allow_pickle=False)['q'])
            a=dict(receipt=rel(f),table=rel(path),sha256=rec['sha256'],table_stage=path.stem,patch=row['patch'],e1=1000*z['error_1'],e2=1000*z['error_2'],
                   word_sha256=hashlib.sha256(q.tobytes()).hexdigest(),lambda_eff=z['lambda_eff'],Lambda=z['Lambda'],E_gap=z['E_gap'],passes=rec['passes'],
                   status_tag='VERIFIED',ccx=None,proof=None,projected_score=None,projection_tag=None)
            p=x.parent/'proof/proof.json'
            extra=x.parent/(path.stem+'.proof')/'proof.json'
            if extra.exists():p=extra
            if path.parent.name.endswith('_scale'):
                stem=path.parent.name.removesuffix('_scale')
                p=x.parent/('proof' if stem=='initial' else stem+'.proof')/'proof.json'
                a['table_stage']=stem+'_'+path.stem
            long=x.parent/'long/proof.json'
            if (x.parent/'retry/proof.json').exists():long=x.parent/'retry/proof.json'
            if long.exists() and read(long)['word_sha256']==a['word_sha256']:
                p=long
            if p.exists():
                proof=read(p)
                if proof['word_sha256']==a['word_sha256']:
                    ccx=proof['ccx']
                    assert proof['checked']==44190 and proof['mutations']==proof['killed']==90 and proof['max_nq']<=128
                    assert not proof['hmr_residual'] and not proof['z_pow']
                    a.update(proof=rel(p),ccx=ccx,ccx_by_loader=[u['ccx'] for u in proof['rows']],directed=44190,mutations_rejected=90,
                          max_nq=proof['max_nq'],z_pow=0,hmr_residual=0,T_total=6439+2*ccx,Q=405)
                    if a['passes']:
                        a.update(projected_score=z['lambda_eff']*405*(6439+2*ccx),projection_tag='PROJECTED')
            trials.append(a)
    out=dict(tag=d.name,config=rel(d/'report.json'),shape=[11,127,37],source=m['source'],widths=m['widths'],planted=m['plant'],
             waves=m['waves'],steps=m.get('accepted'),elapsed_s=m.get('wall_s'),grid_sha256=m['grid_sha256'],trials=trials)
    if m['waves']:
        events=[json.loads(line) for line in (d/'events.jsonl').read_text().splitlines()]
        out.update(fejer_checks=[v for v in events if v['tag']=='fejer_check'],gradient_checks=[v for v in events if v['tag']=='gradient_check'],
                   forced=m['forced'],clips=m['clips'],freedom=m['freedom'],sampled_peak_MiB=m['sampled_peak_MiB'],peak_host_bytes=m['peak_host_bytes'],
                   allocator_peak_MiB=m['allocator_peak_MiB'],scale=m['scale'],shared_waves=m.get('shared_waves',0),shared_steps=m.get('shared_steps',0),shared_checkpoint=m.get('shared_hash'))
        assert len(out['fejer_checks'])==2 and max(x['maximum_gradient_error'] for x in out['fejer_checks'])<1e-11
    if (d/'recovery.json').exists():
        rec=read(d/'recovery.json')
        out.update(top32_fraction=rec['top32_fraction'],raw_grid_e2=rec['e2_mHa'],recovery=rel(d/'recovery.json'),offset_rule=rec['selected'])
    return out
def ledger():
    g=read(HERE/'gate95.json')
    sweep=read(HERE/'synthetic/sweep.json')['rows']
    assert len({(v['r'],v['planted'],v['fb']) for v in sweep if v['k']==1})==20
    chains=[]
    for p in sorted((HERE/'synthetic').glob('*/proof.json')):
        z=read(p)
        chains.append(dict(name=p.parent.name,proof=rel(p),sha256=digest(p),**{k:z[k] for k in ('ccx','max_nq','checked','killed','mutations','z_pow','hmr_residual')}))
    assert len(chains)==4
    free=[]
    for t in g['promote']:
        folder=HERE/'runs'/('free_'+'_'.join(t.split('/')[1:3]))
        if not (folder/'free.cpu.json').exists():continue
        f=read(folder/'free.cpu.json')
        assert f['sha256']==digest(folder/'free.npz')
        free.append(dict(receipt=rel(folder/'free.cpu.json'),config=read(folder/'report.json'),passes=f['passes'],official=f['official']))
    entries=[results(d) for d in programs()]
    candidates=[v for arm in entries for v in arm['trials']]
    green=[v for v in candidates if v['projected_score'] is not None]
    best=min(green,key=lambda v:v['projected_score']) if green else None
    nearest=min(candidates,key=lambda v:(max(v['e1'],v['e2']),v['e1']+v['e2'])) if candidates else None
    new=bool(best and best['projected_score']<CERT)
    viable=any(z['passes'] and z['official']['lambda_eff']<=49 for z in free)
    alternate=[]
    for p in sorted(HERE.glob('**/B0_alternate/proof.json')):
        v=read(p);old=read(p.parent.parent/('proof.json' if p.is_relative_to(HERE/'synthetic') else 'proof/proof.json'))
        assert v['word_sha256']==old['word_sha256']
        src=p.parent.parent/('fixture.npy' if p.is_relative_to(HERE/'synthetic') else 'initial.npz')
        alternate.append(dict(proof=rel(p),source=rel(src),ccx_before=old['ccx'],ccx_after=v['ccx'],B0_before=old['rows'][0]['ccx'],
                     B0_after=v['rows'][0]['ccx'],split=v['rows'][0]['split'],word_sha256=v['word_sha256'],status_tag='VERIFIED'))
    return dict(experiment='Astra GPU 95',discovery_id='D-CHEM-0031',alternate_B0=alternate,
        incumbent=dict(status_tag='CERTIFIED',origin='Task-supplied historical #89, not rerun here',score=CERT,ccx=3817,Q=405,T_nl=6439,shape=[11,127,37],e1=19.8321,e2=19.9274,lambda_eff=46.929515),
        stage1=g,unconstrained=free,synthetic=dict(status_tag='VERIFIED',sweep=sweep,chains=chains,leaders=[read(HERE/f'synthetic/leader{k}.json') for k in (0,1)]),
        control=results(HERE/'runs/direct_S1_r8_12_fb2'),stage2=entries,closest=nearest,best_green=best,
        beats_incumbent=new,improvement_if_green=(CERT-best['projected_score']) if best else None,
        go_certification=new,go_colab=bool((best and best['projected_score']<262000000) or viable),
        new_official_shots=0,process_scope='Native Windows, CPU chemistry replay, serial GPU training, symbolic traces only')
if __name__=='__main__':
    z=ledger()
    for arm in z['stage2']:
        print(arm['tag'],arm['raw_grid_e2'] if 'raw_grid_e2' in arm else '-')
        for v in arm['trials']:print(v['table'],round(v['e1'],5),round(v['e2'],5),v['ccx'],v['passes'],v['projected_score'])
    if '--save' in sys.argv:dump(HERE/'RESULTS.json',z)
