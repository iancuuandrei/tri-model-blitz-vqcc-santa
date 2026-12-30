# SPDX-License-Identifier: Apache-2.0
"""Consolidate hashed numerical receipts. Uses no accelerator."""
from scoreboard import HERE,json,np,csv_file,cost
import csv,math,hashlib
from pathlib import Path
from readback import digest
from v5_guided import FixedBook
def read(p):return json.loads(Path(p).read_text())
def signature(path):
    with np.load(path,allow_pickle=False) as z:
        return hashlib.sha256(z['tree_edges'].tobytes()+z['angle_words'].tobytes()).hexdigest()

def verified_alternates(releases):
    # All distinct passing archives. Fixed-word refits share a schedule only
    # after checking equality of every tree edge and every integer word.
    report=read(HERE/'readback.json')
    grids={signature(HERE/r['archive']):r for r in releases}
    assert len(grids)==len(releases)
    distinct={}
    for rec in sorted(report['receipts'],key=lambda x:(not x['archive'].startswith('submission_'),x['archive'])):
        if not rec['gate']:continue
        name=rec['archive'];key=rec['archive_sha256']
        path=HERE/name
        assert digest(path)==key and rec['canonical'] and not rec['process']['torch_imported']
        if key in distinct:continue
        grid=signature(path)
        root=grids[grid]
        src=HERE/root['archive']
        with np.load(src,allow_pickle=False) as a,np.load(path,allow_pickle=False) as b:
            assert all(np.array_equal(a[field],b[field]) for field in ('tree_edges','angle_words'))
        co=read(src.with_suffix('.cost.json'))
        val=rec['official']
        score=val['lambda_eff']*co['Q']*(co['T_nonloader']+2*co['ccx_3plus8'])
        if path!=src and co['followers']:
            info=read(src.with_suffix('.constraints.json'))
            desc=path.with_suffix('.constraints.json')
            when=dict(info,sha256=key)
            if desc.exists(): assert read(desc)==when
            else:
                with desc.open('x') as out:json.dump(when,out,indent=2)
            book=FixedBook(path)
            book.check(book.q,0)
        def priced(c):
            perpass=co['replacement_count_range'][str(c)]['ccx']
            return val['lambda_eff']*co['Q']*(co['T_nonloader']+2*perpass)/1e6
        distinct[key]=dict(file=name,grid=root['archive'],grid_sha256=grid,archive_sha256=key,
            e1_mHa=1000*val['error_1'],e2_mHa=1000*val['error_2'],gap=val['E_gap'],lambda_eff=val['lambda_eff'],
            ccx=co['ccx_3plus8'],projection_M=score/1e6,followers=root['followers'],
            conditional_185_M=priced(185),conditional_205_M=priced(205))
    return list(distinct.values())

def data():
    screens=[];trials=[];final=[];releases=[];events=[]
    for name in ('R14','R11','R13','R22','R11B'):
        folder=HERE/'runs'/name
        cont=read(folder/'continuous'/'report.json')
        vec=read(folder/'continuous'/'official_vectors.json')
        r,b,c=cont['shape'];shape=f'{r}/{b}/{c}'
        co=cost(cont['shape'],vec['stages'][1]['lambda_eff'])
        e=vec['stages'][0]['e_c_mHa']
        row=dict(name=name,shape=shape,A=co['A'],H8=co['H8'],Xo=co['X_o'],Q=co['Q'],T_nl=co['T_nonloader'],
            e_c_mHa=e,corrected_mHa=vec['stages'][1]['e_c_mHa'],lambda_corrected=vec['stages'][1]['lambda_eff'],
            allowance_mHa=vec['extra_allowance_mHa'],signed_steps=cont['accepted'],elapsed_s=cont['wall_s'])
        screens.append(row)
        if (folder/'probe').exists():
            for trial in read(folder/'probe'/'report.json')['trials']:trials.append(dict(shape=shape,**trial))
        if (folder/'endgame').exists():
            lock=read(folder/'lock'/'report.json')
            focus=read(folder/'focus'/'report.json')
            best=read(folder/'endgame'/'report.json')['best']
            v=best['official'];err=v['error_2']*1000
            final.append(dict(shape=shape,SHL320=lock['passes']['SHL320'],pass2=lock['passes'].get('relock2',''),
                focus=focus['e2_mHa'],e1_mHa=v['error_1']*1000,e2_mHa=err,extra_quant=math.sqrt(max(0.,err**2-e**2)),
                gap=v['E_gap'],lambda_eff=v['lambda_eff'],strict=best['gate'],archive_sha256=best['archive_sha256']))
        for file in sorted(folder.glob('*/events.jsonl')):
            rows=list(map(json.loads,file.read_text().splitlines()))
            if not rows or 'reserved_peak_MiB' not in rows[0]:continue
            events.append(dict(name=name,stage=file.parent.name,worker=rows[0]['pid'],status=rows[-1]['tag'],
                peak_RSS_bytes=max(t['peak_host_bytes'] for t in rows),
                peak_allocator_MiB=max(t['reserved_peak_MiB'] for t in rows),wall_s=rows[-1]['elapsed_s']))
    for path in sorted(HERE.glob('submission_*.npz')):
        audited=read(path.with_suffix('.official.json'))
        co=read(path.with_suffix('.cost.json'))
        assert audited['gate'] and audited['archive_sha256']==digest(path)==co['sha256']
        if co['followers']:
            book=FixedBook(path)
            book.check(book.q,0)
            assert co['followers']==co['surviving_followers']
        score=co['replacement_count_range'];v=audited['official']
        releases.append(dict(archive=path.name,e1_mHa=1000*v['error_1'],e2_mHa=1000*v['error_2'],gap=v['E_gap'],
            lambda_eff=v['lambda_eff'],Lambda=v['Lambda'],Q=co['Q'],T_nl=co['T_nonloader'],
            ccx=co['ccx_3plus8'],projected_M=co['score_3plus8']/1e6,
            m8=' '.join(map(str,co['m8'])),m16=' '.join(map(str,co['m16'])),
            planted_m16=' '.join(map(str,co['planted_m16'])),followers=' '.join(map(str,co['followers'])),
            conditional_185_M=score['185']['conditional_score']/1e6,
            conditional_205_M=score['205']['conditional_score']/1e6,sha256=digest(path)))
    variants=verified_alternates(releases)
    for label,rows in [('strict_variants',variants),('continuous',screens),('probes',trials),('finalists',final),('workers',events),('releases',releases)]:
        dest=HERE/(label+'.csv')
        if dest.exists():
            previous=list(csv.DictReader(dest.open()))
            now=[{k:str(v) for k,v in row.items()} for row in rows]
            if previous==now:continue
            if label!='releases' or not all(row in now for row in previous):
                raise ValueError(f'Unexpected ledger change in {dest}')
        csv_file(dest,rows)
    devices=list(csv.DictReader((HERE/'devices.csv').open()))
    assert all(int(x['used_MiB'])==0 for x in devices if x['event']=='before')
    print(len(events),'GPU workers',max(x['peak_RSS_bytes'] for x in events),'peak GPU process RSS',
          max(x['peak_allocator_MiB'] for x in events),'peak allocator',
          max(int(x['used_MiB']) for x in devices),'peak sampled device MiB')
    print('strict grids',len(releases),'distinct strict archives',len(variants))
    return screens,final,releases
if __name__=='__main__':data()
