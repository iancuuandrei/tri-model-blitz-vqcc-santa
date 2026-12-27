# SPDX-License-Identifier: Apache-2.0
"""Bind gate counts, certificates, matched phase words and verifier receipts."""
import hashlib,sys,json,math,zipfile,statistics
from pathlib import Path
from fractions import Fraction
from collections import Counter
N=3133452
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def digest(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def scan(path,fit):
    total=0;inside=0;gates=Counter();r=[]
    with open(path,encoding='ascii') as f:
        for line in f:
            op,*args=line.split()
            if op=='PUSH_CONDITION':assert not inside;inside=1
            if op=='POP_CONDITION':assert inside;inside=0
            if op in ('CCX','CCZ','CSWAP'):total+=2-inside
            if op=='Z_POW':r.append(int(Fraction(args[-1])*(1<<63)))
            gates[op]+=1
    assert not inside and sorted(r)==sorted(fit['angles'])
    return total*.5,sum(gates.values())-23,gates['HMR'],gates['PUSH_CONDITION'],gates['CCX']+gates['CSWAP']+gates['CCZ']
def audit():
    selected=read('invsqrt.json')
    slim=read('q36.json')
    fit=selected['fit']
    word_hash=digest('selected.raw')
    data={}
    for f in ('selected.raw','map36.raw','narrow.raw','n9_6_26_1_25_18_-1_0_0_0.raw'):
        assert Path(f).stat().st_size==N*8 and digest(f)==word_hash
    items=[('invsqrt','',selected,selected['toffoli']),('q36','q36_',slim,slim['expected_toffoli'])]
    if Path('q35_vqk.json').exists() and Path('q35_vqk.json').stat().st_size>0:
        q35=read('q35.json')
        assert digest('narrow35.raw')==word_hash
        items.append(('q35','q35_',q35,q35['expected_toffoli']))
    for name,pref,J,T in items:
        proof=read(pref+'proof.json')
        fast=read(pref+'vqk.json')
        gates=scan(name+'.kmx',fit)
        assert gates==(T,J['ops'],proof['hmr_variables'],proof['conditional_replays'],fast['max_toffoli_count'])
        assert fast['verified_shots']==N==proof['n'] and fast['failed_shots']==proof['branch_residuals']==proof['bad_outputs']==0
        assert fast['status']=='PASS' and fast['run']['threads']==2 and fast['run']['shots_per_step']>0
        assert digest(name+'.kmb')==fast['circuit_sha256'] and fast['num_ops']==proof['ops']==J['ops']
        assert J['Q']==proof['Q']==fast['num_qubits']
        assert fast['rotation_count']==fit['rotations']==33 and fast['t_count']==1
        assert fast['min_margin_units']==fit['margin']>0 and fast['worst_x']==fit['worst_x']
        assert abs(fast['score']/J['Q']-fast['toffoli_count']-fit['charge'])<1e-8
        data[name]=dict(Q=J['Q'],expected_toffoli=T,expected_score=J['Q']*(T+fit['charge']),vqk_score=fast['score'],
            binary_sha256=digest(name+'.kmb'),kmx_sha256=digest(name+'.kmx'),checks=N,bad=0,proof=proof)
    low=read('lowtof.json')
    lc=read('lowtof_vqk.json')
    lp=read('lowtof_proof.json')
    assert digest('lowtof.raw')==digest('n9_6_25_2_25_25_-1_0_0_0.raw')
    assert lc['circuit_sha256']==digest('lowtof.kmb') and lp['n']==lc['verified_shots']==N
    assert lc['status']=='PASS' and lc['failed_shots']==lp['branch_residuals']==lp['bad_outputs']==0
    assert lp['Q']==lc['num_qubits']==low['Q']==67 and low['toffoli']==1149.5
    assert lc['min_margin_units']==low['fit']['margin']
    assert scan('lowtof.kmx',low['fit'])==(low['toffoli'],low['ops'],lp['hmr_variables'],lp['conditional_replays'],lc['max_toffoli_count'])
    data['lowtof']=dict(Q=67,expected_toffoli=low['toffoli'],expected_score=low['expected_score'],vqk_score=lc['score'],
            binary_sha256=digest('lowtof.kmb'),kmx_sha256=digest('lowtof.kmx'),checks=N,bad=0,proof=lp,
            margin=low['fit']['margin'],rotation_and_T_charge=low['fit']['charge'],control_sha256=digest('lowtof.raw'))
    assert digest('check.kmx')==digest('invsqrt.kmx')
    ao=read('qhdl.json')
    assert ao['n_rows']==N and ao['verdict']=='EQUIVALENT_ON_ACTIVATING_SAMPLES'
    assert all(r['equivalent'] and not r['phase_differs'] and not r['state_differs'] for r in ao['runs'])
    assert ao['parent']==digest('route_control.kmx')[:12] and ao['child']==digest('invsqrt.kmx')[:12]
    assert not ao['targets_skipped'] and not ao['uncovered_targets']
    for n in ('root_to_d','d_to_phase'):
        assert Path(n+'.csv').stat().st_size
    variants=read('frontier.json')
    assert min(variants,key=lambda k:variants[k]['expected_score'])=='47'
    assert variants['47']['binary_sha256']==data['invsqrt']['binary_sha256']
    for label,v in variants.items():
        assert v['proof']['n']==N and v['proof']['Q']==int(label) and v['proof']['bad_outputs']==v['proof']['branch_residuals']==0
        if label!='47':
            sample=read('front'+label+'_vqk.json')
            assert sample['verified_shots']==N and sample['circuit_sha256']==v['binary_sha256']==digest('front'+label+'.kmb')
            assert sample['status']=='PASS' and sample['failed_shots']==0 and sample['num_qubits']==int(label)
            data['front'+label]=dict(Q=int(label),expected_toffoli=v['toffoli'],vqk_score=sample['score'],binary_sha256=sample['circuit_sha256'])
    assert len(read('bounds.json')['prefix_certificates'])==72
    for r in read('bounds.json')['prefix_certificates'].values():
        assert max(Fraction(r['feasible_1'][0]),Fraction(r['feasible_2'][0]))-min(Fraction(r['feasible_1'][1]),Fraction(r['feasible_2'][1]))==Fraction(r['gap'])>0
    from centers_exact import optimum, minimum, conflict
    center=read('centers_exact.json')
    assert center['optima']==[optimum(m,g) for m in (1,2,4,8) for g in (False,True)]
    assert center['needs']==[minimum(Fraction(1,d),g) for d in (8,16) for g in (False,True)]
    assert center['shared_coefficients']==[conflict(k) for k in ('joint','reciprocal','square')]
    records=[]
    for i in range(3):
        f=Path(f'official/pass{i}.json')
        if not f.exists():continue
        v=read(f);m=read(f'official/cmd{i}.json')
        assert v['circuit_sha256']==m['binary_sha256']==data['invsqrt']['binary_sha256']
        assert m['verifier_sha256']=='ddef520dec6b68d1cf0a6f328ddd36d79eb84570b9192cf3f7acaf073f06733a'
        assert m['engine_sha256']=='c66b3216c4029e0cdfd09054306aa0feadf53ab2f50c1164e37f752874e5005e'
        assert m['cmd'][m['cmd'].index('--max-workers')+1]=='2'
        assert m['cmd'][m['cmd'].index('--salt')+1]==m['salt'] and '--seed' not in m['cmd']
        assert m['exit']==0 and v['status']=='PASS' and v['verified_shots']==64*N and v['num_qubits']==47
        records.append(dict(salt=m['salt'],score=v['score'],mean_toffoli=v['toffoli_count'],seconds=m['seconds']))
    assert len(records)==len({r['salt'] for r in records})
    if '--require-official' in sys.argv:assert len(records)==3
    summary=dict(artifacts=data,arithmetic_control_sha256=word_hash,rotation_and_T_charge=fit['charge'],margin=fit['margin'],
        comparison=ao['verdict'],three_salt_complete=len(records)==3,official=records,official_shots=64*N*len(records),
        official_mean=statistics.mean(r['score'] for r in records) if records else None,threshold_met=False,uploaded=False)
    summary['disjoint_pairs']=sum(r['pairs_checked'] for r in center['shared_coefficients'])
    if Path('source-replay.json').exists():
        snapshot=read('source-replay.json')
        assert snapshot['matched_originals'] and len(snapshot['binaries'])==6
        for stem,outputs in snapshot['binaries'].items():
            for ext,d in outputs.items():assert digest(stem+'.'+ext)==d
        changes=sorted(p for p,h in snapshot['source_files'].items() if digest(p)!=h)
        assert set(changes)<=set(['README.md','METHOD.md','reproduce.ps1','audit_release.py'])
        summary['source_replay']=dict(matched_circuit_files=12,changed_after_replay=changes,
            new_analysis=['centers_exact.py','centers_exact.json'],circuit_sources_changed=False)
    Path('audit.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))
def package():
    script_names='''README.md METHOD.md NOTICE LICENSE NOTICE-fusion.txt NOTICE-encoder.txt
    clean_replay.ps1 replay_receipt.py rebuild.py nativepack.py forensics.py lowtof.py checks.sh rev.py build.py exact.py pack.py kernel.cpp sweep.cpp mapping.cpp intervals.cpp cuts.cpp proof.cpp
    bounds.py centers_exact.py compact.py emit.py streamroute.py synth.py synth2.py tree.py fuse.py narrow.py tune.py frontier.py
    research.py audit_release.py reproduce.ps1 verify.sh q36.sh salts.py config.json screens.json net3.json'''.split()
    fits=sorted(p.name for p in Path('.').glob('n9_*json'))
    source=script_names+fits
    evidence=source+'''invsqrt.kmx invsqrt.kmb q36.kmx q36.kmb invsqrt.tsv route_control.kmx invsqrt.json q36.json
    lowtof_prices.json lowtof.json lowtof.kmx lowtof.kmb lowtof.tsv lowtof_proof.json lowtof_vqk.json
    front46.kmb front46.kmx front46_vqk.json front48.kmb front48.kmx front48_vqk.json
    audit.json bounds.json centers_exact.json intervals.csv cuts.csv sweep.csv centers36.csv root_to_d.csv d_to_phase.csv final_prices.json
    prototype.json wires.json frontier.json proof.json q36_proof.json vqk.json q36_vqk.json qhdl.json qhdl.log pack.log'''.split()
    if 'q35' in read('audit.json')['artifacts']:
        evidence.extend('q35.kmx q35.kmb q35_proof.json q35_vqk.json q35.json root_to_d35.csv d_to_phase35.csv'.split())
    for i in range(3):
        if Path(f'official/pass{i}.json').exists():
            evidence.extend([f'official/cmd{i}.json',f'official/pass{i}.json'])
    if Path('official/summary.json').exists():evidence.append('official/summary.json')
    if Path('isolated-build.json').exists():evidence.append('isolated-build.json')
    if Path('source-replay.json').exists():evidence.append('source-replay.json')
    for title,items in [('source.zip',source),('research.zip',evidence)]:
        manifest=''.join(digest(x)+'  '+x+'\n' for x in items)
        if title=='research.zip':Path('SHA256SUMS').write_text(manifest,encoding='ascii')
        with zipfile.ZipFile(title,'w',zipfile.ZIP_DEFLATED,compresslevel=5) as z:
            for x in items:z.write(x,x)
            z.writestr('SHA256SUMS',manifest)
        with zipfile.ZipFile(title) as z:
            assert z.testzip() is None
            for x in items:assert hashlib.sha256(z.read(x)).hexdigest()==digest(x)
        print(title,len(items),digest(title),flush=True)
if __name__=='__main__':
    audit()
    if '--package' in sys.argv:package()
