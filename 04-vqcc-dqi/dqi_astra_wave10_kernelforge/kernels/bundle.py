# SPDX-License-Identifier: Apache-2.0
"""Collect the archived exact tests and measured draw receipts of this campaign."""
from pathlib import Path
import csv,hashlib,json,shutil,re,statistics
from zipfile import ZipFile,ZipInfo,ZIP_DEFLATED
from collections import Counter
import ledger
root=Path(__file__).resolve().parents[1]
src=root/'folded'
stats=root/'receipts'
sha=ledger.sha
read=ledger.read
def lines(p):return [json.loads(v) for v in p.read_text().splitlines() if v]
def flat(p):return p.read_text().splitlines()
def history():
    history=[]
    for p in sorted(stats.glob('paired_replay*.jsonl')):
        x,y=lines(p)
        for k in ('syndromes','mbuc','sampler_mismatch'):assert x[k]==y[k]
        assert not x['sampler_mismatch']
        assert x['runs'][0]['value'] and len(x['runs'])==len(y['runs'])==3
        r=x['runs'][0]
        history.append(dict(receipt=p.name,sha256=x['sha256'],compared_to=y['sha256'],
            batch=r['hmr_stream'],value=r['value'],phase=r['phase'],
            differences={k:len(v) for k,v in r.get('wrong_bits',{}).items()},
            matched_wrong_bits=(r==y['runs'][0] if 'wrong_bits' in r else None),all_streams_match=x['runs']==y['runs'],
            alternate_value_counts=[len(t['value']) for t in x['runs'][1:]]))
    return history
def verify():
    ledger.main()
    s=read(stats/'comparison.json')
    k=s['folded'];o=s['official']
    assert k['verified_shots']==512000 and k['static_T']==327673
    assert k['sha256']==read(src/'expected.json')['sha256']
    cold=read(stats/'rebuild-folded.json')
    assert all(v['byte_identical'] for key,v in cold.items() if key.endswith('.kmb'))
    assert cold['dqi.kmb']['sha256']==k['sha256']
    assert sha(root/'tmp/folded-source.zip')==cold['source']
    with ZipFile(root/'tmp/folded-source.zip') as z:
        assert not z.testzip() and 'LICENSE' in z.namelist()
        assert len(z.namelist())==len(set(z.namelist()))
        for v in z.read('SOURCES.sha256').decode().splitlines():
            h,n=v.split('  ',1)
            assert sha(src/n)==h==hashlib.sha256(z.read(n)).hexdigest()
    for c in read(stats/'pairs.json'):
        assert c['distinct']==1<<24 and not(c['work']+c['phase_errors']+c['inputs_changed']+c['value_errors'])
        assert c['sha256']==sha(root/'kernels/verified'/(c['kernel']+'.kmb'))
    for t in ('inv6','inv6c','parent','parentc','inv6r','parentr','fresh17r','lift64','fused','retire'):
        f=t+'.kmx'
        assert (root/'proof39/receipts'/f).read_bytes()==(root/'kernels/verified'/f).read_bytes(),f
    assert (root/'proof39/receipts/phase77.kmb').read_bytes()==(root/'kernels/verified/phase77.kmb').read_bytes()
    checks=flat(stats/'replay-all.log')
    assert len(checks)==10 and all('dirty=0 wrong=0 phase_nonzero=0' in s for s in checks)
    assert 'checked_phase_coefficients=8704000 dirty=0 wrong=0 phase_nonzero=0' in (stats/'phase77-symbolic.log').read_text()
    assert 'products 8 subspaces 43435 solutions 1120' in flat(stats/'cubic.log')
    assert flat(stats/'cubic.log')[-1]=='spans_with_first_norm_gate 0 admissible_controls 0'
    assert flat(stats/'cubic-degree.log')[0].startswith('all_inputs=64 degrees_adjugate=2')
    h=history()
    assert len(h)==8 and all(v['all_streams_match'] for v in h)
    for name in ['forge','adaptive','tight','lifted','integrated','folded']:
        ctr=sum(len(v['value']) for v in h if v['sha256']==s[name]['sha256'])
        assert ctr==s[name]['value_errors'] and not s[name]['phase_errors']
    ledger.save(stats/'paired-summary.json',h)
    A=[x for x in flat(stats/'narrow-all.log') if x.startswith('pair ')]
    B=flat(stats/'last9.log')
    assert len(A)==200 and len(B)==107 and all('covers 0' in u for u in A+B)
    assert Counter(o['answer'] for o in lines(stats/'pair-sat-dual.jsonl'))=={'SAT':25,'UNSAT':25}
    assert all((o['budget']==o['d'])==(o['answer']=='SAT') for o in lines(stats/'pair-sat-dual.jsonl'))
    assert len(lines(stats/'pair-sat.jsonl'))==50
    clean=k['phase_errors']==k['value_errors']==0 and k['mean_score']<308412467306
    if clean:
        assert o and o['verified_shots']==307200 and not(o['phase_errors']+o['value_errors']) and o['mean_score']<309052677000
    else:assert not o
    print('archival ledger checked, fully qualified',clean)
    return clean,s
def archive(clean,s):
    files={}
    for folder in ('kernels','receipts','folded/receipts','proof39/receipts'):
        for p in sorted((root/folder).rglob('*')):
            if not p.is_file():continue
            if p.suffix in ('.exe','.dll','.pyd','.pyc','.so','.obj','.zip','.partial'):continue
            if p.name in ('replay-base.log','replay-forge.log','replay.log','replay-tight.log','narrow.log','last9-pilot.log'):continue
            assert p.stat().st_size<16000000,p
            files[p.relative_to(root).as_posix()]=p
    for name in ['forge','adaptive','tight','lifted','integrated','folded']:
        p=root/name
        digest=s[name]['sha256']
        for f in (p/'receipts'/digest[:16]).glob('*.json'):
            files[f.relative_to(root).as_posix()]=f
        for f in [p/'dqi.resources.json',*(p/'receipts').glob('engine-*.log')]:
            files[f.relative_to(root).as_posix()]=f
    for f in (src/'stack').glob('*.json'):files[f.relative_to(root).as_posix()]=f
    for f in (src/'stack/local').glob('*.resources.json'):files[f.relative_to(root).as_posix()]=f
    for f in ['expected.json','KERNELS.md','LICENSE','NOTICE','README.md','rebuild.ps1','screen.ps1','scope.sh','verify.sh','validate.py','paged.sh','paged_new.cpp','qualify.py','tally.py']:
        files['folded/'+f]=src/f
    files['RESULTS.md']=root/'RESULTS.md'
    base=root if clean else root/'research'
    base.mkdir(exist_ok=True)
    target=base/'evidence.zip'
    with ZipFile(target,'x',compression=ZIP_DEFLATED,compresslevel=7) as z:
        contents=[]
        for name,f in sorted(files.items()):
            val=f.read_bytes();contents.append(f'{hashlib.sha256(val).hexdigest()}  {name}\n')
            item=ZipInfo(name,(2026,12,26,0,0,0))
            item.external_attr=0o100644<<16
            z.writestr(item,val,compress_type=ZIP_DEFLATED,compresslevel=7)
        z.writestr('CONTENTS.sha256',''.join(contents))
    with ZipFile(target) as z:
        assert not z.testzip()
        for v in z.read('CONTENTS.sha256').decode().splitlines():
            h,n=v.split('  ',1)
            assert hashlib.sha256(z.read(n)).hexdigest()==h
    source=base/('source.zip' if clean else 'candidate-source.zip')
    shutil.copyfile(root/'tmp/folded-source.zip',source)
    if clean:
        circuit=root/'dqi.kmb'
        shutil.copyfile(src/'dqi.kmb',circuit)
    else:circuit=src/'dqi.kmb'
    assert sha(circuit)==s['folded']['sha256'] and sha(source)==read(stats/'rebuild-folded.json')['source']
    hashes=''.join(f'{sha(p)}  {p.relative_to(root).as_posix()}\n' for p in (circuit,root/'integrated/dqi.kmb',source,target,root/'RESULTS.md',root/'kernels/PROOFS.md'))
    (root/'SHA256SUMS.txt').write_text(hashes,newline='\n')
    print(hashes)
if __name__=='__main__':
    import sys
    clean,s=verify()
    if '--package' in sys.argv:archive(clean,s)