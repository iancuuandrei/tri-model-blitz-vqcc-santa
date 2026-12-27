# SPDX-License-Identifier: Apache-2.0
"""Check all regenerated outputs byte for byte and promote only a checked source bundle."""
from pathlib import Path
import json,hashlib,zipfile,os
root=Path(__file__).resolve().parent
bundle=root/'standalone'
cold=root/'coldproof'
receipt=root/'receipts/build-check.json'
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def load(p):return json.loads(p.read_text())
def save(p,data):p.write_text(json.dumps(data,indent=2)+'\n',encoding='utf-8')
def verify_zip():
    zname=bundle/'source.zip'
    packed=load(root/'receipts/release-pack.log')
    assert sha(zname)==packed['sha256']
    files={}
    with zipfile.ZipFile(zname) as z:
        assert len(z.namelist())==len(set(z.namelist()))==packed['files'] and z.testzip() is None
        for n in z.namelist():
            assert not n.startswith(('/', '\\')) and '..' not in Path(n).parts and ':' not in n
            assert Path(n).suffix.lower() not in {'.zip','.kmb','.kmx','.dll','.pyd','.so','.exe','.bin','.pyc','.npz','.whl','.tar'}
            data=z.read(n)
            assert '\x00' not in data.decode('utf-8')
            assert data==(cold/n).read_bytes()==(bundle/n).read_bytes(),n
            files[n]=hashlib.sha256(data).hexdigest()
    for name in ('sat_polarized_gf64_and_sqpair.py','sat_prove_polarized_gf16_r5.py',
        'configure_native.py','stage_trace.py','correction_space.py','witness.json','replay_minor.py',
        'NOTICE','LICENSE','EXPECTED.sha256','validate.py','report_runs.py','REBUILD.md','METHOD.md',
        'vendor/jet/runs/20261119T020200Z-return-payments/minor_circuits.cpp'):
        assert name in files
    assert (cold/'LICENSE').read_bytes().find(b'Apache License')>=0
    assert 'LD_PRELOAD' not in (cold/'qualify.ps1').read_text()
    assert (cold/'validate.py').read_bytes()==(root/'focus/validate.py').read_bytes()
    assert (cold/'limit.sh').read_bytes()==(root/'focus/limit.sh').read_bytes()
    assert (cold/'report_runs.py').read_bytes()==(root/'focus/report_runs.py').read_bytes()
    assert not (cold/'tmp/absent-competition-installation').exists()
    save(root/'receipts/archive-manifest.json',dict(archive=packed,files=files))
    return packed

def check_outputs():
    target=(cold/'EXPECTED.sha256').read_text().strip()
    assert sha(root/'dqi.kmb')==target
    stats=[]
    seen=[]
    for dirname in ('focus','final_replay','standalone','coldproof'):
        d=root/dirname
        member=d/load(d/'stack/lowering.json')['selected']
        assert member.is_file()
        assert all(not member.samefile(p) for p in seen)
        seen.append(member)
        raw=d/'stack/full.kmb'
        m=load(member.with_suffix('.resources.json'))
        assert m['sha256']==target and m['static_T']==329929 and m['Q']==889 and m['ops']==66851953
        assert sha(raw)==load(d/'stack/full.resources.json')['sha256']=='da95634f161e695bff6bb113f88fe2aad72251814e9547efd6ef2b8fe6d586d2'
        count=0
        h=hashlib.sha256()
        with (root/'dqi.kmb').open('rb') as expected,member.open('rb') as actual:
            while chunk:=actual.read(4<<20):
                assert expected.read(len(chunk))==chunk
                count+=len(chunk)
                h.update(chunk)
            assert not expected.read(1)
        assert count==597893716 and h.hexdigest()==target
        detail=dict(path=member.relative_to(root).as_posix(),compared_bytes=count,sha256=target,static_T=m['static_T'],
                    Q=m['Q'],ops=m['ops'],raw_sha256=load(d/'stack/full.resources.json')['sha256'])
        if dirname in ('standalone','coldproof'):
            runtime=load(d/'stack/native_runtime.json')
            assert runtime['linux_host_inputs']==[] and load(d/'stack/input.json')['host_inputs']=={}
            detail.update(linux_host_inputs=[],local_kickmix=runtime['local_kickmix'])
        stats.append(detail)
        print('Matched',detail['path'],count,flush=True)
    lib,=(cold/'tmp/native_src').glob('kickmix*.pyd')
    assert stats[-1]['local_kickmix']==sha(lib)
    assert 'Exact GF16 cross and GF4 outer witnesses matched' in (root/'receipts/coldproof.log').read_text()
    assert target in (root/'receipts/coldproof.log').read_text()
    assert load(cold/'receipts/minor.json')['terms_equal']
    assert load(cold/'receipts/correction-space.json')==load(bundle/'receipts/correction-space.json')
    assert load(cold/'receipts/native-polar24.json')==load(bundle/'receipts/native-polar24.json')
    assert load(cold/'receipts/site_audit.json')==load(root/'receipts/site_audit.json')
    assert load(cold/'receipts/seams.json')==load(root/'receipts/seams.json')
    return stats

def publish(p,dest,previous=None):
    if dest.exists() and dest.samefile(p):return
    if dest.exists():
        assert previous is not None and dest.samefile(previous),dest
    new=dest.with_name(dest.name+'.verified')
    assert not new.exists()
    os.link(p,new)
    os.replace(new,dest)
    assert p.samefile(dest)
if __name__=='__main__':
    assert not receipt.exists()
    packed=verify_zip()
    stats=check_outputs()
    for file,name in [('source.zip','source.zip'),('METHOD.md','METHOD.md'),('REBUILD.md','REBUILD.md'),
                      ('NOTICE','release-NOTICE'),('LICENSE','release-LICENSE'),('SOURCES.json','SOURCES.json')]:
        publish(bundle/file,root/name,root/'focus'/file)
    save(receipt,dict(match=True,archive=packed,independent_outputs=len(stats),runs=stats,
         cold_extraction_verified_member_by_member=True,cold_full_search_replay=True,
         comparison='Direct byte comparison across the whole file plus independent SHA-256 checks'))
    print('Release source',packed)

