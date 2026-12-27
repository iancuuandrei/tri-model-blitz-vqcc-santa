# SPDX-License-Identifier: Apache-2.0
"""Assemble the measurement packet without including programs or circuit binaries as data."""
from pathlib import Path
import json,hashlib,zipfile,sys
ROOT=Path(__file__).parent.resolve()
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def get(n):return json.loads((ROOT/n).read_text(encoding="utf-8-sig"))
def main():
    report=get('results.json')
    hashes={n:sha(ROOT/n) for n in ('dqi.kmb','source.zip')}
    assert report['sha256']==hashes['dqi.kmb']
    assert report['source_sha256']==hashes['source.zip']
    assert get('receipts/native_replay.json')['replay'].lower()==hashes['dqi.kmb']
    assert get('receipts/repack.json')['extracted_repack_sha256'].lower()==hashes['source.zip']
    assert get('receipts/paired.json')['draws']['1']['identical_failed_lanes']
    assert report['passes']==3 and report['verified_shots']==307200
    files='''LICENSE NOTICE PROOF.md README.md RESULTS.md results.json dqi.resources.json
    evidence.py audit_results.py paired_replay.py
    stack/stages.json stack/trace_scan.json stack/lowering.json stack/jet.json stack/fusion_counts.json
    stack/full.resources.json stack/local/first.resources.json
    receipts/paired.json receipts/paired.log receipts/charges.log receipts/audit.log receipts/counts/charged.json
    receipts/counts/model.json receipts/repack.json receipts/native_replay.json receipts/compact.json
    receipts/input_replay.json release/receipts/build.log release/receipts/jet.log clean/receipts/build.log
    clean/receipts/jet.log
    receipts/official.log receipts/smoke.log receipts/cell_first.log receipts/compressed_depth.log receipts/memory_test.log
    receipts/width.json receipts/trace_plan.json receipts/direct_sat.json receipts/convolution.json
    receipts/fields.json receipts/joint_leaf.json receipts/check_terms.log receipts/cross_terms.txt
    receipts/spectral.log receipts/optimized.log receipts/optimized_xor_circuit.json receipts/spectral_xor_circuit.json
    receipts/build.log receipts/jet.log receipts/lower.log receipts/compact.log'''.split()
    files.extend('receipts/verify/'+p.name for p in (ROOT/'receipts/verify').glob('*.json'))
    if (ROOT/'receipts/rebuild.json').is_file():
        fresh=get('receipts/rebuild.json')
        assert fresh['first_raw']==fresh['second_raw']
        assert fresh['second_final'].lower()==hashes['dqi.kmb']
        assert fresh['source_zip'].lower()==hashes['source.zip']
        files.append('receipts/rebuild.json')
        files.extend('clean/receipts/'+s+'.log' for s in ('build','jet','lower','compact'))
    files=sorted(set(files))
    arc=ROOT/'evidence.zip'
    with zipfile.ZipFile(arc,'w',zipfile.ZIP_DEFLATED) as z:
        for n in files:
            assert (ROOT/n).is_file() and (ROOT/n).stat().st_size>0,n
            z.write(ROOT/n,n)
        z.writestr('evidence_sha256.json',json.dumps({n:sha(ROOT/n) for n in files},indent=2))
    with zipfile.ZipFile(arc) as z:
        assert not z.testzip()
        assert all(z.read(n)==(ROOT/n).read_bytes() for n in files)
    for n in ('evidence.zip','results.json','PROOF.md','RESULTS.md','receipts/optimized_xor_circuit.json'):
        hashes[n]=sha(ROOT/n)
    (ROOT/'SHA256SUMS.txt').write_text(''.join(f'{v}  {n}\n' for n,v in hashes.items()))
    print('Evidence archive',len(files),'entries',arc.stat().st_size)
    print((ROOT/'SHA256SUMS.txt').read_text())
if __name__=="__main__":main()
