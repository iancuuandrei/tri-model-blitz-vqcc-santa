# SPDX-License-Identifier: Apache-2.0
"""Retain reproducibility evidence for the two full builds and the standalone divider."""
from rebuild import ROOT,sha,evidence,archive
import json,zipfile

def main():
    report=json.loads((ROOT/'front4/check.json').read_text())
    proof=json.loads((ROOT/'front4/measurement_proof.json').read_text())
    assert report['kmx_sha256']==proof['kmx_sha256']==sha(ROOT/'front4/roundtrip.kmx')
    assert report['rows']==proof['domain']==3133452 and report['expected_divider_toffolis']==498
    evidence()
    with zipfile.ZipFile(ROOT/'evidence.zip') as f:
        blobs={n:f.read(n) for n in f.namelist()}
    for n in ('front_check.py','bundle_evidence.py','front4/check.json','front4/roundtrip.kmx',
              'front4/measurement_proof.json','baseline/vqk.json','baseline/build.json','analysis/angle_proof_check.json'):
        blobs[n]=(ROOT/n).read_bytes()
    blobs['analysis/ideal-and-parity.log']=(ROOT/'tmp/searchfit.log').read_bytes()
    blobs['analysis/packed-search.log']=(ROOT/'tmp/affine.log').read_bytes()
    blobs['analysis/archive-rebuild.log']=(ROOT/'tmp/isolation.log').read_bytes()
    out=archive('evidence.zip',blobs)
    with zipfile.ZipFile(out) as f:
        assert f.testzip() is None
        assert f.read('source.zip')==(ROOT/'source.zip').read_bytes()
        for folder in ('output','delta_output'):
            assert f.read(folder+'/invsqrt.kmb')==(ROOT/folder/'invsqrt.kmb').read_bytes()
        print('checked',len(f.namelist()),'evidence files')
if __name__=='__main__':main()
