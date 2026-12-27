# SPDX-License-Identifier: Apache-2.0
"""Check all cross-file claims and package just the release, without local caches."""
from pathlib import Path
import math, json, zipfile, hashlib
from fractions import Fraction
def read(name):return json.loads(Path(name).read_text(encoding='utf-8-sig'))
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
M=3133452
def audit():
    trial=read('selected.json')
    proof=read('selected_proof.json')
    qhdl=read('qhdl.json')
    fast=read('selected_vqk.json')
    fit=read(trial['fit']+'_fit.json')
    a=read('split.json')
    d=read('sub28.json')
    c=read('stream.json')
    assert trial['fit']=='dither25' and trial['Q']==51
    assert fast['status']=='PASS' and fast['failed_shots']==0 and fast['verified_shots']==M
    assert fast['circuit_sha256']==digest('invsqrt.kmb')
    assert proof['branch_residuals']==proof['bad_outputs']==0
    assert proof['n']==M and proof['hmr_variables']==trial['measures']
    assert proof['conditional_replays']==trial['gates']['PUSH_CONDITION']
    assert qhdl['verdict']=='EQUIVALENT_ON_ACTIVATING_SAMPLES' and qhdl['n_rows']==M
    assert qhdl['child']==digest('invsqrt.kmx')[:12] and qhdl['parent']==digest('route_control.kmx')[:12]
    assert all(r['equivalent'] for r in qhdl['runs'])
    assert proof['ops']==fast['num_ops']==trial['ops']
    assert fast['num_qubits']==trial['Q']==proof['Q']
    assert fast['min_margin_units']==fit['margin']>0 and fit['failed']==0
    assert fast['worst_x']==fit['worst_x'] and fast['rotation_count']==fit['rotations']
    assert fast['max_toffoli_count']==trial['gates']['CCX']+trial['gates']['CSWAP']
    assert digest('selected.raw')==digest(trial['fit']+'.raw')
    assert Path('selected.raw').stat().st_size==M*8
    for line in Path('invsqrt.tsv').read_text().splitlines():
        j,t=line.split()
        assert Fraction(t)*(1<<63)==fit['angles'][int(j)]
    count=Fraction(0)
    active=0
    for line in Path('invsqrt.kmx').read_text().splitlines():
        g=line.split()[0]
        if g=='PUSH_CONDITION':
            assert not active
            active=1
        if g=='POP_CONDITION':
            assert active
            active=0
        if g in ('CCX','CSWAP','CCZ'):count+=Fraction(1,1+active)
    assert not active and count==trial['toffoli']
    assert abs(fast['score']/trial['Q']-fast['toffoli_count']-fit['charge'])<1e-8
    assert a['residual_lp']['failed']==0 and all(p['bad']==0 for p in c) and d['lp']['lp_upper_units']<0
    floor=46*(2*(216+283)+(.56*math.log2((1<<64)*33/(math.pi*math.isqrt((1<<80)//M)))+5.3)*33/4+.25)
    summary=dict(binary_sha256=digest('invsqrt.kmb'),word_sha256=digest('selected.raw'),
        circuit_text_sha256=digest('invsqrt.kmx'),N=M,Q=trial['Q'],expected_toffoli=float(count),
        measured_score=fast['score'],score_expectation=trial['expected_score'],restricted_floor=floor,
        failed_shots=fast['failed_shots'],branch_residuals=proof['branch_residuals'],
        qhdl_verdict=qhdl['verdict'],three_salt_official_runs=0,admitted=False)
    print(json.dumps(summary,indent=2))
    Path('audit.json').write_text(json.dumps(summary,indent=2))
def package():
    parts='''README.md METHOD.md LICENSE NOTICE invsqrt.kmb invsqrt.kmx invsqrt.tsv selected.json
    selected_vqk.json selected_proof.json qhdl.json qhdl.log route_control.kmx price.json
    dither24_fit.json dither25_fit.json dither26_fit.json split.json barriers.json stream.json
    sub28.json B_fit.json reflect.json proof.json vqk.json audit.json
    reproduce.ps1 verify.sh exact.py fitfiles.py select_build.py build.py rev.py pack.py
    kernel.cpp proof.cpp split.cpp split.py stream.py barriers.py sub28.py audit.py'''.split()
    manifest=''.join(digest(x)+'  '+x+'\n' for x in parts)
    Path('SHA256SUMS').write_text(manifest)
    with zipfile.ZipFile('reflection-research.zip','w',zipfile.ZIP_DEFLATED) as out:
        for x in parts+['SHA256SUMS']:out.write(x)
    with zipfile.ZipFile('reflection-research.zip') as inp:
        assert inp.testzip() is None
        for x in parts:assert hashlib.sha256(inp.read(x)).hexdigest()==digest(x)
    print('Archive verified',len(parts)+1,'files')
if __name__=='__main__':audit();package()
