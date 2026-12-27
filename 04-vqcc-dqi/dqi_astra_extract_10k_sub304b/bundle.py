# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import hashlib,sys,zipfile,io,json
W=Path(__file__).parent.resolve()
D=W/'04-google-quantum-vqcc/sota_strike/dqi_astra_q900_17k_gap'
A=W/'00-alphaevolve-arena'
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def savezip(path,files):
    with zipfile.ZipFile(path,'x',zipfile.ZIP_DEFLATED,compresslevel=7)as z:
        for k,f in sorted(files.items()):
            info=zipfile.ZipInfo(k,(2026,12,25,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED
            info.external_attr=(0o100755 if k.endswith('.sh')else 0o100644)<<16
            z.writestr(info,f.read_bytes() if isinstance(f,Path) else f)
def audit(blob):
    with zipfile.ZipFile(io.BytesIO(blob))as z:
        for x in z.namelist():
            assert not x.lower().endswith(('.kmb','.kmx','.dll','.exe','.so','.pyc','.npz')),x
            assert not x.startswith('/') and '..' not in x.split('/') and ':' not in x,x
            body=z.read(x)
            if body.startswith(b'PK\x03\x04'):audit(body)
def source():
    scripts='''account.py apply_jet.py charts.py check_phase.py compile_macros.py controls.cpp converter.py coupled.py
    env.sh extract_opt.py find_pairs.py gap_kernels.py gate_profile.py gf64_layout.json guard_replay.rs hoist6.py
    init_stack.py instrumentation.py inverse19.py jet_macros.py labels.py LICENSE limit.sh local_lower.py
    mode_scan.py neon_kernels.py NOTICE phase_lift.py phase6.py post.py prepare.py profile_control.py
    profile_layers.py rank_cache.py rank_window.py scalar_events.py scope.sh source_cache.py spaces.cpp spaces.py
    specialize.py stack_config.py stack_core.py structured.py symmetry.py test_arithmetic.py test_jet.py
    test_pair.py test_phase6.py tower_terms.json validate.py'''.split()
    files=[f for p in (A,D/'notices') for f in p.rglob('*') if f.is_file()]+[D/s for s in scripts]+[W/'REBUILD.md',W/'replay.ps1']
    seq={p.relative_to(W).as_posix():p for p in files}
    seq.update({'NOTICE':D/'NOTICE','LICENSE':D/'LICENSE'})
    seq['SOURCE_SHA256.txt']=''.join(sha(f)+'  '+k+'\n' for k,f in sorted(seq.items())).encode()
    savezip(W/'source.zip',seq); audit((W/'source.zip').read_bytes())
    print('source archive',len(seq),sha(W/'source.zip'),flush=True)
if __name__=='__main__':source()
