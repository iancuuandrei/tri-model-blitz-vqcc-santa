# SPDX-License-Identifier: Apache-2.0
"""Create and independently inspect a compiler archive with only UTF-8 members."""
import hashlib, json, zipfile,os,sys,ast
from pathlib import Path
here=Path(__file__).resolve().parent
scripts="""build_native configure_native verify_windows correction_space stage_trace apply_jet bind_witness cache_text changes charts converter coupled explore_inv extract_factor_order gap_kernels
host_links init_stack instrumentation inverse19 jet_macros local_lower mode_scan native_prep neon_kernels
phase_lift phase6 polar24 polarized_gf16_kernels native_stage native_emit portable_profile account charge_audit post prepare replay_minor report_runs sat_polarized_gf64_and_sqpair
sat_prove_polarized_gf16_r5 scalar_events seams test_seams site_audit source_cache specialize stack_config stack_core
symmetry test_arithmetic test_changes test_jet test_pair test_phase6 validate wave3_config pack""".split()
fixed="""LICENSE NOTICE gf64_layout.json tower_terms.json vendor_hashes.json witness.json rebuild.ps1 emit.sh limit.sh guard_replay.rs rng.rs native_hashes.json qualify.ps1 requirements.txt""".split()
extra="""EXPECTED.sha256 README.md METHOD.md REBUILD.md SOURCES.json test_polar24.py test_terminal.py""".split()
def add_text(z,name,p,seen):
    assert not p.is_symlink() and p.is_relative_to(here) and '..' not in p.parts
    assert name not in seen and not p.suffix.lower() in {'.npz','.so','.zip','.kmb','.kmx','.dll','.pyd','.bin','.exe','.pyc','.o','.whl','.tar'}
    raw=p.read_bytes()
    text=raw.decode('utf-8')
    assert '\x00' not in text
    if '/' not in name and p.suffix=='.py':ast.parse(text)
    seen[name]=hashlib.sha256(raw).hexdigest()
    i=zipfile.ZipInfo(name,date_time=(2026,12,26,0,0,0))
    i.compress_type=zipfile.ZIP_DEFLATED
    i.external_attr=(0o100755 if name.endswith('.sh') else 0o100644)<<16
    z.writestr(i,raw)
def main():
    names=fixed+[s+'.py' for s in scripts]+[n for n in extra if (here/n).exists()]
    if 'EXPECTED.sha256' not in names and '--trial' not in sys.argv:raise RuntimeError('No circuit hash')
    files=json.loads((here/'vendor_hashes.json').read_text())
    names+=list(files)
    native=json.loads((here/'native_hashes.json').read_text())
    names+=['native_sources/'+k for k in native]
    assert all(hashlib.sha256((here/'native_sources'/k).read_bytes()).hexdigest()==v for k,v in native.items())
    names+=[p.relative_to(here).as_posix() for p in (here/'notices').glob('*') if p.is_file()]
    dest=here/('trial.zip' if '--trial' in sys.argv else 'source.zip')
    seen={}
    with zipfile.ZipFile(dest,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for name in sorted(names):add_text(z,name,here/name,seen)
    assert all(seen[k]==v for k,v in files.items())
    with zipfile.ZipFile(dest) as z:
        assert set(z.namelist())==set(seen)
        for k in z.namelist():assert hashlib.sha256(z.read(k)).hexdigest()==seen[k]
        if '--unpack' in sys.argv:
            d=here/'cold'
            d.mkdir()
            z.extractall(d)
    print(json.dumps(dict(path=dest.name,files=len(seen),sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),bytes=dest.stat().st_size)))
if __name__=='__main__':main()

