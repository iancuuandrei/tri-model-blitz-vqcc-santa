# SPDX-License-Identifier: Apache-2.0
"""Deterministic source-only kit. Includes all local SAT/search code and upstream source archives."""
from pathlib import Path
import hashlib,io,zipfile,json,os,sys
ROOT=Path(__file__).resolve().parent
PARENT='0bb91dda61cd4b7b36cb6ac82939b86eba0531d833fa740323ef7ce2372bd4f8'
PKG='00-alphaevolve-arena/research/sota_repos/'
OWN="""LICENSE NOTICE README.md PROOF.md pipeline.ps1 bundle.py env.sh limit.sh local_paths.py
prepare.py coupled.py init_stack.py stack_config.py wave3_config.py integrate.py
compact.py compressed.sh compressed.c audit_results.py memory_test.c
apply_jet.py charts.py converter.py gap_kernels.py gf64_layout.json instrumentation.py
inverse19.py jet_macros.py local_lower.py mode_scan.py neon_kernels.py phase6.py phase_lift.py
polarized_gf16_kernels.py post.py scalar_events.py source_cache.py specialize.py stack_core.py
symmetry.py tower_terms.json validate.py account.py test_arithmetic.py test_wave3_strikes.py
test_jet.py test_pair.py test_phase6.py test_v2_strikes.py test_strike5_endnode.py
trace_scan.py trace_plan.py test_trace_scan.py spectral.cpp optimized.hpp check_terms.cpp field_search.py
convolution.py direct_sat.py joint_leaf.py sat_polarized_gf64_and_sqpair.py""".split()
def sha(b):return hashlib.sha256(b).hexdigest()
def check(k,b):
    p=Path(k)
    assert not p.is_absolute() and not p.drive and '..' not in p.parts
    assert p.suffix.lower() not in {'.kmb','.kmx','.dll','.exe','.so','.whl','.npz','.pyc','.pkl'},k
    assert not b.startswith(bytes.fromhex('d750c7d5c329d326e3cc9f6834f2b8bf'))
    if b.startswith(b'PK\x03\x04'):
        with zipfile.ZipFile(io.BytesIO(b)) as z:
            for n in z.namelist():check(n,z.read(n))
def sources():
    files={n:(ROOT/n).read_bytes() for n in OWN}
    for p in (ROOT/'notices').glob('*'):
        if p.is_file():files['notices/'+p.name]=p.read_bytes()
    if (ROOT/'vendor').is_dir():
        for p in (ROOT/'vendor').rglob('*'):
            if p.is_file() and '__pycache__' not in p.parts:
                files[p.relative_to(ROOT).as_posix()]=p.read_bytes()
    else:
        zpath=ROOT.parent/'dqi_astra_q889_grand_fusion/source.zip'
        assert sha(zpath.read_bytes())==PARENT
        with zipfile.ZipFile(zpath) as z:
            for n in z.namelist():
                if n.startswith(PKG):
                    b=z.read(n)
                    assert (ROOT.parents[2]/n).read_bytes()==b,n
                    files['vendor/'+n[len(PKG):]]=b
    assert sum(k.startswith('vendor/') for k in files)==163
    expected=ROOT/'expected.json'
    if expected.exists():files[expected.name]=expected.read_bytes()
    if (ROOT/'dqi.resources.json').is_file():
        d=json.loads((ROOT/'dqi.resources.json').read_text())
        files['expected.json']=(json.dumps({k:d[k] for k in ('sha256','Q','static_T','ops')},indent=2)+'\n').encode()
    files['source_manifest.json']=(json.dumps({k:sha(v) for k,v in sorted(files.items())},indent=2)+'\n').encode()
    return files

def pack(files):
    blob=io.BytesIO()
    with zipfile.ZipFile(blob,'w') as z:
        for name,data in sorted(files.items()):
            ent=zipfile.ZipInfo(name,date_time=(2026,1,1,0,0,0))
            ent.create_system=3
            ent.external_attr=(0o100755 if name.endswith('.sh') else 0o100644)<<16
            z.writestr(ent,data,compress_type=zipfile.ZIP_DEFLATED,compresslevel=5)
    return blob.getvalue()

def main():
    files=sources()
    for n,b in files.items():check(n,b)
    blob=pack(files)
    assert pack(files)==blob
    archive=ROOT/'source.zip'
    archive.write_bytes(blob)
    with zipfile.ZipFile(archive) as z:
        assert not z.testzip() and sorted(z.namelist())==sorted(files)
        assert all(z.read(n)==data for n,data in files.items())
    print('deterministic source archive',len(files),'entries',len(blob),'bytes',sha(blob),flush=True)
    if len(sys.argv)>1:
        target=(ROOT/sys.argv[1]).resolve()
        assert target.parent==ROOT and not target.exists()
        with zipfile.ZipFile(archive) as z:z.extractall(target)
        assert all((target/n).read_bytes()==b for n,b in files.items())
        print('extracted and checked',target)
if __name__=="__main__":main()
