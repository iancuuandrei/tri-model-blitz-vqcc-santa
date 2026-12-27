# SPDX-License-Identifier: Apache-2.0
"""Build a source-only archive and exercise its generator from a clean extraction."""
from pathlib import Path
import sys, os, json, hashlib, subprocess, zipfile, time, tempfile
ROOT=Path(__file__).resolve().parent
SOURCES="""
README.md METHOD.md NOTICE LICENSE expected.sha256
build.py binary.py core.py front.py h1.py numeric.py program.py logic.py prefix.py rare.py
bm.py endpoint.py scale.py stream.py decisions.py carry_emit.py carry_synth.py
hsearch.py early.py oracle.py delta.py lanes.py
searchfit.py screen.py screen.cpp branches.py domain.py certify.py check.sh
rebuild.py reproduce.ps1 rank_search.py resynth.py folded.py nested.py factor_signs.py
class_opt.py rankfit.py residue.py residue_search.py sat_residue.py router.py
affine_erase.py proof_rewrites.py survey.py scale_trials.py recalibrate.py
solve_carry.py ghost.py delay.py shear_search.cpp two_shears.cpp
analysis/decisions.json analysis/lift.json analysis/carry_cofactor.json analysis/signs.json
analysis/fit.json analysis/orders.json analysis/residue.json analysis/w23_nested.json
analysis/neon_basis.json
vendor/imodel.py vendor/invsqrt_fc_arith.py vendor/invsqrt_fc_kit.py
vendor/invsqrt_fc_narrow.py vendor/invsqrt_fc_narrow_r32.json vendor/r32_inv-clean_pebble.py vendor/r31_inv-wire_invadd.py
vendor/invsqrt_fk_minand_sb.py vendor/invsqrt_fw_chiprog.py vendor/root.py vendor/norm_root.py
vendor/m7_prog_w23.json vendor/m7_prog_w24.json vendor/w22_k6_m7_fc16.json
vendor/sc8_q18.prog.json vendor/sc8_q19.prog.json vendor/sc8_q20.prog.json vendor/sc8_q21.prog.json
""".split()
TARGETS=('output',)
ARTIFACTS=('parent.kmx','invsqrt.kmx','invsqrt.kmb')

def digest(b):return hashlib.sha256(b).hexdigest()
def sha(path):return digest(path.read_bytes())
def write(p,b):p.write_bytes(b.encode('utf8'))
def inventory():
    return sorted(SOURCES+[p.relative_to(ROOT).as_posix() for p in (ROOT/'LICENSES').rglob('*') if p.is_file()])

def archive(filename,files):
    path=ROOT/filename
    with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED,compresslevel=9) as f:
        for name,blob in sorted(files.items()):
            zi=zipfile.ZipInfo(name,date_time=(2026,12,26,0,0,0))
            zi.create_system=3
            zi.external_attr=(0o100755 if name.endswith('.sh') else 0o100644)<<16
            f.writestr(zi,blob,compress_type=zipfile.ZIP_DEFLATED,compresslevel=9)
    write(ROOT/(filename+'.sha256'),sha(path)+'  '+filename+'\n')
    print(filename,sha(path),path.stat().st_size,flush=True)
    return path

def make_source():
    hashes=[sha(ROOT/f/a)+'  '+f+'/'+a for f in TARGETS for a in ARTIFACTS]
    write(ROOT/'expected.sha256','\n'.join(hashes)+'\n')
    src={p:(ROOT/p).read_bytes() for p in inventory()}
    assert not any(n.lower().endswith(('.kmb','.kmx','.dll','.exe','.npz','.zip')) for n in src)
    src['MANIFEST.sha256']=''.join(digest(b)+'  '+k+'\n' for k,b in sorted(src.items())).encode()
    return archive('source.zip',src)

def check_manifest(base=ROOT):
    for line in (base/'MANIFEST.sha256').read_text().splitlines():
        h,n=line.split('  ',1)
        p=base/n
        assert p.resolve().is_relative_to(base) and sha(p)==h,n

def verify_archive():
    p=ROOT/'source.zip'
    (ROOT/'tmp').mkdir(exist_ok=True)
    dest=Path(tempfile.mkdtemp(prefix='isolated-',dir=ROOT/'tmp'))
    with zipfile.ZipFile(p) as f:
        assert all((dest/n).resolve().is_relative_to(dest) for n in f.namelist())
        assert not any(n.endswith(('.kmb','.kmx','.dll','.exe','.npz')) for n in f.namelist())
        f.extractall(dest)
    check_manifest(dest)
    report=dict(source_sha256=sha(p),python=sys.version,files={},source_only=True)
    env=dict(os.environ,PYTHONHASHSEED='7429',PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    env.pop('PYTHONPATH',None)
    for folder in TARGETS:
        variant='root'
        subprocess.run([sys.executable,'-B','build.py','--variant',variant,'--folder',folder],
                       check=True,cwd=dest,env=env)
        check_manifest(dest)
        for a in ARTIFACTS:
            rel=folder+'/'+a
            original=(ROOT/rel).read_bytes()
            assert (dest/rel).read_bytes()==original,rel
            report['files'][rel]=dict(bytes=len(original),sha256=digest(original))
    report['identical']=True
    write(ROOT/'analysis/rebuild.json',json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))

def evidence():
    rep=json.loads((ROOT/'analysis/rebuild.json').read_text())
    assert rep['source_sha256']==sha(ROOT/'source.zip') and rep['identical']
    names=['source.zip','source.zip.sha256','README.md','METHOD.md','NOTICE','LICENSE','expected.sha256',
           'analysis/recalibrate.json','analysis/rebuild.json','analysis/screens.json','analysis/divider_trials.txt']
    for folder in TARGETS:
        files=(*ARTIFACTS,'vqk.json','build.json','alloutcome.json','qhdl.log','measurement_proof.json','domain.json','affine_proof.json')
        names.extend(folder+'/'+f for f in files)
        g=lambda n:json.loads((ROOT/folder/n).read_text())
        v=g('vqk.json');a=g('alloutcome.json');b=g('measurement_proof.json');d=g('domain.json')
        assert v['status']=='PASS' and v['verified_shots']==a['n_rows']==b['domain']==d['rows']==3133452
        assert v['circuit_sha256']==sha(ROOT/folder/'invsqrt.kmb')
        assert a['verdict']=='EQUIVALENT_ON_ACTIVATING_SAMPLES' and not a['targets_skipped'] and not a['uncovered_targets']
        assert b['kmx_sha256']==d['kmx_sha256']==sha(ROOT/folder/'invsqrt.kmx')
        assert a['parent']==sha(ROOT/folder/'parent.kmx')[:12] and a['child']==b['kmx_sha256'][:12]
        assert v['min_margin_units']==d['margin']
        af=g('affine_proof.json')
        assert af['kmx_sha256']==sha(ROOT/folder/'invsqrt.kmx') and af['rows']==3133452
        assert af['verified_affine_equalities']==len(g('build.json')['affine_rewrites'])
    archive('evidence.zip',{p:(ROOT/p).read_bytes() for p in names})
if __name__=='__main__':
    for action in sys.argv[1:]:
        {'source':make_source,'verify':verify_archive,'manifest':check_manifest,'evidence':evidence}[action]()
