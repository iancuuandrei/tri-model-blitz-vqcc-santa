# SPDX-License-Identifier: Apache-2.0
"""Provision an isolated, circuit-free copy of the Apache-2.0 compiler sources.
Original decoder by Syed Asad Ali. M4 compiler by Matt Liston and contributors.
All adaptations are local to the new output directory. No public circuit input.
"""
from pathlib import Path
import hashlib, json, os, shutil, sys, zipfile
ROOT=Path(__file__).resolve().parent
PROJECT=ROOT.parents[1]
REPOS=PROJECT.parent/'00-alphaevolve-arena/research/sota_repos'
SOURCE=REPOS/'acceleratorer-vqcc/src/dqi/qv2_m4'
KIT=SOURCE/'kit/repo'
PAIR=KIT/'tools/dqi_pair_v12'
JET=KIT/'runs/20261119T035200Z-dqi-split-finish/jet_terminal17_kit'
FROZEN='5aa1727788f0d7911bc1b7ff73095d009b11bd6381aa719bcfc73a87e13dfbc5'
SYED='49e2b331d4008afb724985caf1038765b7a910f08838b590bf6e8fb692772763'
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def replace(s,before,after):
    assert s.count(before)==1, (before,s.count(before))
    return s.replace(before,after)
def write(path,s):
    path.parent.mkdir(exist_ok=True,parents=True)
    path.write_text(s,encoding='utf-8',newline='\n')
def unpack(archive,root,digest,files=None):
    assert sha(archive)==digest
    with zipfile.ZipFile(archive) as z:
        if files is not None:assert set(z.namelist())==set(files)
        for k in z.namelist():
            assert not Path(k).is_absolute() and '..' not in Path(k).parts
            assert Path(k).suffix.lower() not in ('.kmx','.kmb','.npz','.so','.exe','.dll')
            if files is not None:assert hashlib.sha256(z.read(k)).hexdigest()==files[k]
            if k.endswith('/'):continue
            local=root/k
            local.parent.mkdir(exist_ok=True,parents=True)
            local.write_bytes(z.read(k))
def prepare(name,early=False):
    assert name.isidentifier()
    out=ROOT/name
    out.mkdir(exist_ok=False)
    code=out/'code'
    code.mkdir()
    host=PROJECT/'data/official'
    cfg=json.loads((KIT/'tools/dqi_public_cut18/kit.json').read_text())
    for k,h in cfg['host_inputs'].items():assert sha(host/k)==h,k
    # The Voodoo source archive is byte-identical to the compiler's v12 input.
    archive=REPOS/'manwithacat-voodoo/vendor/syed-asad-ali-v12/dqi_source.zip'
    if not archive.exists():archive=KIT/cfg['archive']['path']
    assert sha(archive)==SYED==cfg['archive']['sha256']
    unpack(archive,out/'conf_build',SYED)
    native=out/'conf_build/dqi_source/src/pro1_controller_bundle/1_task'
    # The source guard checks the hashes of these two external dependencies.
    for original,local in [('kickmix/kickmix.so','official/kickmix.so'),('verifiers/dqi/verify_submission_dqi.py','verifiers/dqi/verify_submission_dqi.py')]:
        (native/local).parent.mkdir(exist_ok=True,parents=True)
        shutil.copyfile(host/original,native/local)
    frozen=out/'fixed_input'
    unpack(JET/'source_zip',frozen,FROZEN,json.loads((JET/'sources.json').read_text())['files'])
    deny={'ja_terms.py','jb_terms.py','dqi_source_zip','source_zip','frozen_entry.py','sources.json'}
    for d in ['runs','src','tools/dqi_pair_v12']:
        for p in (KIT/d).rglob('*'):
            if not p.is_file() or p.name in deny or p.suffix not in ('.py','.json','.dat'):continue
            dst=frozen/p.relative_to(KIT)
            if not dst.exists():
                dst.parent.mkdir(exist_ok=True,parents=True)
                shutil.copyfile(p,dst)
    for p in PAIR.glob('*.py'):
        if p.name not in deny:shutil.copyfile(p,code/p.name)
    shutil.copyfile(KIT/'tools/dqi_public_cut18/notebook/retain.py',code/'retain.py')
    for f in ('NOTICE','LICENSE'):shutil.copyfile(PAIR/f,code/f)
    # No imported J_A or J_B tables. Build the early joint halves using field arithmetic.
    ext=(code/'confluent_ext.py').read_text()
    i=ext.index("        if kind == 'A' and USE_JB:")
    j=ext.index("        term = (lambda:",i)
    ext=ext[:i]+'        # Hybrid revision: use the native 84/99-term subroutines for early nodes.\n'+ext[j:]
    ext=ext.replace('USE_JA = True','USE_JA = False').replace('USE_JB = True','USE_JB = False')
    write(code/'confluent_ext.py',ext)
    # Keep compiler source, prior releases and scratch local. Run the existing
    # register allocator, arithmetic, post-passes and gate writer unchanged.
    driver=(code/'component.py').read_text()
    i=driver.index('BUILD = Path(')
    j=driver.index('sys.path.insert(0, str(ROOT',i)
    driver=driver[:i]+"""# Hybrid revision: operate on source prepared from the two pinned archives.
ROOT = a.out / 'conf_build/dqi_source/src'
sys.path.insert(0, str(a.out.parent))
import instrumentation as trace
trace.cache_sources(ROOT)
"""+driver[j:]
    driver=replace(driver,'V7.configure()',"V7.configure()\ntrace.finish_cache()\nprint('v7 configured', flush=True)")
    driver=replace(driver,"b = km.CircuitBuilder(); b.set_max_qubits(a.maxq)","b = trace.Meter(km.CircuitBuilder(), a.out); b.set_max_qubits(a.maxq)")
    driver=replace(driver,"elif a.mode == 'full':\n","elif a.mode == 'full':\n    trace.install(V7, CE, inst, b, a.out)\n")
    driver=replace(driver,"c = b.finish_circuit()","b.complete()\nc = b.finish_circuit()")
    write(code/'component.py',driver)
    if early:
        # Node 6 has four remaining double nodes. Two 166-term half
        # steps replace 183+198 terms. The two rank-one endpoints cost 168.
        # At node 5 the corresponding saving would be negative.
        block=frozen/'runs/20261119T020000Z-dqi-peak/build_seed_repair.py'
        write(block,'# Hybrid revision: enter the aligned chart at 6.\n'+replace(block.read_text(),"'7,8,9,10,11,12,13,14,15,16'","'6,7,8,9,10,11,12,13,14,15,16'"))
        write(code/'confluent_ext.py',replace(ext,'ALIGNED = (7, 8, 9','ALIGNED = (6, 7, 8, 9'))
        tensor=frozen/'runs/20261119T020200Z-return-payments/aligned_native.py'
        s=replace(tensor.read_text(),'def half_terms(a,j,typ,real):',
                  "# Hybrid revision: reuse the same immutable field tensor across nodes.\n@cache\ndef _table(path):return json.loads(path.read_text())['terms']\ndef half_terms(a,j,typ,real):")
        write(tensor,replace(s,"pair=json.loads(PAIR_FILE.read_text())['terms']","pair=_table(PAIR_FILE)"))
        driver=replace(driver,'trace.cache_sources(ROOT)','import source_cache\nclose_sources=source_cache.activate(ROOT)')
        driver=replace(driver,'trace.finish_cache()','close_sources()')
        write(code/'component.py',driver)
    # Use the narrow driver's ordinary raw component call. The upstream post
    # passes may be applied to this newly generated member independently.
    runner=frozen/'runs/20261119T035200Z-dqi-split-finish/terminal_jet_latest.py'
    opts=(JET/'frozen_entry.py').read_text().split("sys.argv.extend('")[1].split("'.split()")[0]
    write(out/'run.py',"""# SPDX-License-Identifier: Apache-2.0
import os,sys
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
src=here/'fixed_input/runs/20261119T035200Z-dqi-split-finish/terminal_jet_latest.py'
sys.argv=[str(src),'--src',str(here/'conf_build'),'--official',str(here.parents[2]/'data/official'),'--out',str(here)]
sys.argv.extend("""+repr(opts)+""".split())
sys.argv.append('--raw-only')
exec(compile(src.read_text(),str(src),'exec'),dict(__name__='__main__',__file__=str(src)))
""")
    # Trace the converter and its inverse separately without altering arithmetic.
    hook=frozen/'runs/20261118T033800Z-dqi-block-source/fusion_hook.py'
    text=hook.read_text()
    text=replace(text,'        data=run(builder,D,N);',"""        # Hybrid revision: expose stage boundaries to the resource counter.
        builder.stage('converter')
        data=run(builder,D,N);""")
    text=replace(text,'        run(builder,D,N,True,data);',"""        builder.stage('converter_return')
        run(builder,D,N,True,data);""")
    write(hook,text)
    from coupled import apply
    apply(frozen/'runs/20261118T033800Z-dqi-block-source/emit_finish_member.py')
    assert runner.exists()
    write(out/'input.json',json.dumps(dict(archive=str(archive),v12=SYED,m4=FROZEN,skipped=sorted(deny),host_inputs=cfg['host_inputs'],flags=opts,directory=name,aligned_from=6 if early else 7),indent=2))
    print('prepared',out)
if __name__=='__main__':prepare(sys.argv[1],'--early' in sys.argv)
