# SPDX-License-Identifier: Apache-2.0
"""Package the source from scratch only after the non-serializing gate."""
from prepare36 import *
def stage(name):
    gate=read(ROOT/'receipts/gate.json')
    assert gate['PROJECTED']['emission_threshold_met'] and gate['PROJECTED']['isolated_margin_after_guard_and_lost_cache']>=500
    assert gate['VERIFIED']['peak']==889 and gate['VERIFIED']['new_raw']==325449
    dry=ROOT/'tmp/check01'
    dest=ROOT/name
    assert name in ('candidate','rebuild') and not dest.exists()
    # Read each named source from the original archive. Only the six compiler
    # changes and study notices are inherited from the dry-run test.
    origin=OLD/'source.zip'
    assert sha(origin)=='bd68529feedb8bac9805ccf1291addd5bb4111ac7cad10e72ec4189ec2ebb969'
    if name=='rebuild':
        with zipfile.ZipFile(ROOT/'source36.zip') as z:
            assert all(not Path(k).is_absolute() and '..' not in Path(k).parts and Path(k).suffix.lower() not in ('.kmx','.kmb') for k in z.namelist())
            dest.mkdir()
            z.extractall(dest)
        return
    assert not (ROOT/'source36.zip').exists()
    with zipfile.ZipFile(origin) as z:
        assert all(not Path(k).is_absolute() and '..' not in Path(k).parts and Path(k).suffix.lower() not in ('.kmx','.kmb') for k in z.namelist())
        dest.mkdir()
        z.extractall(dest)
    for k in ('leaf36.py','router36.py','stack/code/npclose.py','s1_dual.py','return_pass.py'):
        shutil.copyfile(dry/k,dest/k)
    assert sha(dest/'leaf36.py')==sha(ROOT/'chair/leaf36.py') and sha(dest/'router36.py')==sha(ROOT/'chair/router36.py')
    comp=dest/'stack/code/component.py'
    s=comp.read_text()
    suffix=s[s.index('c = b.finish_circuit()'):]
    plain=(dry/'stack/code/component.py').read_text()
    put(comp,plain[:plain.index("print('VERIFIED ledger end")]+suffix)
    patch(dest/'resources55.py',[('extract=55213','extract=55093'),('converter=42194','converter=42098'),('converter_return=47038','converter_return=46846'),('synthesis_return=36102','synthesis_return=35970'),('extract_return=59973','extract_return=59849')])
    patch(dest/'sites.py',[('99,42,84,15,19,60,15,4','99,42,84,15,15,60,15,4'),("assert counted('/narrow19 >')==195*19","assert counted('/narrow19 >')==29*19\nassert counted('/inplace15 >')==166*15"),
        ("saved==82","saved==210"),("==190+202","==186+202"),("candidate_with_exit","candidate_with_exit_r36"),
        ("(293 if i<=8 else 294) if merged else 218","(289 if i<=8 else 290) if merged else 214")])
    # Emission itself, without unrelated tests that generate other artifacts.
    put(dest/'emit.sh',"""#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
"$PY" -uB "$PWD/jet_macros.py"
"$PY" -uB "$PWD/stack/code/component.py" --src "$PWD/stack/conf_build" --official "$OFFICIAL" --out "$PWD/stack" fullnp
""")
    # Keep compiler and lowering scopes at or below 370 MiB. Validation uses
    # the original launcher limits and the original unmodified verifier.
    patch(dest/'run76.sh',[('else high=380M; max=400M; fi','elif [[ "$1" == native ]]; then high=380M; max=400M; else high=332M; max=370M; fi')])
    patch(dest/'select76.py',[("if '--measure' not in sys.argv:","if '--measure' not in sys.argv and (root/'expected36.json').exists():"),("read('expected.json')","read('expected36.json')")])
    # No path for backing files outside the selected workspace. Use an
    # immediately unlinked regular file when the filesystem lacks O_TMPFILE.
    for k in ('arena76.cpp','paged_new.cpp'):
        p=dest/k;data=p.read_text()
        assert data.count('int fd=open("/var/tmp",O_TMPFILE|O_RDWR|O_CLOEXEC,0600);')==1
        data=data.replace('int fd=open("/var/tmp",O_TMPFILE|O_RDWR|O_CLOEXEC,0600);','''// R36. Only use the designated TMPDIR inside the research subtree.
    const char* dir=std::getenv("TMPDIR");
    if (!dir || !*dir) std::abort();
    int fd=open(dir,O_TMPFILE|O_RDWR|O_CLOEXEC,0600);
    if(fd<0) {
        char file[4096];
        int k=std::snprintf(file,sizeof file,"%s/region36.XXXXXX",dir);
        if(k<=0 || k>=int(sizeof file)) std::abort();
        fd=mkostemp(file,O_CLOEXEC);
        if(fd>=0 && unlink(file)) {close(fd);std::abort();}
    }''')
        put(p,data)
    notice="""R36. Apache-2.0. DQI research on norm reappearance. Original leaf36.py and router36.py. Adapted from the unmodified DQI 76 archive bd68529feedb8bac9805ccf1291addd5bb4111ac7cad10e72ec4189ec2ebb969. Changes to component.py, return_pass.py, s1_dual.py and npclose.py incorporate the delayed signs. Changes to sites.py and resources55.py reflect the new gate counts. Changes to arena76.cpp, paged_new.cpp, emit.sh, run76.sh, select76.py and rebuild36.sh concern local storage, measurement and reproducibility. Retain all original notices. No third-party circuit file is an input.
"""
    put(dest/'NOTICE',(dest/'NOTICE').read_text().rstrip()+'\n\n'+notice)
    put(dest/'rebuild36.sh',(ROOT/'chair/rebuild36.sh').read_text())
    put(dest/'README36.md',"""# DQI R36
Use rebuild36.sh in a fresh directory, with PY, OFFICIAL and CPUS as required by the original README. The older expected.json, controls and notes describe the source archive. The R36 resources and digest are reported by select76.py --measure. Check the digest against the independent rebuild before use. The official and native validators remain unchanged. No uploads.
""")
    names=sorted(p.relative_to(dest).as_posix() for p in dest.rglob('*') if p.is_file() and p.name!='SOURCES.sha256')
    put(dest/'SOURCES.sha256',''.join(f'{sha(dest/k)}  {k}\n' for k in names))
    with zipfile.ZipFile(ROOT/'source36.zip','x',zipfile.ZIP_DEFLATED) as z:
        for k in names+['SOURCES.sha256']:
            z.writestr(zipfile.ZipInfo(k,(2026,12,29,0,0,0)),(dest/k).read_bytes(),compress_type=zipfile.ZIP_DEFLATED)
    print('VERIFIED source',len(names),sha(ROOT/'source36.zip'))
if __name__=='__main__':stage(sys.argv[1])
