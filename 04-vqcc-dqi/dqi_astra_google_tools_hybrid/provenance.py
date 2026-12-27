# SPDX-License-Identifier: Apache-2.0
"""Record the actual source pins and reproduce the licence and attribution chain."""
from pathlib import Path
import hashlib, json, shutil, zipfile
from prepare import ROOT,REPOS,SOURCE,KIT,PAIR,PROJECT,JET,sha
base=ROOT/'notices'
base.mkdir(exist_ok=True)
repos={}
for name in ['manwithacat-voodoo','acceleratorer-vqcc','google-vqcc-compilers','manwithacat-tools','manwithacat-kickmix-engine','jakedamico-vqcc']:
    src=REPOS/name
    head=(src/'.git/HEAD').read_text().strip()
    if head.startswith('ref: '):head=(src/'.git'/head[5:]).read_text().strip()
    repos[name]=head
    for doc in ['LICENSE','NOTICE']:
        if (src/doc).is_file():shutil.copyfile(src/doc,base/(name+'.'+doc))
shutil.copyfile(SOURCE/'LICENSE',ROOT/'LICENSE')
for src,dst in [(SOURCE/'CREDITS.md','m4.CREDITS.md'),(SOURCE/'NOTICE','m4.NOTICE'),(SOURCE/'UPSTREAM.md','m4.UPSTREAM.md'),
                (PAIR/'NOTICE','pair.NOTICE'),(REPOS/'manwithacat-voodoo/vendor/syed-asad-ali-v12/NOTICE','syed.NOTICE')]:
    shutil.copyfile(src,base/dst)
unpacked=REPOS/'manwithacat-voodoo/vendor/syed-asad-ali-v12/dqi_source.zip'
critical=[unpacked,JET/'source_zip',KIT/'tools/dqi_public_cut18/notebook/retain.py',PROJECT/'data/official/verifiers/dqi/verify_submission_dqi.py',PROJECT/'data/official/kickmix/kickmix.so']
critical+=list((REPOS/'google-vqcc-compilers/src').glob('*.py'))
critical+=list((REPOS/'manwithacat-tools/scripts').glob('qhdl*.py'))+[REPOS/'manwithacat-tools/scripts/dqi_fast_rank.py']
critical+=[x for x in PAIR.glob('*.py') if x.name not in {'ja_terms.py','jb_terms.py'}]
pins={str(p.relative_to(PROJECT.parent).as_posix()):sha(p) for p in critical}
archive_meta=[]
for p in (unpacked,JET/'source_zip'):
    with zipfile.ZipFile(p) as z:
        names=z.namelist()
        undecided=[n for n in names if Path(n).suffix.lower() in {'.kmb','.kmx','.npz','.so','.exe','.dll'}]
        assert not undecided
        archive_meta.append(dict(file=p.name,sha256=sha(p),members=len(names),circuit_files=undecided))
wheels=[dict(name=p.name,sha256=sha(p)) for p in (ROOT/'engine').glob('*.whl')]
for wh in wheels:assert wh['sha256']+'  '+wh['name'] in (ROOT/'engine/SHA256SUMS.txt').read_text()
(ROOT/'provenance.json').write_text(json.dumps(dict(repositories=repos,files=pins,archives=archive_meta,engine=wheels),indent=2)+'\n')
print(repos,archive_meta,wheels)
