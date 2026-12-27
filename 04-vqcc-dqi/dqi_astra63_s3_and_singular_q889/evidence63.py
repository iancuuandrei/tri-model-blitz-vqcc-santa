# SPDX-License-Identifier: Apache-2.0
"""Create and digest-check the evidence bundle. All files come from this work directory."""
import os,hashlib,zipfile,sys,json
from pathlib import Path
root=Path(__file__).resolve().parent
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def pack():
    selected=json.loads((root/'decision63.json').read_text())['selected']
    keep=set()
    def add(q):
        q=Path(q)
        p=root/q
        assert p.is_file() and p.resolve().is_relative_to(root) and not p.is_symlink(),p
        assert q.suffix.lower() not in {'.kmb','.kmx','.qed','.dll','.so','.exe','.pyc','.pdb','.obj'},q
        keep.add(q.as_posix())
    for name in ['RESULTS.md','SINGULARITIES.md','ARCHITECTURE.md','decision63.json','cleanup63.json','witness63.json',
      'minor63.json','common63.json','prefix63.json','isolated.json','isolated.log','sparse_iso.json','sparse_iso.log',
      'hoist_iso.json','hoist_iso.log','chart_iso.json','chart_iso.log','pencil_iso.json','pencil_iso.log','dqi.resources.json','EVIDENCE.md','history63.json','inputs63.json','chart_compare63.json','pencil_compare63.json','pencil_failures63.json']:
        add(name)
    for p in root.glob('*.py'):add(p.name)
    for folder,label in [('src','first'),('sparse','sparse'),('hoist','hoist'),('chart','chart'),('pencil','pencil')]:
        if selected!=folder:add(label+'_source.zip')
        p=root/folder
        for n in ('dqi.resources.json','SOURCES.sha256','MODIFIED63.txt','CHANGES63.md','expected.json','LICENSE','NOTICE',
                  'stack/fusion_counts.json','stack/stages.json','stack/calls.json','stack/placement.json','stack/lowering.json','stack/full.resources.json','stack/trace_scan.json','stack/scan_fusion_calls.json'):
            if (p/n).exists():add(Path(folder)/n)
        for f in (p/'receipts').rglob('*'):
            if f.is_file() and f.suffix.lower() in {'.csv','.log','.txt','.json'}:
                add(f.relative_to(root))
        for name in ('unit63.log','emit63.log','lower63.log','summ63.log','tally63.log','controls.json','wrong63.log','candidate63.log',
                     'box.in','rankbox.log','prod62.in','neighbor63.log','neighbor63.out','grow63.json','g63.in','wedge63.out','wedge63.log'):
            if (p/'tmp'/name).is_file():add(Path(folder)/'tmp'/name)
    for f in ('rank63.py','rankbox63.cpp','boxcheck63.py','neighbor63.cpp','growth63.py','growthcheck63.py',
              'wedge63.cpp','wedgecheck63.py','explore63.py','lane63.py','lane63.rs','probe63.cpp','ledger63.py'):
        add('src/'+f)
    for folder in ('sparse','hoist','chart','pencil'):
        add(folder+'/extra63.py');add(folder+'/virtual63.py')
    for f in ['decision.json','expected.json','SOURCES.sha256','fixed-streams.json','RESULTS.md','EVIDENCE.sha256']:
        add('control/'+f)
    for sub in ('Clean','Full'):
        for p in (root/'control'/sub/'receipts').rglob('*.json'):
            if p.name.startswith('replay-') or p.name=='results.json':add(p.relative_to(root))
    file=root/'evidence.zip'
    with zipfile.ZipFile(file.with_suffix('.partial'),'w')as z:
        def write(n,buf):
            k=zipfile.ZipInfo(n,(2026,12,27,0,0,0));k.external_attr=0o100644<<16
            z.writestr(k,buf,compress_type=zipfile.ZIP_STORED if n.endswith('.zip')else zipfile.ZIP_DEFLATED,compresslevel=7)
        digests=[]
        for n in sorted(keep):
            buf=(root/n).read_bytes()
            digests.append(hashlib.sha256(buf).hexdigest()+'  '+n+'\n')
            write(n,buf)
        write('EVIDENCE.sha256',''.join(digests).encode())
    with zipfile.ZipFile(file.with_suffix('.partial'))as z:
        assert not z.testzip()
        assert len(z.namelist())==1+len(keep)
        for ln in z.read('EVIDENCE.sha256').decode().splitlines():
            h,n=ln.split('  ',1)
            assert sha(root/n)==h==hashlib.sha256(z.read(n)).hexdigest()
    file.with_suffix('.partial').replace(file)
    names=['dqi.kmb','source.zip','evidence.zip','RESULTS.md','SINGULARITIES.md','ARCHITECTURE.md','decision63.json','dqi.resources.json']
    text=''.join(sha(root/n)+'  '+n+'\n'for n in names)
    (root/'SHA256SUMS.txt').write_text(text,newline='\n')
    print(len(keep),'evidence files checked, package bytes',file.stat().st_size)
    print(text)
if __name__=='__main__':pack()
