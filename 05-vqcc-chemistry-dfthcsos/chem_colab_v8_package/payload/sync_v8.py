# SPDX-License-Identifier: Apache-2.0
"""Append-only Drive journal. The zip filename commits the content digest."""
import os,shutil,tempfile,time,zipfile
from pathlib import Path
from v8_utils import sha,ROOT

def publish(src,dest):
    dest.parent.mkdir(parents=True,exist_ok=True)
    tmp=dest.with_name('.'+dest.name+'.partial')
    shutil.copyfile(src,tmp)
    if sha(tmp)!=sha(src):raise IOError(str(dest))
    os.replace(tmp,dest)

class Journal:
    def __init__(self,drive,root=ROOT):
        self.root=root
        self.drive=drive
        self.store=drive/'journal'
        self.store.mkdir(parents=True,exist_ok=True)
        self.seen={}
        self.seq=0
        self.last=time.monotonic()
    def restore(self):
        for f in sorted(self.store.glob('[0-9]*-*.zip')):
            index,h=f.stem.split('-')
            if int(index)!=self.seq+1 or sha(f)!=h:raise IOError(f'Invalid Drive transaction {f}')
            with zipfile.ZipFile(f) as z:
                for name in z.namelist():
                    p=self.root/name
                    if not p.resolve().is_relative_to(self.root.resolve()) or p.suffix not in ('.md','.npz','.json','.gz','.npy','.done'):
                        raise ValueError(name)
                    p.parent.mkdir(parents=True,exist_ok=True)
                    with z.open(name) as a,p.open('wb') as b:shutil.copyfileobj(a,b)
                    self.seen[p]=p.stat().st_mtime_ns
            self.seq+=1
        print('Restored',self.seq,'Drive transactions',flush=True)
    def sync(self,active=False):
        root=self.root
        files=set()
        if active:
            # Only complete, atomically renamed solver states while a process is writing.
            for f in (root/'runs').rglob('run.json'):
                if not any(s.startswith('.') for s in f.relative_to(root).parts):
                    files.update(f.parent.glob('*.npy'))
                    files.update([f,f.parent/'state.json'])
        else:
            for d in ('runs','arms','extensions','progress'):
                files.update(p for p in (root/d).rglob('*') if p.is_file() and p.suffix in ('.npz','.json','.gz','.npy','.done') and not any(s.startswith('.') for s in p.relative_to(root).parts))
        for name in ('RESULTS.md','best_submission.npz','best_proof.json'):
            if (root/name).exists():files.add(root/name)
        diff={p:p.stat().st_mtime_ns for p in files if self.seen.get(p)!=p.stat().st_mtime_ns}
        if diff:
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                f=Path(tmp)/'delta.zip'
                with zipfile.ZipFile(f,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
                    for p in sorted(diff):z.write(p,p.relative_to(root).as_posix())
                dest=self.store/f'{self.seq+1:06d}-{sha(f)}.zip'
                publish(f,dest)
                self.seq+=1
                self.seen.update(diff)
                print('Committed Drive checkpoint',self.seq,len(diff),'files',flush=True)
        for name in ('RESULTS.md','best_submission.npz','best_proof.json'):
            p=root/name
            if p.exists() and (p in diff or not (self.drive/name).exists() or sha(p)!=sha(self.drive/name)):
                publish(p,self.drive/name)
        self.last=time.monotonic()
