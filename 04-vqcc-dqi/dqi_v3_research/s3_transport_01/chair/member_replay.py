# SPDX-License-Identifier: Apache-2.0
"""Re-run an already submitted experiment without modifying the member's receipt."""
from pathlib import Path
import runpy, os, sys, json, hashlib, psutil, contextlib
p=Path(__file__).resolve().parents[1]
def read(q):return json.loads(q.read_text(encoding="utf-8-sig"))
def sha(q):return hashlib.sha256(q.read_bytes()).hexdigest()
roster=read(p/'COUNCIL.json')
tag=sys.argv[1]
assert tag in roster and tag.isidentifier() and roster[tag]['status']=='delivered'
folder=(p/tag).resolve(strict=True)
assert folder.parent==p
program=folder/'check.py';archive=folder/'receipt.json'
assert sha(archive)==roster[tag]['receipt_sha256'] and sha(program)==roster[tag]['script_sha256']
dest=p/'tmp'/'replayed'/tag
dest.mkdir(exist_ok=True,parents=True)
new=dest/'receipt.json'
os.chdir(folder)
sys.path.insert(0,str(folder))
os.environ['TMP']=os.environ['TEMP']=str(dest)
sys.argv=[str(program)]
write=Path.write_text;original_open=Path.open
saved=[];hand=folder/'handoff.json'
def open_replay(self,*a,**kw):
    if self.name in saved and self.resolve().parent==folder:return original_open(dest/self.name,*a,**kw)
    return original_open(self,*a,**kw)
def save(self,text,*a,**kw):
    assert self.resolve() in (archive,hand) and self.name not in saved,self
    saved.append(self.name)
    return write(dest/self.name,text,*a,**kw)
def audit(event,args):
    if event=='open' and isinstance(args[0],(str,bytes)):
        mode,flags=args[1:3]
        if (mode and set(mode)&set('wax+')) or (flags and flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND)):
            path=Path(os.fsdecode(args[0])).resolve()
            assert path.parent==dest,path
    assert event not in ('os.system','os.remove','os.rename','os.rmdir','subprocess.Popen')
sys.addaudithook(audit)
Path.write_text=save;Path.open=open_replay
try:
    with open(dest/'stdout.txt','w',encoding='utf-8') as fp, contextlib.redirect_stdout(fp):
        runpy.run_path(str(program),run_name='__main__')
finally:Path.write_text=write;Path.open=original_open
assert 'receipt.json' in saved and sha(archive)==roster[tag]['receipt_sha256']
a,b=read(archive),read(new)
def compare(a,b,path=()):
    if path and path[-1] in ('elapsed_s','runtime_s','elapsed_seconds','peak_RSS_bytes','peak_rss_bytes','peak_rss','working_set_peak','runtime_seconds','wall_s'):
        assert isinstance(b,(float,int)) and b>=0
        if path[-1]=='peak_RSS_bytes':assert b<400000000
        return
    assert type(a)==type(b),path
    if isinstance(a,dict):
        assert a.keys()==b.keys(),path
        for k in a:compare(a[k],b[k],path+(k,))
    elif isinstance(a,list):
        assert len(a)==len(b),path
        for i in range(len(a)):compare(a[i],b[i],path+(i,))
    else:assert a==b,(path,a,b)
compare(a,b)
if 'handoff.json' in saved:compare(read(hand),read(dest/hand.name))
print('VERIFIED member replay',tag,sha(archive),psutil.Process().memory_info().peak_wset,flush=True)
