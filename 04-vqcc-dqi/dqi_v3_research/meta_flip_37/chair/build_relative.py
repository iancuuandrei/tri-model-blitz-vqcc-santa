# SPDX-License-Identifier: Apache-2.0
"""R37. Patch the pinned source only in this isolated build tree."""
from pathlib import Path
import subprocess as sp,psutil,os,sys,hashlib,time,json
root=Path(__file__).resolve().parents[1]
def main():
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    for k in ('TEMP','TMP','TMPDIR'):os.environ[k]=str(root/'tmp')
    tag=sys.argv[1]
    assert tag.isidentifier()
    mod=__import__(tag)
    orig=(root/'src/meta_flip_forge.cpp').read_bytes()
    assert hashlib.sha256(orig).hexdigest()=='0b984abceb43d44f0ab071d097711689995ba07317bb236d0d4e0becac037856'
    cpp=root/(tag+'.cpp')
    exe=root/(tag+'.exe')
    assert not exe.exists()
    s=mod.edit(orig.decode().replace('\r\n','\n'))
    cpp.write_text(s,encoding='utf-8',newline='\n')
    flags=['g++','-std=c++20','-march=native','-O2','--param=ggc-min-expand=8','--param=ggc-min-heapsize=8192','-Wall','-Wextra','-pthread','-Wl,--no-insert-timestamp','-o',str(exe),str(cpp),str(root/'tmp/bounded.o'),str(root/'tmp/geometry.o'),'-lpsapi']
    t=time.monotonic();peak=0
    with sp.Popen(flags,cwd=root) as p:
        q=psutil.Process(p.pid)
        while p.poll() is None:
            try:
                for ch in q.children(recursive=True):
                    peak=max(peak,ch.memory_info().peak_wset)
                    if peak>390_000_000:ch.kill();raise MemoryError(peak)
            except psutil.NoSuchProcess:pass
            time.sleep(.2)
        assert not p.returncode
    print(tag,'built',round(time.monotonic()-t,1),'peak RSS',peak,flush=True)
    s=sp.run([str(exe),'--self-test'],check=True,capture_output=True,text=True,cwd=root)
    print(s.stdout,flush=True)
    assert 'ALL REGRESSION' in s.stdout and 'AVX512=1' in s.stdout
    doc={'binary':exe.name,'sha256':hashlib.sha256(exe.read_bytes()).hexdigest(),'cpp_sha256':hashlib.sha256(cpp.read_bytes()).hexdigest(),'compiler':flags,'sampled_peak_rss_bytes':peak,'self_test':s.stdout}
    (root/'results'/(tag+'_build.json')).write_text(json.dumps(doc,indent=2)+'\n')
if __name__=='__main__':main()
