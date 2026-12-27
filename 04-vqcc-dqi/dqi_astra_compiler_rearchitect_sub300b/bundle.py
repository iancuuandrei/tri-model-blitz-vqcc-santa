# SPDX-License-Identifier: Apache-2.0
"""Package diagnostics only. No emitted program or vendored KMB."""
from pathlib import Path
import re,zipfile,json,hashlib
from prepare import digest
def run():
    root=Path(__file__).resolve().parent
    core=json.loads((root/'RESULTS.json').read_text())
    for k,h in core['patch'].items():assert digest(root/k)==h
    log=(root/'replay.log').read_text()
    assert 'All probes passed.'in log and max(map(int,re.findall(r'PROCESS_PEAK (\d+)',log)))<225000000
    report=(root/'COMPILER_ARCHITECTURE_DOSSIER.md').read_text()
    for path in re.findall(r'\]\(([^)]+)\)',report):
        assert (root/path).is_file()
    paths=[p for p in root.iterdir() if p.is_file()and
       (p.suffix in ('.md','.py','.ps1','.h','.cpp','.json','.html','.diff') or p.name in ('NOTICE','LICENSE','replay.log','gauge.txt','stages.txt') or
        p.suffix=='.csv'and p.name not in ('scopes.csv','uncertain.csv'))]
    paths.extend(p for p in (root/'source/notices').rglob('*')if p.is_file()and p.suffix not in ('.kmb','.kmx'))
    manifest=''.join(digest(p)+'  '+p.relative_to(root).as_posix()+'\n' for p in sorted(paths))
    (root/'SHA256SUMS.txt').write_bytes(manifest.encode())
    paths.append(root/'SHA256SUMS.txt')
    out=root/'diagnostic_bundle.zip'
    with zipfile.ZipFile(out,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=2)as z:
        for p in sorted(paths):
            assert p.suffix not in ('.kmb','.kmx','.exe')
            z.write(p,p.relative_to(root).as_posix())
    with zipfile.ZipFile(out)as z:
        assert z.testzip() is None
        for line in z.read('SHA256SUMS.txt').decode().splitlines():
            h,n=line.split('  ',1)
            with z.open(n) as f:assert hashlib.file_digest(f,'sha256').hexdigest()==h
        print(len(z.namelist()),'files',out.stat().st_size,'bytes',digest(out))
if __name__=='__main__':run()
