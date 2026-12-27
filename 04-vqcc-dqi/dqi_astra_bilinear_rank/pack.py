"""Build and read back a local, source-only evidence archive plus KMX and KMB."""
from pathlib import Path
import hashlib
import zipfile
import os
import report
import proof_checks


def main():
    os.chdir(Path(__file__).resolve().parent)
    proof_checks.run()
    report.run()
    files=sorted(p for p in Path('.').glob('*') if p.suffix in ('.md','.py','.sh','.cpp'))
    for folder in ('seeds','results','primitives'):
        files+=sorted(p for p in Path(folder).glob('*') if p.is_file())
    for path in files:
        assert not path.is_symlink() and path.resolve().is_relative_to(Path.cwd())
        if path.suffix=='.py':
            compile(path.read_text(encoding='utf-8'),str(path),'exec')
    checksums={p.as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    sums=Path('SHA256SUMS')
    sums.write_bytes(''.join(f'{v}  {k}\n' for k,v in checksums.items()).encode())
    target=Path('dqi_bilinear_evidence.zip')
    with zipfile.ZipFile(target,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=7) as z:
        for path in files+[sums]:
            z.write(path,path.as_posix())
    with zipfile.ZipFile(target) as z:
        assert z.testzip() is None
        assert z.read(sums.name)==sums.read_bytes()
        assert len(z.namelist())==len(files)+1
        for key,digest in checksums.items():
            assert hashlib.sha256(z.read(key)).hexdigest()==digest
    print(target.name,len(files)+1,'entries',target.stat().st_size,'bytes',report.digest(target))


if __name__=='__main__':
    main()
