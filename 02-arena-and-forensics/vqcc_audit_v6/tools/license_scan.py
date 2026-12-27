# SPDX-License-Identifier: Apache-2.0
"""License / NOTICE / SPDX / data-file inventory of champion source archives (read-only).

For each archive (zip or tar.gz) or folder: is an Apache-2.0 LICENSE text present, is a NOTICE
present, which code files carry an SPDX or Apache header, and which non-code data files
(saved parameters, tables, plans) ship in the archive. Data files are only listed here; whether a
generator exists for each is judged by hand in ELIGIBILITY_AUDIT.md.

usage: python license_scan.py OUT_JSON NAME=PATH [NAME=PATH ...]
"""
import hashlib, io, json, sys, tarfile, zipfile
from pathlib import Path

CODE = {'.py', '.cc', '.cpp', '.h', '.hpp', '.sh', '.ps1', '.rs', '.c'}
DATA = {'.json', '.npz', '.npy', '.plan', '.txt', '.dat', '.csv', '.prefix', '.tgz', '.gz', '.zip', '.kmb', '.kmx', '.so', '.exe', '.dll'}


def members(path):
    p = Path(path)
    if p.is_dir():
        for f in sorted(p.rglob('*')):
            if f.is_file() and '__pycache__' not in f.parts:
                yield f.relative_to(p).as_posix(), f.read_bytes()
    elif p.suffix == '.zip':
        z = zipfile.ZipFile(p)
        for n in z.namelist():
            if not n.endswith('/'):
                yield n, z.read(n)
    else:
        with tarfile.open(p) as t:
            for m in t.getmembers():
                if m.isfile():
                    yield m.name, t.extractfile(m).read()


def scan(name, path, top_only=False):
    lic = []
    notice = []
    code_ok, code_missing, data = [], [], []
    for n, b in members(path):
        if top_only and '/' in n:
            continue
        base = n.rsplit('/', 1)[-1]
        suf = Path(base).suffix.lower()
        head = b[:4000].decode('utf-8', 'replace')
        if base.upper().startswith('LICENSE') or base.upper().endswith('LICENSE') or base.upper().endswith('LICENSE.TXT'):
            lic.append(dict(file=n, apache2=('Apache License' in b.decode('utf-8', 'replace') and 'Version 2.0' in b.decode('utf-8', 'replace'))))
        if 'NOTICE' in base.upper():
            notice.append(n)
        if suf in CODE:
            if 'SPDX-License-Identifier: Apache-2.0' in head or 'Apache License' in head or 'Apache-2.0' in head:
                code_ok.append(n)
            else:
                code_missing.append(n)
        elif suf in DATA:
            data.append(dict(file=n, bytes=len(b), sha256=hashlib.sha256(b).hexdigest()))
    return dict(name=name, path=str(path), license_files=lic, notice_files=notice,
                apache_license_text_present=any(x['apache2'] for x in lic),
                code_files=len(code_ok) + len(code_missing), code_with_license_header=len(code_ok),
                code_without_license_header=code_missing, data_files=data)


def main():
    out = sys.argv[1]
    res = {}
    for arg in sys.argv[2:]:
        name, path = arg.split('=', 1)
        top = name.endswith('@top')
        res[name] = scan(name, path, top_only=top)
        r = res[name]
        print(f"{name}: LICENSE(apache2)={r['apache_license_text_present']} NOTICE={len(r['notice_files'])} "
              f"code={r['code_files']} no-header={len(r['code_without_license_header'])} data={len(r['data_files'])}")
    json.dump(res, open(out, 'w'), indent=2)


if __name__ == '__main__':
    main()
