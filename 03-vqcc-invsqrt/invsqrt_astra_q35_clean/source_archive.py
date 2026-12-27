#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Make a source-only portable copy of the locally pinned generator inputs."""
from generator import ROOT,ARCHIVE,ARCHIVE_SHA,sha,check
import tarfile, gzip, os, io, json
from pathlib import PurePosixPath
def main():
    check(sha(ARCHIVE)==ARCHIVE_SHA,'wrong source lineage')
    dst=ROOT/'research/source_only.tar.gz'
    log=dict(source_sha256=ARCHIVE_SHA,excluded={},members=0)
    with tarfile.open(ARCHIVE,'r:gz') as raw,dst.open('wb') as f,gzip.GzipFile(filename='',fileobj=f,mode='wb',mtime=0) as g,tarfile.open(fileobj=g,mode='w|') as new:
        for member in raw:
            p=PurePosixPath(member.name)
            check(p.parts[0]=='isr_source' and '..' not in p.parts and member.isfile(),member.name)
            data=raw.extractfile(member).read()
            if 'host_provided' in p.parts:
                import hashlib
                log['excluded'][member.name]=hashlib.sha256(data).hexdigest()
                continue
            check(p.suffix not in {'.kmb','.kmx','.dll','.so','.pyc','.pyd','.exe','.a','.o','.zip'} and
                  b'\0' not in data,'unexpected binary '+member.name)
            entry=tarfile.TarInfo(member.name)
            entry.mode=member.mode
            entry.size=len(data)
            new.addfile(entry,io.BytesIO(data))
            log['members']+=1
    log['source_only_sha256']=sha(dst)
    (ROOT/'research/source_only.json').write_text(json.dumps(log,indent=2)+'\n')
    print(json.dumps(log,indent=2))
if __name__=='__main__':main()
