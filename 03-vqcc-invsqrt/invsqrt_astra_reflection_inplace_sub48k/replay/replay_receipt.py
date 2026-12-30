# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import hashlib,json
def sha(f):
    with open(f,'rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def main():
    source={}
    for line in Path('SHA256SUMS').read_text().splitlines():
        h,f=line.split('  ')
        assert not f.endswith(('.kmb','.kmx','.raw','.npz','.exe'))
        assert sha(f)==h
        source[f]=h
    got={}
    for stem in ('invsqrt','q36','q35','front46','front48','lowtof'):
        got[stem]={ext:sha(f'{stem}.{ext}') for ext in ('kmx','kmb')}
    assert sha('selected.raw')==sha('map36.raw')==sha('n9_6_26_1_25_18_-1_0_0_0.raw')
    data=dict(input_manifest=sha('SHA256SUMS'),source_files=source,binaries=got,controls=sha('selected.raw'),lowtof_controls=sha('lowtof.raw'))
    Path('replay.json').write_text(json.dumps(data,indent=2))
    print('Rendered',len(got),'binaries from',len(source),'inputs.')
if __name__=='__main__':main()
