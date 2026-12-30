# SPDX-License-Identifier: Apache-2.0
"""Local emulation of the notebook filesystem and dispatch, no network or GPU."""
from pathlib import Path
import tempfile,json,os,sys,types,hashlib
from campaign113 import mirror
src=Path.cwd()
p=json.loads(Path('FeMoCo_V9_SUB200M_Colab.ipynb').read_text('utf8'))
cells=[''.join(c['source']) for c in p['cells'] if c['cell_type']=='code']
for code in cells:compile(code,'<notebook>','exec')
with tempfile.TemporaryDirectory(dir=src) as tmp:
    # Drive mount, device selection and subprocess execution are stubs.
    root=Path(tmp).resolve()
    calls=[]
    def map_path(f):
        if str(f).endswith('MyDrive/vqcc_chem_colab_v9_sub200m'):return src
        if str(f)=='/content':return root
        return Path(f)
    code=cells[0].replace('from pathlib import Path','').replace('from google.colab import drive','').replace('import torch','')
    local=dict(Path=map_path,drive=types.SimpleNamespace(mount=lambda *a:None),
         torch=types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda:True,get_device_name=lambda:'stub'),
                                  __version__='stub',version=types.SimpleNamespace(cuda='stub')))
    exec(code,local)
    kit=local['root']
    for line in (kit/'SHA256SUMS.txt').read_text().splitlines():
        h,name=line.split('  ')
        assert local['sha'](kit/name)==h
    local['run']=lambda *args:calls.append(args)
    for n in 'ABC':
        local['PRESET']=n;calls.clear()
        for code in cells[1:-1]:exec(code,local)
        assert len(calls)==3 and calls[-1][4]==n,calls
    a=root/'a';a.mkdir();b=root/'b';b.mkdir()
    (a/'test.json').write_text('1234');(a/'file.partial.npz').write_bytes(b'123')
    mirror(a,b)
    assert (b/'test.json').read_text()=='1234' and not (b/'file.partial.npz').exists()
    (a/'test.json').write_text('4321');mirror(a,b)
    assert (b/'test.json').read_text()=='4321'
    print('PASS archive extraction, manifest, three dispatches, local mirror, partial-file exclusion')

