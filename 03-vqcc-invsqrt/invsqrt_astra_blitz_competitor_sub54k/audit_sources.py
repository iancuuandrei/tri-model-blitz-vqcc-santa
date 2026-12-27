# SPDX-License-Identifier: Apache-2.0
"""Read only public metadata. No compiler inputs."""
import urllib.request as url, json,io,zipfile,sys,pathlib,ast
base='https://www.kaggle.com/api/v1/datasets/download/manwithacat/vqcc-apache-public-picks/'
def card(name):
    assert name.endswith('.json')
    with url.urlopen(base+url.quote(name,safe=''),timeout=18) as fd:
        val=fd.read(5000000)
        if val[:2]==b'PK':
            z=zipfile.ZipFile(io.BytesIO(val))
            assert len(z.namelist())==1 and z.namelist()[0].endswith('.json')
            val=z.read(z.namelist()[0])
        return json.loads(val)

p=pathlib.Path('D:/tri-model-blitz/00-alphaevolve-arena/research/kaggle_public_sota')
def notebook(pattern):
    d=json.loads(next(p.glob(pattern)).read_text(encoding='utf8'))
    return json.loads(d['source']) if 'source' in d else d

d=notebook('vqcc_33-937*json')
proof=ast.literal_eval(d['cells'][3]['source'].splitlines()[1][6:])
print(proof)
fr=notebook('vqcc_*friends*json')
for c in fr['cells']:
    for line in ''.join(c['source']).splitlines():
        if line.startswith("PINNED_SHA256 = "):
            assert proof['sha256'] in line
            print('matched Friends inverse',line[:170])
try:
    rec=card('structure/cards/064a11bfb481.json')
    print(list(rec))
    pathlib.Path('analysis/v30_struct.json').write_text(json.dumps(rec,indent=2))
except Exception as e:
    print('query failed',e)
pathlib.Path('analysis/public.json').write_text(json.dumps(proof,indent=2))


