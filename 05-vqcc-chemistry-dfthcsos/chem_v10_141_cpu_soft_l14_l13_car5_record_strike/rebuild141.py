# SPDX-License-Identifier: Apache-2.0
from core141 import *
src=gd.DIR_134/'src'
sys.path.insert(0,str(src))
os.environ['ASTRA_NATIVE']=str(a98)
import schedule
q=load(cases['134'])[0]
rows=json.loads((src/'schedules.json').read_text())
d=root/'rebuild'
d.mkdir(exist_ok=True)
rec=[]
for row in rows:
    ti=time.time()
    k=row['k']
    fn=f'angle_k_{k}.kmb'
    if (d/fn).exists() and gd.sha256_file(d/fn)==row['sha256']:
        meta=json.loads((d/f'{k}.json').read_text())
    else:
        raw,meta=schedule.compile_loader(q,row)
        assert gd.sha256_bytes(raw)==row['sha256']==gd.sha256_file(gd.DIR_134/'release'/fn)
        (d/fn).write_bytes(raw)
        meta.update(peak=gd.peak_rss_bytes(),elapsed=time.time()-ti)
        gd.safe_dump_json(d/f'{k}.json',meta)
    rec.append(meta)
    print(k,meta,flush=True)
gd.safe_dump_json('rebuild.json',rec)
