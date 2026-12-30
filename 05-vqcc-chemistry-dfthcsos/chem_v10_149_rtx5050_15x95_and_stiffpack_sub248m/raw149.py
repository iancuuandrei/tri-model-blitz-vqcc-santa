# SPDX-License-Identifier: Apache-2.0
import os,sys
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['SEARCH144']='1'
from receipt92 import *
checkenv()
for f,h in json.loads((HERE/'official_pins.json').read_text()).items(): assert digest(Path(ref.__file__).parents[1]/f)==h
inputs=ref.load_reference(ref.check_fcidump()),ref.load_fixed_shifts()
for target in sys.argv[1:]:
    name,path=target.split('=',1)
    p=Path(path).resolve()
    assert p.is_relative_to(HERE)
    rec=table(p,inputs)
    rec.update(name=name,metrics=rec['official'],chemistry_pass=rec['passes'],raw_FCIDUMP=str(ref.PACKAGED_FCIDUMP),reference_reparsed=True,peak_rss=peak_rss(),status="VERIFIED")
    dest=HERE/'receipts'/(name+'.raw.json')
    if dest.exists():assert json.loads(dest.read_text())['sha256']==rec['sha256']
    savejson(dest,rec)
    print(name,rec['passes'],rec['official'],peak_rss(),flush=True)
