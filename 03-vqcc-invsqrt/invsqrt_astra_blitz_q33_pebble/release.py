# SPDX-License-Identifier: Apache-2.0
"""Rebuild selected plans or re-solve the complete bounded optimization."""
from pathlib import Path
import json,argparse,hashlib
from compile import compile_one
from encode import save
from liveness import audit
from core import ROOT

def generate(q,optimize=False,stream=False):
    first='early' if stream else 'final'
    if stream:
        from early_phase import Stream
        cfg=json.loads((ROOT/'analysis/stream_layouts.json').read_text())[str(q)]
        st=Stream(json.loads((ROOT/'analysis/oriented135.json').read_text()),cfg['ops'])
        b=cfg['bm'][1]
        cfg['bm']=[q-11,b,b]
        cfg['stream']=dict(cut=st.cut,first=st.first)
    else:
        if optimize:
            from optimizer import plan
            cfg=plan(q)
        else:
            cfg=json.loads((ROOT/f'analysis/plan{q}.json').read_text())['plan']
        st=None
    name=first+str(q)
    folder=ROOT/name
    compile_one(q,name,cfg,st)
    save(folder)
    audit(folder)
    if (ROOT/'expected.json').exists():
        rec=json.loads((ROOT/'expected.json').read_text())[name]
        for file in ('parent.kmx','invsqrt.kmx','invsqrt.kmb'):
            assert hashlib.sha256((folder/file).read_bytes()).hexdigest()==rec[file],file
        print('matched',name,flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--solve',action='store_true')
    a.add_argument('--stream',action='store_true')
    a.add_argument('widths',type=int,nargs='*',default=[35])
    opts=a.parse_args()
    for q in opts.widths:
        if not (32<=q<=35 and (q>32 or not opts.stream)):a.error('invalid width')
        generate(q,opts.solve,opts.stream)
