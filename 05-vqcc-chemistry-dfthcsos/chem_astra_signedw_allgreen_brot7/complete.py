# SPDX-License-Identifier: Apache-2.0
"""Finish the chosen signed fit, fixing the one-body assignment and exact SOS gap."""
from retune import tune,finish
from prepare import prepare
from pathlib import Path
import json,shutil,sys
def main(tag,tilts):
    recs=[]
    for tilt in tilts:
        label=f'{tag}-p{round(tilt*1000):03d}'
        one=finish(tag,label,[tilt])
        tune(label,label+'r')
        t=json.loads(Path(label+'r.json').read_text())
        for suffix,record in [('',one),('r',t)]:
            v={k:record[k] for k in ('error_1','error_2','E_gap','lambda_eff','norm','negative_percent','W_min','W_max')}
            v['label']=label+suffix
            v['price']=tilt
            v['slack']=max(0.,v['error_1']-.01999)+.05*max(0.,v['lambda_eff']-46.9)
            recs.append(v)
        Path(tag+'-attempts.json').write_text(json.dumps(recs,indent=2))
    best=min(recs,key=lambda r:(r['slack'],r['error_2'],r['lambda_eff']))
    print('chosen',best,flush=True)
    shutil.copyfile(best['label']+'.npz',tag+'-measured.npz')
    Path(tag+'-selection.json').write_text(json.dumps(best,indent=2))
    prepare(tag+'-measured',tag+'-table')
if __name__=='__main__':main(sys.argv[1],[float(q) for q in sys.argv[2:]])
