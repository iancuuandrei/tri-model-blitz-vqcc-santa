# SPDX-License-Identifier: Apache-2.0
"""Move class coding one stage later. Changes U[0:2] only at x below 64."""
import json,itertools,sys
from pathlib import Path
import numpy as np
from oracle import words,phase,config
from model import ref,main
from router import observable
def probe(name):
    sp=config(name)
    x=np.arange(1,64,dtype=np.int64)
    k,q,p,u,_,_=words(x,name)
    a=sp['angles'];m=sp['s'][0]
    t,l=ref(x)
    results=[]
    for perm in itertools.permutations([1,2,3]):
        code=[0,*perm]
        U=u^np.array(code)[k-7]
        y,r=main(q*2+1,m,U,mode=sp['mode'])
        if np.any((y<1<<25)|(y>=1<<26)):continue
        slack=l-abs((phase(y,k,a)-t).view(np.int64))
        results.append((int(slack.min()),code))
    results.sort(reverse=True)
    print(name,a['margin'],a['worst'],results,flush=True)
    assert a['worst']>63
    if results[0][0]<a['margin']:return
    sp['postfold']=True
    sp['code']=results[0][1]
    sp['angles']['codes']=sp['code']
    sp['tag']=name[:-1]+'u'
    sp['postfold_trials']=results
    Path('analysis/'+sp['tag']+'.json').write_text(json.dumps(sp,indent=2)+'\n')
if __name__=='__main__':
    for name in ['cr8n','dd8n','dd10n','cr10n','cr9n','dd9n']:
        try:probe(name)
        except Exception:
            import traceback; traceback.print_exc()
