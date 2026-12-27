# SPDX-License-Identifier: Apache-2.0
"""Recheck an exact dual against a new emitted schedule with the same observations."""
import json,sys,copy
import numpy as np
import certificate as cert
from build import ROOT,sha

def transfer(old,new):
    cert.SOURCE=ROOT/new/'invsqrt.kmx'
    cert.DEST=ROOT/new/'angle_certificate.json'
    d=json.loads((ROOT/old/'angle_certificate.json').read_text())
    d['circuit']=sha(cert.SOURCE)
    q=json.loads((ROOT/new/'vqk.json').read_text())
    assert q['status']=='PASS' and q['verified_shots']==cert.N and q['failed_shots']==0
    assert sha(ROOT/new/'invsqrt.kmb')==q['circuit_sha256']
    d['primal_minimum']=q['min_margin_units']
    meta=json.loads((ROOT/new/'build.json').read_text())
    sp=json.loads((ROOT/'analysis'/('plan'+meta['variant']+'.json')).read_text())
    d['worst_x']=sp['angles']['worst']
    d['unwrap'].update(cert.certify(d['unwrap']))
    assert d['unwrap']['unique_unwrap']
    records=[d['full']]+d['restricted']
    xx=sorted({x for rec in records for x,s,w in rec['terms']})
    index={x:i for i,x in enumerate(xx)}
    a,e,t,u,inds=cert.matrix(np.array(xx,dtype=np.int64))
    d.update(ops=inds,units=u)
    for rec in records:
        j=rec['column'];num=den=0
        for x,s,w in rec['terms']:
            i=index[x]
            v=int(e[i])
            if j is not None:v+=int(a[j,i])*(rec['fixed_units']-u[j])
            num+=w*(int(t[i])-s*v);den+=w
        rec.update(numerator=num,denominator=den,upper_floor=num//den)
    d['fixed_mask']=copy.deepcopy(d['full'])
    result=cert.verify(d)
    assert result['all_33_excluded']
    assert result['margin_floor']==q['min_margin_units']
    cert.DEST.write_text(json.dumps(d,indent=2)+'\n',newline='\n')

if __name__=='__main__':
    for job in sys.argv[1:]:
        transfer(*job.split('/'))
