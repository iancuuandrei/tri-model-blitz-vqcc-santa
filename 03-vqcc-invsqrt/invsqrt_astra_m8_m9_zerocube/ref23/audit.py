# SPDX-License-Identifier: Apache-2.0
"""Independent all-input integer model, carry identities, wire usage and rotation audit."""
from build import data,sha,ROOT,lift
from model import ref,N
import numpy as np
from pathlib import Path
import math,sys,json
from collections import Counter

def check_lift(spec):
    m=spec['s'][0];L=spec['L']
    bottom,top,largest=spec['dom']
    count=0;bad=0;mx=-1;mn=1<<30
    rows={}
    for start in range(bottom,top+1,65536*2):
        p=np.arange(start,min(top+1,start+2*65536),2,dtype=np.int64)
        u=lift.evaluate(p>>1,spec);hi=1<<(26-m)
        ok=(u>=-hi)&(u<hi)
        p=p[ok];u=u[ok];count+=len(p)
        if not len(p):continue
        h=u-p;mx=max(mx,int(h.max()));mn=min(mn,int(h.min()))
        assert np.all((u&1)==((p>>L)&1))
        for pair in spec['pred']:
            for pred in pair:
                A,B,s,post=[pred[k] for k in ('A','B','s','post')]
                X=(u if post else p)>>B
                z=np.full(len(X),pred['bias'],np.int64)
                for k,v in pred['terms'].items():
                    z+=v*(np.bitwise_count((X&int(k)).astype(np.uint32))&1).astype(np.int64)
                # Equivalent bidirectional condition: the window difference
                # is an unsigned (s+1)-bit number in both coordinates.
                t=(u>>(A-s))-((p>>A)<<s)-z
                assert np.all((t>=0)&(t<(2<<s)))
                key=f"{A}-{B}-"+('post' if post else 'pre')
                d=rows.setdefault(key,dict(minimum=1<<30,maximum=-1,exclusive_limit=2<<s,terms=len(pred['terms'])))
                d['minimum']=min(d['minimum'],int(t.min()));d['maximum']=max(d['maximum'],int(t.max()))
        B=spec['pred'][-1][0]['B']
        tag=(u>>B)-(p>>B)
        assert np.all((tag==0)|(tag==1))
    assert mn>=0 and mx==largest
    return dict(count=count,minimum=mn,maximum=mx,projection=rows)

def audit(folder):
    folder=ROOT/folder
    meta=json.loads((folder/'build.json').read_text())
    spec=lift.config(meta['variant'])
    m=spec['s'][0];angles=spec['angles']
    assert sha(folder/'invsqrt.kmx')==meta['kmx_sha256']
    assert sha(folder/'invsqrt.kmb')==meta['kmb_sha256']
    proof=check_lift(spec)
    result={'hash':meta['kmb_sha256'],'N':N,'m':m,'carry':proof}
    print(folder,'predictors',proof,flush=True)
    margin=2**63;ratio=0.;worst=0;tables={}
    measured={}
    def classify(name,key,target):
        rows=tables.setdefault(name,np.zeros(256,np.uint8))
        np.bitwise_or.at(rows,key,(1<<target).astype(np.uint8))
    def extrema(key,val):
        a,b=measured.get(key,(1<<62,-(1<<62)))
        measured[key]=(min(a,int(val.min())),max(b,int(val.max())))
    for start in range(1,N+1,131072):
        x=np.arange(start,min(start+131072,N+1),dtype=np.int64)
        k,q,p,u,y,r,v,phase=data(x,spec)
        d=2*q+1
        assert np.all((u>=-(1<<(26-m)))&(u<(1<<(26-m))))
        assert np.all((y>=1<<25)&(y<1<<26))
        assert np.all((2*p>=spec['dom'][0])&(2*p<=spec['dom'][1]))
        extrema('P',p);extrema('U',u);extrema('Y',y)
        extrema('correction',u-2*p);extrema('carry',(u>>spec['L'])-((2*p)>>spec['L']))
        R=u+(1<<27);olds=np.zeros(len(u),np.int64)
        for t in range(25-m,17-m,-1):
            s=(R<0).astype(np.int64)
            if t>=24-m:assert not np.any(s)
            for W in [22,23,24,25]:
                if t+m+3<W or t>=24-m:continue
                a=((q&((1<<m)-1))<<1)|(R>>(W-1)&1)
                classify(f'field{W}_t{t}_delta',a,s^olds)
                classify(f'field{W}_t{t}_sign',a,s)
                if t+m+3==W:
                    rp=R-(1-2*s)*(d<<t)
                    a=(a&~1)|(rp>>(W-1)&1)
                    classify(f'field{W}_exit',a,s)
            R-= (1-2*s)*(d<<t)
            olds=s
        target,tol=ref(x)
        diff=(phase-target).view(np.int64)
        slack=tol-np.abs(diff)
        if int(slack.min())<margin:margin=int(slack.min());worst=int(x[slack.argmin()])
        ratio=max(ratio,float(np.max(abs(diff)/tol)))
    assert margin>0 and margin==angles['margin']
    counters={name:dict(keys=int(np.count_nonzero(arr)),conflicts=int(np.count_nonzero(arr==3))) for name,arr in sorted(tables.items())}
    widths={}
    for W in [22,23,24,25]:
        bad=sum(a['conflicts'] for n,a in counters.items() if n.startswith(f'field{W}_') and not n.endswith('sign'))
        widths[W]=dict(implicit=27-W,conflicts=bad,arithmetic_work_wires=29-W-3)
    assert widths[24]['conflicts']==0
    receipt=json.loads((folder/'vqk.json').read_text())
    assert receipt['circuit_sha256']==meta['kmb_sha256'] and receipt['verified_shots']==N and receipt['failed_shots']==0
    assert receipt['min_margin_units']==margin and abs(receipt['worst_error_over_tolerance']-ratio)<1e-12
    raw=(folder/'invsqrt.kmx').read_text().splitlines()[23:]
    price=sum((.5 if ' if ' in o else 1.) for o in raw if o.split()[0] in ('CCX','CSWAP','CCZ'))
    result.update(extrema=measured,widths=widths,care_sets=counters,margin=margin,worst_margin_x=worst,
        worst_ratio=ratio,phase_errors=0,expected_toffoli=price,charged_synthesis=angles['charge'],
        score_gap=receipt['score']-58597.44,score=receipt['score'],ops=Counter(o.split()[0] for o in raw))
    assert abs(price-receipt['toffoli_count'])<0.1
    print('full',measured,widths,margin,price,flush=True)
    (folder/'domain.json').write_text(json.dumps(result,indent=2)+'\n',newline='\n')
if __name__=='__main__':
    for job in sys.argv[1:]:audit(job)
