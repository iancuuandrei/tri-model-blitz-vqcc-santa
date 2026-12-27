# SPDX-License-Identifier: Apache-2.0
"""Fast independent C++ replay with the exact reference saved by model.py."""
from sieve import *
from decode import config,coefficients
from build import sha
from collections import Counter
import ctypes
check=ctypes.CDLL(str(ROOT/'fastproof.dll'))
def audit(folder):
    folder=ROOT/folder
    meta=config(folder/'build.json')
    spec=config(ROOT/'analysis'/('plan'+meta['variant']+'.json'))
    m=spec['s'][0];L=spec['L'];b=27-m
    f=spec['angles'];ch=Chart(*spec['s']);ch.code(spec['code'])
    H,terms,bias=coefficients(spec);H=H.astype(np.int32)
    assert np.all((H&1)==np.arange(len(H))%2)
    ch.prepare(H,L,mode=spec['mode'])
    table=np.zeros((4,6,3,256),np.uint8)
    out=np.empty(10,np.int32);metrics=np.empty(3,i64);ratio=np.empty(1,float)
    check.bounds(*map(ptr,[ch.d,ch.p,ch.u,ch.y,ch.r]),m,L,*map(ptr,[out,table,ch.mask,ch.err,ch.tol]),ptr(dd:=np.array(f['delta'],dtype=i64)),ctypes.c_longlong(f['bias']),ptr(metrics),ptr(ratio))
    vv=config(folder/'vqk.json')
    assert metrics[0]==f['margin']==vv['min_margin_units'] and metrics[2]==0 and not ch.bady
    assert abs(ratio[0]-vv['worst_error_over_tolerance'])<1e-12
    assert sha(folder/'invsqrt.kmx')==meta['kmx_sha256'] and sha(folder/'invsqrt.kmb')==meta['kmb_sha256']==vv['circuit_sha256']
    measured={s:[int(out[2*i]),int(out[2*i+1])] for i,s in enumerate(['P','U','Y','correction','carry'])}
    mn,mx,largest=spec['dom']
    assert 2*int(out[0])>=mn and 2*int(out[1])<=mx and measured['U'][0]>=-(1<<(b-1)) and measured['U'][1]<(1<<(b-1))
    assert largest<(1<<spec['pred'][-1][0]['B']) and H.min()>=0
    lift={}
    for pair in spec['pred']:
        for row in pair:
            A,B,s,post=[row[k] for k in ('A','B','s','post')]
            ix=np.arange(-(1<<(b-B-1)),1<<(b-B-1),dtype=np.int32)
            D=np.full(len(ix),row['bias'],dtype=np.int32)
            for k,v in row['terms'].items():D+=v*(np.bitwise_count((ix&int(k)).astype(np.uint32))&1).astype(np.int32)
            r=np.empty(3,np.int32)
            check.liftproof(L,mn,mx,b,ptr(H[len(H)//2:]),ptr(D[len(D)//2:]),A,B,s,post,ptr(r))
            n,l,h=map(int,r)
            assert l>=0 and h<(2<<s)
            key=f"{A}-{B}-"+('post' if post else 'pre')
            lift[key]=dict(minimum=l,maximum=h,exclusive_limit=2<<s,terms=len(row['terms']))
    counters={}
    widths={}
    for W in range(22,26):
        for j in range(6):
            for i,typ in enumerate(['delta','sign','exit']):
                r=table[W-22,j,i]
                if not r.any():continue
                key=f'field{W}_t{23-j-m}_{typ}' if i<2 else f'field{W}_exit'
                counters[key]=dict(keys=int(np.count_nonzero(r)),conflicts=int(np.count_nonzero(r==3)))
        bad=sum(a['conflicts'] for n1,a in counters.items() if n1.startswith(f'field{W}_') and not n1.endswith('sign'))
        widths[W]=dict(implicit=27-W,conflicts=bad,arithmetic_work_wires=26-W)
    assert widths[24]['conflicts']==0
    raw=(folder/'invsqrt.kmx').read_text().splitlines()[23:]
    price=sum((.5 if ' if ' in o else 1.) for o in raw if o.split()[0] in ('CCX','CSWAP','CCZ'))
    result=dict(hash=meta['kmb_sha256'],N=N,m=m,carry=dict(count=n,minimum=0,maximum=largest,projection=lift),extrema=measured,widths=widths,care_sets=counters,margin=int(metrics[0]),worst_margin_x=int(metrics[1]),worst_ratio=float(ratio[0]),phase_errors=0,expected_toffoli=price,charged_synthesis=f['charge'],score_gap=vv['score']-58597.44,score=vv['score'],ops=Counter(o.split()[0] for o in raw))
    print(folder,measured,widths,price,flush=True)
    (folder/'domain.json').write_text(json.dumps(result,indent=2)+'\n',newline='\n')
if __name__=='__main__':
    for job in sys.argv[1:]:audit(job)
