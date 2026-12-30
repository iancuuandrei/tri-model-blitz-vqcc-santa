# SPDX-License-Identifier: Apache-2.0
"""Relabel the support at the public input, never at the expense of coherent shifts.
Only the supplied, reversed 70 moments feed the R23/24 word transformer.
"""
from pathlib import Path
import sys,hashlib,json
import numpy as np
from collections import Counter
ROOT25=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT25.parent/'free_width_arch_24'/'chair'))
import port as P
from orientation import invert_support,finish,gap,groups,eq,j,tw
def binary(quick):
    return ROOT25/'tmp'/('boundary-small.bin' if quick else 'boundary.bin')
def read25(k):return json.loads((ROOT25/'receipts'/(k+'.json')).read_text('utf-8-sig'))['VERIFIED']
def checksum(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    q='--fast' in sys.argv
    rows,pp=j.dw.data()
    status={};begin=0;total=0
    with binary(q).open('wb') as output:
        for name,items in P.raw_sources(q):
            acc=Counter();sig={z:hashlib.sha256() for z in ('original','reverse','DP','DK','restored','FG')}
            ids=np.arange(len(items))
            if q and name=='weighted':
                items=j.data6()[j.COHORTS[name]][::79]
                ids=np.arange(0,102400,79)
            for i in range(0,len(items),4096):
                raw=items[i:i+4096,:70].T.astype(np.int32)
                d,p,k,h,fg,restored=P.one(raw[::-1])
                eq(raw,restored[::-1])
                eq(P.restore_moments(d,p)[::-1],raw)
                direct=0
                if name in ('historical','directed','weighted'):
                    idx=begin+ids[i:i+4096]
                    orig=rows[idx,:36].T.astype(np.int32)
                    alt=invert_support(orig)
                    scale=tw.M(d[35],tw.inv[alt[35]])
                    eq(d,tw.M(alt,scale))
                    direct=len(idx)
                dist,n=gap(d)
                acc.update(rows=len(dist),compared=direct,doubles=int((dist==2).sum()),events=int(n.sum()),long=int((dist>2).sum()),
                    incident=int(sum(35-h)),stops=int((h>=2).sum()))
                dp=np.vstack((d,p));dk=np.vstack((d,k))
                for key,a in zip(sig,(raw,raw[::-1],dp,dk,restored[::-1],fg),strict=True):sig[key].update(j.canonical_bytes(a))
                assert np.all((d>=0)&(d<4096)) and np.all((p>=0)&(p<4096)) and np.all((k>=0)&(k<4096))
                np.vstack((dp,k)).T.astype('<u2').tofile(output)
                if name=='weighted':print('VERIFIED weighted',i+len(h),flush=True)
            if name in ('historical','directed','weighted'):begin+=len(items)
            hsh={k:x.hexdigest() for k,x in sig.items()}
            assert hsh['original']==hsh['restored']
            if not q:assert hsh['original']==P.read(P.ROOT24/'receipts'/'port.json')['VERIFIED']['cohorts'][name]['hashes']['raw']
            status[name]=dict(**acc,offset=total,hashes=hsh,failed_values=0,failed_roundtrip=0)
            total+=acc['rows']
            print('VERIFIED',name,dict(acc),flush=True)
    assert binary(q).stat().st_size==total*212
    if not q:assert total==103732 and begin==103078
    finish('inverted',dict(cohorts=status,rows=total,file_digest=checksum(binary(q)),port=P.digest(P.ROOT24/'chair'/'port.py')),
        scope='Reversed moments through D*,P* to reference K and back at word level. The public input transpose is only a wire permutation.')
if __name__=='__main__':main()
