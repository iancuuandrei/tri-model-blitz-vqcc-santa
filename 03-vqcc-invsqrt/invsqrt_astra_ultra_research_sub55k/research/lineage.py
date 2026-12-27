# SPDX-License-Identifier: Apache-2.0
from common import *
import zipfile
st=BASE.parent
reads=[OFF]
for p,f in [('invsqrt_neon_grandfusion56_q36','METHOD.md'),('invsqrt_astra69_main_ho_cubic_q36','RESULTS.md')]:
    reads.extend([st/p/f,st/p/'source.zip'])
for g,p in [('council_invsqrt','ROUND3_'),('council_invsqrt_v2','ROUND2_CONSENSUS_')]:
    for c in ('NEON','ASTRA','FABLE'): reads.append(ARENA/g/(p+c+'.md'))
q=st/'invsqrt_fable52_reinvent_zerodiv'
reads.extend([q/'REINVENTION_DOSSIER.md',q/'RESULTS.json'])
evidence={}
for f in reads:
    d=evidence[f.relative_to(VQ.parent).as_posix()]=dict(sha256=sha(f),bytes=f.stat().st_size)
    if f.suffix=='.zip':
        with zipfile.ZipFile(f) as z:
            assert z.testzip() is None
            d['sources']={m:digest(z.read(m)) for m in z.namelist() if m.endswith(('.py','.cpp'))}
            d['validated_manifest']=all(digest(z.read(line.split('  ',1)[1]))==line.split('  ',1)[0] for line in z.read('MANIFEST.sha256').decode().splitlines())
            assert d['validated_manifest']
    elif f.suffix=='.json':
        o=json.loads(f.read_text('utf-8-sig'));d['sections']=list(o);print(o['verdict'])
    else:d['lines']=len(f.read_text('utf-8-sig').splitlines())
write('lineage',dict(inputs=evidence,identical_sources=sorted(k for k,v in list(evidence.values())[2]['sources'].items() if v==list(evidence.values())[4]['sources'].get(k))))
