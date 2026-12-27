# SPDX-License-Identifier: Apache-2.0
"""Read only local baseline netlists for diagnosis. No binary input to generator."""
import ctypes as C,os,sys,json,hashlib,csv,subprocess
from pathlib import Path
from collections import defaultdict
import numpy as np
W=Path(__file__).resolve().parent
os.chdir(W)
repos=W.parents[2]/'00-alphaevolve-arena/research/sota_repos'
sys.path.insert(0,str(W/'vendor'))
import qhdl_kmb as K
def audit(tag,path,expected,stages=None):
    with path.open('rb') as f:h=hashlib.file_digest(f,'sha256').hexdigest()
    assert h==expected,(h,expected)
    k=K.read(str(path))
    assert k.num_qubits==889
    reg={q for name,items in k.registers for quantum,q,pos in items if quantum}
    assert reg==set(range(840)),(len(reg),min(reg),max(reg))
    if stages is None:
        t=k.info_tags()
        if t:
            starts=np.flatnonzero(k.op_types==6).tolist()
            assert starts[0]==0 and len(starts)==len(t)
            stages=[dict(stage=n,start=j) for j,n in zip(starts,t)]
        else:stages=[dict(stage='all',start=0)]
    index=(C.c_int*len(stages))(*(s['start'] for s in stages))
    dll=C.CDLL(str(W/'profile.dll'))
    ptr=lambda v: C.c_void_p(v.ctypes.data)
    result=dll.scan(tag.encode(),len(k.op_types),ptr(k.op_types),
        *(ptr(k.stream(n)) for n in ('qqq0','qqq1','qqq2','qq0','qq1','q0')),len(stages),index)
    assert result==len(stages)
    def rows(suffix):
        with open(tag+'_'+suffix+'.csv') as f:yield from csv.DictReader(f)
    hist=list(rows('hist'));touch=list(rows('touch'))
    info=dict(filename=path.name,sha256=h,op_count=len(k.op_types),Q=k.num_qubits,
              mask='bit i of mask_q840_lsb is q(840+i). Intervals are zero-based, half open.',stages=stages)
    for i,stage in enumerate(stages):
        tab=[x for x in hist if int(x['stage'])==i]
        totals=[sum(int(x[k]) for x in tab) for k in ('ops','static_T','guarded_T')]
        assert totals[1]==stage.get('static_T',totals[1]),(i,totals,stage)
        stage.update(ops=totals[0],static_T=totals[1],guarded_T=totals[2],interval_peak=max(map(lambda x:int(x['width']),tab)))
        stage['above']={}
        for q in (865,875,880,888):
            t={k:sum(int(x[k]) for x in tab if int(x['width'])>q) for k in ('ops','static_T','guarded_T')}
            if q!=888:
                t['operands']={K.NAMES[int(x['opcode'])]+('_guarded' if int(x['guarded']) else ''):int(x['count']) for x in touch if int(x['stage'])==i and int(x['band'])==q}
            stage['above'][str(q)]=t
        print(tag,stage['stage'],stage['static_T'],stage['interval_peak'],[v['static_T'] for v in stage['above'].values()],flush=True)
    info['T']=sum(x['static_T'] for x in stages)
    assert info['T']==k.counts['qqq']
    assert sum(x['ops'] for x in stages)==len(k.op_types)
    (W/(tag+'.json')).write_text(json.dumps(info,indent=2))
if __name__=='__main__':
    p=W.parent/'dqi_neon_elliptic_sub300b/v1_certified_310.896b/dqi_wave3_v1_q889.kmb'
    s=json.loads(p.with_suffix('.resources.json').read_text())
    audit('wave3',p,s['sha256'],s['stages'])
    p=W.parent/'dqi_neon_infotheory_adaptive/wave2/qv2_neon_wave2_q889.kmb'
    audit('wave2',p,'8f4c802824a7fbb83a2e37cb880c28451377cc7014df7dd49e0125e1233d1991')