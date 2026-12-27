# SPDX-License-Identifier: Apache-2.0
"""Only our own fresh compiler output is an input to this analysis."""
import ctypes as C,sys,json
import post as p
from post import ROOT,K,ED,np,dump,digest
from collections import Counter
import bisect
def pairs(path):
    assert path.resolve().is_relative_to(ROOT)
    data=json.loads(path.with_suffix('.resources.json').read_text())
    assert digest(path)==data['sha256']
    k=K.read(str(path))
    assert k.num_qubits<=900
    fn=C.CDLL(str(ROOT/'tmp/controls.dll')).scan_pairs
    fn.argtypes=[C.c_void_p,C.c_uint]+[C.c_void_p]*7+[C.c_uint,C.c_uint,C.c_void_p]
    fn.restype=C.c_int
    buf=np.zeros((40000,8),dtype=np.uint32)
    cnt=np.zeros(4,dtype=np.uint32)
    views=[k.stream(s) for s in ('q0','qq0','qq1','qqq0','qqq1','qqq2')]
    n=fn(k.op_types.ctypes.data,len(k.op_types),*(a.ctypes.data for a in views),buf.ctypes.data,len(buf),400000,cnt.ctypes.data)
    assert n>=0 and list(cnt[1:])==[len(views[i]) for i in [0,1,3]], (n,cnt)
    events=buf[:n].tolist()
    groups=Counter()
    for i,j,*_ in events:
        stage=next(s['stage'] for s in data['stages'] if s['start']<=j<s['stop'])
        groups[stage]+=1
    print('identified',cnt[0],'exact',n,'by stage',dict(groups),flush=True)
    return events,data
if __name__=='__main__':
    evt,d=pairs(ROOT/sys.argv[1])
    dump(ROOT/'receipts/pair_candidates.json',dict(sha256=d['sha256'],events=evt))
    blocks=[]
    for row in evt:
        if not blocks or row[1]-blocks[-1][-1][1]>160:blocks.append([])
        blocks[-1].append(row)
    print(Counter(len(b) for b in blocks))
    print([(len(b),b[0][0],b[0][1],max(i[1] for i in b)-min(i[0] for i in b)) for b in blocks if len(b)>=10][:15])

