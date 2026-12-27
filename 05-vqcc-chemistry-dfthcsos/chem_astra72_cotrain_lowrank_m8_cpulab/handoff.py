# SPDX-License-Identifier: Apache-2.0
"""Export and independently replay all linear fans and pure corrections for two geometries."""
from audit import *
sys.path.insert(0,str(HERE/'ref71'))
from tables import addr
def geom(q,m):
    a=np.arange(len(q))
    hi,lo=(a//8,a%8) if m==8 else addr(len(q),9)
    ix=np.argsort(hi*m+lo)
    assert np.array_equal((hi*m+lo)[ix],a)
    prev=np.zeros((len(q),30),'u1')
    summary=[];deltas=[]
    for k,b in enumerate(batch_array(q)):
        t=b^prev;prev=b
        y=t[ix].reshape(-1,m,30)
        keep,fan=independent(mixed(t[ix],m).reshape(-1,30))
        rem=y^(y[:,:,keep]@fan&1)
        high=rem[:,0,:];low=rem[0,:,:]^rem[0,0,:]
        assert np.array_equal((t[:,keep]@fan&1)^high[hi]^low[lo],t)
        def pack(row):return [int(v) for v in (row.astype(np.uint64)@(np.uint64(1)<<np.arange(30,dtype=np.uint64)))]
        summary.append(dict(k=k,columns=keep,fan_mask=pack(fan),high=pack(high),low=pack(low)))
    # Full reverse pass from last reachable payload, replay using only exported terms and retained columns.
    def word(b):
        return sum(b[:,j].astype(np.uint32)<<j for j in range(30))
    start=np.zeros(len(q),np.uint32);words=[start]
    for b,item in zip(batch_array(q),summary):
        actual=word(b);delta=actual^words[-1]
        z=np.array(item['high'],'u4')[hi]^np.array(item['low'],'u4')[lo]
        for j,mask in zip(item['columns'],item['fan_mask']):z^=(delta>>j&1)*mask
        deltas.append(z)
        assert np.array_equal(z^words[-1],actual)
        words.append(actual)
    state=words[-1].copy()
    for k in range(14,-1,-1):
        state^=deltas[k]
        assert np.array_equal(state,words[k])
    return dict(rows=len(q),high=hi.tolist(),low=lo.tolist(),count=sum(len(t['columns']) for t in summary),loaders=summary)
def emit(name):
    q=load(name)['angle_words']
    rec=dict(archive=name,sha256=sha(name),instructions="Address rows in high and low correspond to the original physical addresses. For each k let D = B[k] XOR B[k-1], B[-1] = 0. Bit 6*j+b of the 30-bit integer is bit b (0 through 5) of lane j. Compute each D bit indexed by columns, with CNOT fanout to the positions indicated by its corresponding fan_mask. XOR the masks high[h] and low[l] from the loader. Duplicate bit 5 into physical bit 6 for each lane. Indices start at 0. This recipe generates the complete delta, and the same delta must be used on both passes. Do not separately regauge or reorder the table without rebuilding the map.",
       M8=geom(q,8),M10=geom(q,10),checks=dict(reachable_transitions_per_layout=2*len(q)*15,passed=True))
    print(name,rec['M8']['count'],rec['M10']['count'],flush=True)
    dump(Path(name).with_suffix('.fans.json'),rec)
if __name__=="__main__":
    for name in sys.argv[1:]:emit(name)