"""Witnesses for why a packed numerical state does not by itself give gates.
Consecutive ambient integers can share the next word. No claim is made that
the witness pair has the same *reachable* prefix or even occurs in the data.
"""
from common import *
def step(t,j,s):
    return t+((2*s*t+(t>>j)+(1<<(j-1)))>>j)
def main():
    source=json.loads(pathlib.Path('bkm_more.json').read_text())['variants']['(26, 27, (7, 22), 1, 0)']
    records=[]
    for i,j in enumerate(source['js']):
        if i==0:continue
        lo=max(source['cuts'][i]+1,source['mins'][i-1])
        hi=source['maxs'][i-1]
        fa=step(lo,j,-1);fb=step(hi,j,-1)
        lost=(hi-lo)-(fb-fa)
        assert lost>=0
        row=dict(index=i,j=j,low=lo,high=hi,ambient_excess_inputs=lost)
        if lost:
            a,b=lo,hi
            while a+1<b:
                mid=(a+b)//2
                if step(mid,j,-1)-fa<mid-lo:b=mid
                else:a=mid
            assert step(a,j,-1)==step(b,j,-1)
            row.update(pair=[a,b],same_next=step(a,j,-1))
        records.append(row)
    q=json.loads(pathlib.Path('suffix.json').read_text())
    assert q['collision_count']==0
    data=dict(rows=records,legal_trace_collisions=0,steps_with_dense_collision=sum(bool(v['ambient_excess_inputs']) for v in records))
    print(data['steps_with_dense_collision'],records[0])
    save('folding',data,['common.py','bkm_more.json','suffix.json','folding.py'])
if __name__=='__main__':main()
