# SPDX-License-Identifier: Apache-2.0
"""Locate Chien by its charge sequence, and long width-889 stretches in the untagged parent."""
from pathlib import Path
import csv,array,json
def run(tag):
    pos=array.array('I')
    stream=bytearray();full=bytearray();width=array.array('H')
    with open(tag+'_gates.csv',newline='') as f:
        for i in csv.DictReader(f):
            w=int(i['width']);op=int(i['opcode']);g=int(i['guarded'])
            stream.append(128*g+op);pos.append(int(i['op']));width.append(w)
            full.append((w==889 and op==49 and not g))
    pattern=(bytes([128+49])*10+bytes([128+48]))*4026
    left=stream.index(pattern);right=left+len(pattern)
    assert stream.count(pattern)==1
    def segment(a,b):
        return dict(start_gate=a,end_gate_exclusive=b,first_op=pos[a],last_op=pos[b-1],T=b-a,
          above={str(k):sum(w>k for w in width[a:b]) for k in (865,875,880,888)})
    fwd=segment(0,left);scan=segment(left,right);rev=segment(right,len(pos))
    import re
    long=[segment(m.start(),m.end()) for m in re.finditer(b'\x01{5000,}',full)]
    return dict(pre_scan=fwd,scan=scan,post_scan=rev,peak_unguarded_CCX_runs_over_4999=long)
if __name__=='__main__':
    data={t:run(t) for t in ('wave2','wave3')}
    assert data['wave3']['scan']['T']==44286 and data['wave3']['pre_scan']['T']==133129
    print(json.dumps(data,indent=2))
    Path('untagged.json').write_text(json.dumps(data,indent=2))