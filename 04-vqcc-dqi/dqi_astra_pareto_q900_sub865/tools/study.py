# SPDX-License-Identifier: Apache-2.0
"""Checkpoint break-even calculation. No simulated row is filled from these estimates."""
from pathlib import Path
import math,json,csv,random
from carryfree import mul,inv
def load(p):return json.loads(Path(p).read_text())
def batch(x):
    p=[x[0]]
    for y in x[1:]:p.append(mul(p[-1],y))
    t=inv(p[-1])
    out=[]
    for i in reversed(range(1,len(x))):
        out.append(mul(t,p[i-1]));t=mul(t,x[i])
    return [t]+out[::-1]
def main():
    rng=random.Random(938811)
    table=[]
    for n in (2,3,4,8):
        for i in range(4096):
            xs=[rng.randrange(1,4096) for _ in range(n)]
            assert batch(xs)==[inv(v) for v in xs]
        table.append(dict(denominators=n,trials=4096,errors=0,individual=n*59,
                        montgomery=59+3*(n-1)*42,additional=67*(n-1),prefix_words=n-1))
    Path('evidence/montgomery.json').write_text(json.dumps(table,indent=2)+'\n')
    base=load('evidence/parent.json')
    t0=base['mean_T']
    R=math.log(2)/-math.log(.5+2*math.sqrt(-math.expm1(-128*math.log(2)/102400)))
    assert abs(t0*889*889*R-base['mean_cost'])<0.001
    tests=load('src/checkpoints/tests.json')
    modes={v['decoder_Q']:v for v in tests.values()}
    widths=sorted(set([853,859,865,875,878,888,889,900,901,907,912,913,916,919,924,925,930])|set(modes))
    with open('evidence/break_even.csv','w',newline='') as f:
        out=csv.writer(f)
        out.writerow(['Q','T_at_baseline_score','T_at_304.332B','T_at_300B','T_at_298B','T_at_288B','T_at_285B',
                      'required_saving_for_parity','synthesis_checkpoint','static_saving_33','excluding_other_changes'])
        for q in widths:
            req=[s/(R*q*q) for s in (base['mean_cost'],304.332e9,300e9,298e9,288e9,285e9)]
            m=modes.get(q)
            out.writerow([q,*req,t0-req[0],m['mode'] if m else '',33*(340-m['static']) if m else '',
                        'Checkpoint column is the isolated static change only.' if m else ''])
    print('break even complete',R,flush=True)
if __name__=='__main__':main()
