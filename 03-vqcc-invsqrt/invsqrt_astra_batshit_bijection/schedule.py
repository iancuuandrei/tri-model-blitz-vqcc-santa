# SPDX-License-Identifier: Apache-2.0
"""Build all supported schedules. Select by full charge, counting every inverse."""
from build import make, sample, ROOT, json
from itertools import product

def main():
    co=json.loads((ROOT/'analysis/oriented135.json').read_text())
    rows=[]
    for width, folded, packed in product(range(36,41),(True,False),(False,True)):
        effective = width-int(not folded)
        if effective<36:
            continue
        for signed in ([False,True] if effective>=37 else [False]):
            args=dict(width=width,folded=folded,packed=packed,signed=signed)
            c,z = make(co,**args)
            score=(z['estimate']+co['charge']+0.25)*c.peak
            rec=dict(args=args, peak=c.peak, expected_toffoli=z['estimate'],expected_score=score,
                     stages=z['stages'],endpoint=z['endpoint'])
            rows.append(rec)
            print(args, c.peak,z['estimate'],round(score,2),flush=True)
    records=sorted(rows,key=lambda a:a["expected_score"])
    (ROOT/"analysis/candidates.json").write_text(json.dumps(records,indent=2)+"\n")
    best=records[0]
    c,z=make(co,**best["args"])
    print(best,flush=True)
    sample(c,co)
    (ROOT/"analysis/choice.json").write_text(json.dumps(best,indent=2)+"\n")

if __name__=="__main__":
    main()
