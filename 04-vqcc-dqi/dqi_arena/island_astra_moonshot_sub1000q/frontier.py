# SPDX-License-Identifier: Apache-2.0
"""Static partition study. Costs come from running the generator without an instruction sink."""
import json
from pathlib import Path
from functools import cache
from decode import Decoder
from reversed_decoder import TransposedDecoder
from build import DEFAULT


@cache
def block(start, size, transpose):
    remaining = 35-start
    d = (TransposedDecoder if transpose else Decoder)(None)
    mem = [d.alloc() for _ in range(70 + int(start > 0 and not transpose))]
    h = mem[-2*remaining:]
    internal = size < remaining
    if internal:
        d.reset_block(h, size-1, False)
    part = h[:2*(size-int(internal))]
    d.scalar_steps(part)
    d.scalar_steps(part, True)
    h[:len(part)] = part
    if internal:
        d.reset_block(h, size-1, True)
    return d.peak, sum(d.cost.values())


def sweep(transpose=False):
    # Keep only nondominated (maximum width, total cost) pairs at each breakpoint.
    best = {0: {0: (0, [])}}
    for start in range(35):
        if start not in best:
            continue
        for size in range(2, min(15, 35-start)+1):
            end = start+size
            q, t = block(start, size, transpose)
            if transpose:
                q = max(q, 931)
            dest = best.setdefault(end, {})
            for peak, (running, plan) in best[start].items():
                key = max(peak, q)
                if running+t < dest.get(key, (float('inf'),))[0]:
                    dest[key] = (running+t, plan+[size])
    rows = []
    cost_limit = float('inf')
    for peak, (t, plan) in sorted(best[35].items()):
        if t >= cost_limit:
            continue
        d = (TransposedDecoder if transpose else Decoder)(None)
        d.run(plan)
        assert peak == d.peak
        assert t == sum(d.cost[k] for k in ('tail filters','series reciprocal','short quotients','local recurrence'))
        rows.append(dict(qubits=peak, toffoli=sum(d.cost.values()), chunks=plan, q2t=peak**2*sum(d.cost.values())))
        cost_limit = t
    select = (TransposedDecoder if transpose else Decoder)(None)
    selected = [7, 7, 7, 5, 4, 5] if transpose else DEFAULT
    select.run(selected)
    study = dict(scope='Static counts only, internal and final blocks of 2 to 15 steps, fixed 35-step problem',
                 chosen=dict(chunks=selected, qubits=select.peak, toffoli=sum(select.cost.values())),
                 frontier=rows, best_static=min(rows, key=lambda x:x['q2t']))
    Path('frontier_transposed.json' if transpose else 'frontier.json').write_text(json.dumps(study, indent=2)+'\n')
    print(study)


if __name__ == '__main__':
    import sys
    sweep('--transpose' in sys.argv)
