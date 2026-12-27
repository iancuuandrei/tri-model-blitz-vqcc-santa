# SPDX-License-Identifier: Apache-2.0
"""Per-region static profile of a kickmix .kmx text circuit with INFO_TAG @enter/@exit markers.

For every tag path (outer/inner/...) it reports: Toffoli-like ops (CCX, CCZ, CSWAP), split into unconditional and
classically conditioned ones (an `if bN` suffix or a non-empty PUSH_CONDITION stack), an expected executed count
assuming every condition bit is an independent fair coin (exact for HMR outcomes, approximate for mask bits),
op counts, and live-qubit peaks (a qubit is live from first use until HMR or R).

usage: region_profile.py TAGGED.kmx OUT.json
"""
import json, sys, re, time
from collections import defaultdict

path, out = sys.argv[1], sys.argv[2]
TOF = {'CCX', 'CCZ', 'CSWAP'}
stack = []
seg = {}          # per stack depth: name of the last @stage marker or the last closed sibling tag
pushes = 0
live = set()
nlive = 0
stats = defaultdict(lambda: dict(tof_uncond=0, tof_cond=0, tof_expected=0.0, ops=0, live_peak=0, live_min=10**9,
                                 kinds=defaultdict(int), hmr=0))
order = []
t0 = time.time()
n = 0
def key():
    base = '/'.join(stack) if stack else '(top)'
    sfx = seg.get(len(stack))
    return base + ('|' + sfx if sfx else '')
with open(path, 'r', buffering=1 << 24) as f:
    for line in f:
        n += 1
        if line[0] == 'A' or line[0] == 'R' and line.startswith('REGISTER'):
            if line.startswith('APPEND_TO_REGISTER') or line.startswith('REGISTER'):
                continue
        if line.startswith('INFO_TAG'):
            m = line.split('"')[1]
            if m.startswith('@stage:'):
                seg[len(stack)] = 'stage:' + m[7:]
                k = key()
                if k not in stats: order.append(k)
                continue
            if m.startswith('@enter:'):
                stack.append(m[7:]); seg.pop(len(stack), None)
                k = key()
                if k not in stats: order.append(k)
                stats[k]['enters'] = stats[k].get('enters', 0) + 1
            elif m.startswith('@exit:'):
                if stack and stack[-1] == m[6:]:
                    seg.pop(len(stack), None)
                    stack.pop()
                    seg[len(stack)] = 'after:' + m[6:]
                    k = key()
                    if k not in stats: order.append(k)
                else:
                    stats['(unbalanced)']['ops'] += 1
            continue
        parts = line.split()
        if not parts: continue
        op = parts[0]
        if op == 'PUSH_CONDITION':
            pushes += 1; continue
        if op == 'POP_CONDITION':
            pushes = max(0, pushes - 1); continue
        cond = ('if' in parts) or pushes > 0
        ncond = (1 if 'if' in parts else 0) + pushes
        s = stats[key()]
        s['ops'] += 1
        qs = [p for p in parts[1:] if p.startswith('q')]
        if op == 'HMR' or op == 'R':
            s['hmr'] += 1
            for qq in qs:
                if qq in live:
                    live.discard(qq); nlive -= 1
        else:
            for qq in qs:
                if qq not in live:
                    live.add(qq); nlive += 1
        if nlive > s['live_peak']: s['live_peak'] = nlive
        if nlive < s['live_min']: s['live_min'] = nlive
        if op in TOF:
            s['kinds'][op] += 1
            if cond:
                s['tof_cond'] += 1; s['tof_expected'] += 0.5 ** ncond
            else:
                s['tof_uncond'] += 1; s['tof_expected'] += 1.0
        if n % 20000000 == 0:
            print(f'{n} lines {time.time() - t0:.0f}s live={nlive} stack={key()}', flush=True)
res = {}
for k in order + [k for k in stats if k not in order]:
    v = stats[k]; v['kinds'] = dict(v['kinds']); res[k] = v
tot_u = sum(v['tof_uncond'] for v in res.values()); tot_c = sum(v['tof_cond'] for v in res.values())
tot_e = sum(v['tof_expected'] for v in res.values())
json.dump(dict(lines=n, total_tof_uncond=tot_u, total_tof_cond=tot_c, total_tof_expected=tot_e, regions=res),
          open(out, 'w'), indent=1)
print('done', n, tot_u, tot_c, round(tot_e, 1), f'{time.time() - t0:.0f}s', flush=True)
