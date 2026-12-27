# SPDX-License-Identifier: Apache-2.0
"""Check generalized clifford.py (commuting past Z/CZ/Z_POW/NEG) on #44 invsqrt.kmx!"""
from pathlib import Path
from collections import Counter
from clifford import window, operands

kmx_path = Path(__file__).resolve().parent.parent / 'src' / 'baseline_44' / 'invsqrt.kmx'
lines = kmx_path.read_text().splitlines()

saved = 0
hits = []
k = 0
while k < len(lines):
    s = lines[k]
    if s.startswith('CCX ') and ' if ' not in s:
        cl = []
        diags = []
        written = set()
        ccx_cnt = 0
        for j in range(k, min(k + 250, len(lines))):
            y = lines[j]
            tok = y.split(); op = tok[0]
            if ' if ' in y and op not in ('Z', 'CZ', 'NEG'): break
            if op in ('X', 'CX', 'CCX'):
                q = operands(tok)
                t = q[-1]
                if any(t in dq for dq in diags): break
                cl.append((j, y))
                written.add(t)
                if op == 'CCX':
                    ccx_cnt += 1
                    if ccx_cnt >= 6: break
            elif op in ('Z', 'CZ', 'NEG', 'Z_POW'):
                dq = set(operands(tok))
                if dq & written:
                    diags.append(dq)
            else:
                break
        ccx_pos = [idx for idx, (_, y) in enumerate(cl) if y.startswith('CCX ')]
        found = False
        for p in reversed(ccx_pos[1:]):
            r = window([x[1] for x in cl[:p+1]])
            if r:
                saved += r[1]; hits.append((k, cl[p][0], r[1]))
                k = cl[p][0] + 1; found = True; break
        if not found:
            k += 1
    else:
        k += 1

print(f'Generalized clifford.py (commuting diags) on #44 invsqrt.kmx: extra saved = {saved}, hits = {hits}')
ops_cnt = Counter(l.split()[0] for l in lines[23:])
print('KMX op counts:', dict(ops_cnt))
