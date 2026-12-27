import base64, zlib, numpy as np
from pathlib import Path

p = Path(r'D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\acceleratorer-vqcc\experiments\exp-072\module\payload\loader_programs.b85')
blob = base64.b85decode(p.read_text().replace('\n', ''))
KS = [[2, 132, 0, 4, 9], [3, 130, 0, 7, 14], [4, 131, 0, 3, 7], [6, 131, 0, 4, 11], [8, 123, 0, 11, 4], [9, 130, 0, 13, 7], [10, 131, 0, 7, 6], [12, 128, 0, 6, 9], [13, 124, 0, 11, 3], [14, 125, 0, 6, 9]]
pos = 0
def take(sh):
    global pos
    n = int(np.prod(sh)); a = np.frombuffer(blob[pos:pos+n], np.uint8).reshape(sh); pos += n; return a
for k, nP, early, c1, c2 in KS:
    take((68,6)); take((8,10)); take((nP,13)); take((nP,13)); take((nP,4)); take((30,13))
b1 = zlib.decompress(bytes(take((20743,))))

i = 0; seq = []; live = set()
a_used_in_w = {}
w_cnt = 0
q_gen = {}
gen_id = 0
while b1[i] != 3:
    if b1[i] == 0:
        q = b1[i+1]; gen_id += 1; q_gen[q] = gen_id; live.add(q); seq.append('A')
        i += 36
    elif b1[i] == 1:
        w_cnt += 1; seq.append('W')
        u = np.unpackbits(np.frombuffer(b1[i+5:i+22], np.uint8), bitorder='little')[:128]
        v = np.unpackbits(np.frombuffer(b1[i+22:i+39], np.uint8), bitorder='little')[:128]
        for q in set(np.nonzero(u)[0]) | set(np.nonzero(v)[0]):
            if q in q_gen:
                a_used_in_w.setdefault(q_gen[q], []).append(w_cnt)
        i += 39
    else:
        q = b1[i+1]; live.discard(q); seq.append('D')
        n = int.from_bytes(b1[i+40:i+42], 'little'); i += 42 + 2*n

print(''.join(seq))
first_W = seq.index('W'); last_W = len(seq) - 1 - seq[::-1].index('W')
print(f'Before first W: A={seq[:first_W].count("A")}, D={seq[:first_W].count("D")}')
print(f'During W ({first_W}..{last_W}): A={seq[first_W:last_W+1].count("A")}, W={seq[first_W:last_W+1].count("W")}, D={seq[first_W:last_W+1].count("D")}')
print(f'After last W: A={seq[last_W+1:].count("A")}, D={seq[last_W+1:].count("D")}')
spans = [(gid, min(ws), max(ws), len(ws)) for gid, ws in sorted(a_used_in_w.items())]
print(f'Total features used in W: {len(spans)} / {gen_id}')
print('First 15 feature W-spans (gid, first_W, last_W, count):', spans[:15])
print('Mid 15 feature W-spans:', spans[60:75])
print('Last 15 feature W-spans:', spans[-15:])
