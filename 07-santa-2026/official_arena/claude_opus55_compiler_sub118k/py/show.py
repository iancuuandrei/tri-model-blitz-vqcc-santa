import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from common import *
P = load_puzzles()
f = sys.argv[1]; pid = sys.argv[2]
S = load_sub(f)
s, t, L = P[pid]
print("S=", s, "L=", L, "nT=", len(t), "ops=", len(S[pid]))
reg = [0]*48; reg[:len(s)] = s
tset = set(t)
for pc, (op, i, j, k) in enumerate(S[pid]):
    a, b = reg[i], reg[j]
    v = {'+': a+b, '-': a-b, '*': a*b, '/': a//b if b else 0}[op]
    reg[k] = v
    mark = " <== T" if v in tset else ""
    print(f"{pc:3d} r{k:<2d} = {a} {op} {b} = {v}  [{v.bit_length()}b]{mark}")
