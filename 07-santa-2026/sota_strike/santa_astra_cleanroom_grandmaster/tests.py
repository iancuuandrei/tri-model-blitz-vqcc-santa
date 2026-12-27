from inputs import *
from isolation import program_sha
from copy import deepcopy
ids=list(gap)
i=ids[0]
p=seed[i]
assert replay(i,p)
assert program_sha(p)==program_sha(json.loads(json.dumps(p,indent=2)))==digest(p)
def reject(p):
    try:replay(i,p)
    except (AssertionError,ValueError):return
    raise AssertionError("invalid input accepted")
reject([])
for ins in [['+',47,47,3],['+',0,0,48],['+',-1,0,0],['-',0,0,1],['/',0,1,1],['^',0,0,0],['+',False,0,0]]:
    reject([ins]+p)
reject(p+[['-',0,0,0]])
reject([['*',3,3,3]]*10+p)
q=deepcopy(p);q[0][3]=47-q[0][3]
assert program_sha(q)!=program_sha(p)
print('PASS: independent replay rejects missing targets, uninitialized reads, invalid indices and types, nonpositive and overflowing results, inexact division, unknown op, bad trailing instruction.')
print('PASS: canonical digest ignores JSON whitespace and distinguishes a register change.')