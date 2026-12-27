from rank67 import terms, raw,rref
from half_search import rowrep
order=[*range(10),11,12,10,13,14,*range(15,25)]
cols=[59,53,62,6,39,21,3776,3392,3968,384,2496,1344]+[0]*6+list(raw)
def vec(i):return [z for j in order[i:] for z in terms[j][:2]]
def mat(i):return [sum(((c>>j)&1)<<k for k,c in enumerate(cols+[terms[q][2]for q in order[:i]]))for j in range(12)]
for i in range(26):
    subj=mat(i)
    full=vec(i)+subj
    mid=vec(max(0,i-1))+subj
    print(i,len(rref(vec(i))),len(rref([k>>18 for k in subj])),len(rref(full)),len(rref(mid)),len(rref(full+[1<<k for k in range(12)])),len(rref(full+[1<<k for k in range(12,18)])))
